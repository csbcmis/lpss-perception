"""量測車牌辨識引擎本身的準確率，與現場畫質解耦。

這是開源 OCR 路線的 go/no-go 測試。引擎若在清晰圖上都讀不準，現場再怎麼調
攝影機也沒用；反之若清晰圖上很準，那問題就純粹是畫質，調整方向才明確。

最有價值的輸出不是單一準確率數字，而是「準確率 vs 字元像素高度」的曲線。
做法是對每張清晰圖逐級縮小，模擬不同拍攝距離 —— 不必真的跑到不同距離拍照，
就能得出「字元要多少 px 才讀得準」，這正是攝影機調整的量化依據。
現有系統沿用的 20 px 門檻是否正確，用這條曲線驗證。

素材準備：圖片檔名以正解車牌開頭，後接底線或點。
    ABC-1234_01.jpg  →  正解 ABC1234
    1234AB.png       →  正解 1234AB

用法：
    python alpr_bench.py --dir samples
    python alpr_bench.py --dir samples --heights 12 16 20 25 30 40 60
"""

import argparse
import csv
import logging
import os
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alpr.base import is_known_format, normalize_plate  # noqa: E402

# 車牌高度中約 60% 為字元高度。與 edge/worker.py 一致 —— 兩處若不同，
# 量測出的門檻就無法直接套用到線上判斷。
CHAR_HEIGHT_RATIO = 0.6

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("alpr-bench")

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_HEIGHTS = [12, 16, 20, 25, 30, 40, 60]


def imread_safe(path):
    """讀取影像，支援含非 ASCII 字元的路徑。"""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def truth_from_name(filename):
    """由檔名取出正解車牌。取第一個底線或點之前的部分並正規化。

    **反斜線要自己處理。** `os.path.basename` 依**執行平台**決定分隔符：
    在 Linux 上 `C:\\samples\\ABC-1234.jpg` 整串都算檔名，取出來會變成
    `CSAMPLESABC1234`。素材清單常是在 Windows 上產生的，而工具可能在容器裡跑。
    """
    normalised = filename.replace("\\", "/")
    stem = os.path.splitext(os.path.basename(normalised))[0]
    return normalize_plate(stem.split("_")[0])


def edit_distance(a, b):
    """Levenshtein 距離。用於在長度不同時仍能量化字元層級的錯誤量。"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_accuracy(truth, pred):
    """字元準確率 = 1 - 編輯距離 / 正解長度，下限 0。"""
    if not truth:
        return 0.0
    return max(0.0, 1.0 - edit_distance(truth, pred) / len(truth))


def resize_to_char_height(image, current_h, target_h):
    """把影像縮放到讓字元高度接近 target_h。

    只做縮小（INTER_AREA）。放大無法還原不存在的細節，硬放大會做出比實際更好
    的假數據，讓門檻判斷失準。
    """
    if current_h <= 0 or target_h >= current_h:
        return None
    scale = target_h / current_h
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def bucket_of(height, edges):
    """把字元高度歸入區間標籤。"""
    for i, e in enumerate(edges):
        if height < e:
            return f"<{e}" if i == 0 else f"{edges[i - 1]}-{e}"
    return f">={edges[-1]}"


def main():
    """跑完整量測並輸出報表。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="測試圖片目錄")
    parser.add_argument("--heights", type=int, nargs="+", default=DEFAULT_HEIGHTS,
                        help="要模擬的字元像素高度")
    parser.add_argument("--out", default="alpr_bench_result.csv")
    parser.add_argument("--ocr-model", required=True,
                        help="PaddleOCR ONNX recognition 模型")
    parser.add_argument("--ocr-charset", required=True,
                        help="對應的字元字典（ppocr_keys_v1.txt）")
    parser.add_argument("--min-confidence", type=float, default=0.5)
    args = parser.parse_args()

    src_dir = os.path.abspath(args.dir)
    files = sorted(f for f in os.listdir(src_dir)
                   if os.path.splitext(f)[1].lower() in IMAGE_EXT)
    if not files:
        raise SystemExit(f"{src_dir} 裡沒有圖片")

    from alpr.ocr import PaddleOcrRecognizer

    log.info("載入引擎…")
    recognizer = PaddleOcrRecognizer(args.ocr_model, args.ocr_charset)
    log.info("引擎就緒，測試 %d 張圖 × %d 種字元高度",
             len(files), len(args.heights) + 1)

    rows = []
    confusion = Counter()
    length_mismatch = 0
    by_bucket = defaultdict(lambda: {"n": 0, "exact": 0, "char_acc": 0.0})
    edges = sorted(args.heights)

    for idx, fname in enumerate(files, 1):
        truth = truth_from_name(fname)
        if not truth:
            log.warning("跳過 %s：檔名取不出正解車牌", fname)
            continue
        image = imread_safe(os.path.join(src_dir, fname))
        if image is None:
            log.warning("跳過 %s：讀不到影像", fname)
            continue

        # 輸入是已裁切的車牌，字元高度由影像高度推算 —— 與線上流程一致
        # （worker 也是用車牌框高 × 0.6）。不再依賴 OCR 回傳文字框位置，
        # 那讓基準高度取決於引擎行為、換引擎就不可比。
        base_h = image.shape[0] * CHAR_HEIGHT_RATIO

        variants = [("original", image, base_h)]
        for target in edges:
            small = resize_to_char_height(image, base_h, target)
            if small is not None:
                variants.append((f"h{target}", small, float(target)))

        for variant, img, nominal_h in variants:
            raw_text, conf = recognizer.read_text(img)
            if conf < args.min_confidence:
                raw_text, conf = "", 0.0
            pred = normalize_plate(raw_text)
            exact = pred == truth
            acc = char_accuracy(truth, pred)

            rows.append({
                "file": fname, "variant": variant, "truth": truth, "pred": pred,
                "raw": raw_text,
                "exact": int(exact), "char_acc": round(acc, 4),
                "confidence": round(conf, 4),
                "format_ok": int(is_known_format(pred)),
                "nominal_char_h": round(nominal_h, 1),
                "measured_char_h": round(img.shape[0] * CHAR_HEIGHT_RATIO, 1),
                "img_w": img.shape[1], "img_h": img.shape[0],
            })

            b = bucket_of(nominal_h, edges)
            by_bucket[b]["n"] += 1
            by_bucket[b]["exact"] += int(exact)
            by_bucket[b]["char_acc"] += acc

            if len(pred) == len(truth):
                for ct, cp in zip(truth, pred):
                    if ct != cp:
                        confusion[(ct, cp)] += 1
            elif pred:
                length_mismatch += 1

        if idx % 10 == 0 or idx == len(files):
            log.info("已處理 %d/%d", idx, len(files))
            sys.stdout.flush()

    if not rows:
        raise SystemExit("沒有任何可用結果")

    out_path = args.out if os.path.isabs(args.out) else os.path.join(src_dir, args.out)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    total = len(rows)
    exact_all = sum(r["exact"] for r in rows)
    acc_all = sum(r["char_acc"] for r in rows) / total

    print()
    print("=" * 72)
    # 印模型檔名而不是類別名 —— 換模型重跑時要能從報表分辨是哪一次
    print(f"引擎 {os.path.basename(args.ocr_model)}　"
          f"樣本 {len(files)} 張　測試點 {total} 個")
    print(f"全牌正確率 {exact_all / total:.1%}　字元準確率 {acc_all:.1%}")
    print("=" * 72)

    print("\n【準確率 vs 字元像素高度】← 攝影機調整的量化依據")
    print(f"  {'字元高度':<12}{'測試數':<8}{'全牌正確率':<14}{'字元準確率':<12}")
    def sort_key(label):
        digits = "".join(c for c in label if c.isdigit() or c == "-")
        return float(digits.split("-")[0]) if digits else 0.0
    for label in sorted(by_bucket, key=sort_key):
        s = by_bucket[label]
        print(f"  {label + ' px':<12}{s['n']:<8}"
              f"{s['exact'] / s['n']:<14.1%}{s['char_acc'] / s['n']:<12.1%}")

    if confusion:
        print("\n【字元混淆 Top 15】（正解 → 誤判）")
        for (ct, cp), n in confusion.most_common(15):
            print(f"  {ct} → {cp or '(空)'}　{n} 次")
    if length_mismatch:
        print(f"\n  長度不符無法逐字比對：{length_mismatch} 次")

    print(f"\n明細已輸出：{out_path}")


if __name__ == "__main__":
    main()
