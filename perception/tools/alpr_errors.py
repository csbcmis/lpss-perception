"""用目前的程式碼重新評估已標記的資料集，列出**還沒解決**的錯誤。

改過辨識流程之後，舊的標記就過期了：前處理修好之前判定「讀錯」的樣本，
現在多數已經自己讀對。**拿過期的錯誤集去訓練，等於教模型修一個已經不存在的
問題**，而且會把有缺陷的輸入當成正確樣本學進去。

本工具不回寫任何標記 —— 那些標記描述的是當時那次讀取的對錯，是歷史事實，
改掉會讓先前算出的正確率失去依據。這裡只回答一個問題：
**以現在的程式碼，還有哪些讀不對？** 那些才是下一步（後處理規則或微調）的目標。

資料集格式：檔名是 `<正解車牌>_<序號>.jpg`，
同目錄有 `manifest.csv`（含固定的 train/holdout 切分）。

用法：
    python tools/alpr_errors.py --dir <資料集目錄> \
        --ocr-model <ocr-recognition.onnx> --ocr-charset <ppocr_keys_v1.txt>
    python tools/alpr_errors.py --dir ... --out still_wrong.txt   # 另存清單
"""

import argparse
import csv
import logging
import os
import sys
from collections import Counter

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alpr.base import normalize_plate  # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    stream=sys.stdout)
log = logging.getLogger("alpr-errors")


def imread_safe(path):
    """讀取影像，支援含非 ASCII 字元的路徑。"""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def align(truth, pred):
    """逐字元比對，回傳 (正解字元, 誤判字元) 的清單。

    只在長度相同時比對 —— 長度不同時的逐字比對會整串錯位，
    產生一堆假的混淆對，把真正的問題蓋掉。
    """
    if len(truth) != len(pred):
        return []
    return [(a, b) for a, b in zip(truth, pred) if a != b]


def main():
    """重新評估並輸出報表。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="資料集目錄")
    parser.add_argument("--ocr-model", required=True)
    parser.add_argument("--ocr-charset", required=True)
    parser.add_argument("--out", help="把仍然讀錯的檔名清單另存成文字檔")
    args = parser.parse_args()

    src = os.path.abspath(args.dir)
    manifest = os.path.join(src, "manifest.csv")
    if not os.path.isfile(manifest):
        raise SystemExit(f"找不到 {manifest} —— 資料集目錄必須包含它")

    from alpr.ocr import PaddleOcrRecognizer

    log.info("載入引擎…")
    recognizer = PaddleOcrRecognizer(args.ocr_model, args.ocr_charset)

    with open(manifest, encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    log.info("資料集 %d 筆", len(rows))

    # split -> [樣本數, 讀對數]
    tally = {"train": [0, 0], "holdout": [0, 0]}
    confusion = Counter()
    length_bad = 0
    still_wrong = []

    for i, row in enumerate(rows, 1):
        image = imread_safe(os.path.join(src, row["exported_file"]))
        if image is None:
            log.warning("跳過 %s：讀不到影像", row["exported_file"])
            continue
        truth = normalize_plate(row["truth"])
        raw_text, _ = recognizer.read_text(image)
        pred = normalize_plate(raw_text)

        slot = tally.setdefault(row["split"], [0, 0])
        slot[0] += 1
        if pred == truth:
            slot[1] += 1
        else:
            still_wrong.append((row["exported_file"], truth, pred, row["split"],
                                row["max_char_height_px"]))
            pairs = align(truth, pred)
            if pairs:
                confusion.update(pairs)
            else:
                length_bad += 1

        if i % 100 == 0 or i == len(rows):
            log.info("已處理 %d/%d", i, len(rows))
            sys.stdout.flush()

    total = sum(s[0] for s in tally.values())
    correct = sum(s[1] for s in tally.values())
    if not total:
        raise SystemExit("沒有任何可用樣本")

    print()
    print("=" * 72)
    print(f"以目前的程式碼重新評估　樣本 {total}　全牌正確 {correct}"
          f"（{correct / total:.1%}）")
    print("=" * 72)
    for split in ("train", "holdout"):
        n, ok = tally.get(split, [0, 0])
        if n:
            mark = "　← 挑參數時沒碰過" if split == "holdout" else ""
            print(f"  {split:<9}{n:>5} 筆　正確 {ok / n:>6.1%}{mark}")

    print()
    print(f"【仍然讀錯 {len(still_wrong)} 筆 —— 這些才是下一步的目標】")
    if length_bad:
        print(f"  其中 {length_bad} 筆長度就不對，無法逐字比對")

    if confusion:
        print()
        print("【剩餘的字元混淆】（正解 → 誤判）")
        print("  格式規則救得了的是**字母↔數字**那些（位置型別已知）；")
        print("  字母↔字母只能靠改善影像或微調模型。")
        for (want, got), n in confusion.most_common(20):
            kind = ("字母↔字母" if want.isalpha() and got.isalpha()
                    else "數字↔數字" if want.isdigit() and got.isdigit()
                    else "字母↔數字　← 格式規則可修")
            print(f"  {want} → {got}　{n:>3} 次　{kind}")

    print()
    print("【仍然讀錯的樣本】前 30 筆")
    for name, truth, pred, split, height in still_wrong[:30]:
        print(f"  正解 {truth:<9} 讀成 {pred or '(空)':<9} "
              f"{float(height):>5.1f}px [{split}]　{name}")

    if args.out:
        out_path = args.out if os.path.isabs(args.out) else os.path.join(src, args.out)
        with open(out_path, "w", encoding="utf-8") as fp:
            for name, truth, pred, split, height in still_wrong:
                fp.write(f"{name}\t{truth}\t{pred}\t{split}\t{height}\n")
        print()
        print(f"清單已輸出：{out_path}")


if __name__ == "__main__":
    main()
