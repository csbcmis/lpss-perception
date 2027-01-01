"""把素材做成縮圖矩陣，供人工建立 ground truth。

離線評估需要一份「哪台車確實在兩支畫面都出現過」的名單，而那只能由人看出來。
6.6 GB 的原始幀無法逐張看，也不該整包複製出去 —— 先縮成幾張圖。

兩支用同一組時間點取樣並上下並排，同一欄就是同一時刻，
「這台車在一支攝影機出現、幾秒後在另一支出現」用眼睛就看得出來。

用法::

    python tools/clip_montage.py --clip <素材目錄> \\
        --out /workspace/montage --step 2 --span 0 300

**產出含現場影像，不可放進本 repo。**
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np


def load_at(files, want_ms):
    """取最接近指定時戳的那一幀。回 (實際毫秒, 影像)。"""
    best = min(files, key=lambda f: abs(int(os.path.basename(f)[:-4]) - want_ms))
    # 中文路徑下 cv2.imread 會靜默失敗，一律用 imdecode
    data = np.fromfile(best, dtype=np.uint8)
    return int(os.path.basename(best)[:-4]), cv2.imdecode(data, cv2.IMREAD_COLOR)


def label(img, text):
    """左上角加時戳。cv2.putText 不支援中文，這裡只放數字與 ASCII。"""
    cv2.rectangle(img, (0, 0), (150, 26), (0, 0, 0), -1)
    cv2.putText(img, text, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 255), 2)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cameras", default="A1,C5",
                        help="上下並排的順序，第一個是上游")
    parser.add_argument("--step", type=float, default=2.0, help="取樣間隔（秒）")
    parser.add_argument("--span", type=float, nargs=2, default=(0, 300),
                        help="起訖秒數")
    parser.add_argument("--cols", type=int, default=6)
    parser.add_argument("--width", type=int, default=480)
    args = parser.parse_args()

    cameras = args.cameras.split(",")
    files = {c: sorted(glob.glob(os.path.join(args.clip, c, "*.jpg")))
             for c in cameras}
    for c, fs in files.items():
        if not fs:
            raise SystemExit(f"{c} 沒有素材")
        print(f"{c}: {len(fs)} 幀")

    os.makedirs(args.out, exist_ok=True)
    start, end = args.span
    times = [int(t * 1000) for t in
             np.arange(start, end, args.step)]

    tw = args.width
    th = int(tw * 9 / 16)
    per_sheet = args.cols * 5          # 每張圖 5 列時間點

    for sheet_no, base in enumerate(range(0, len(times), per_sheet)):
        chunk = times[base:base + per_sheet]
        rows = (len(chunk) + args.cols - 1) // args.cols
        # 每個時間點是「上游在上、下游在下」的一組
        canvas = np.zeros((rows * th * len(cameras), args.cols * tw, 3), np.uint8)
        for i, want in enumerate(chunk):
            col, row = i % args.cols, i // args.cols
            for k, cam in enumerate(cameras):
                actual, img = load_at(files[cam], want)
                if img is None:
                    continue
                img = cv2.resize(img, (tw, th))
                label(img, f"{cam} {actual / 1000:.0f}s")
                y = (row * len(cameras) + k) * th
                canvas[y:y + th, col * tw:(col + 1) * tw] = img
        path = os.path.join(args.out, f"sheet{sheet_no:02d}.jpg")
        ok, buf = cv2.imencode(".jpg", canvas,
                               [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            with open(path, "wb") as fp:
                fp.write(buf.tobytes())
            print(f"{path}  {chunk[0] / 1000:.0f}~{chunk[-1] / 1000:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
