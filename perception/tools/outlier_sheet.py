"""把誤差最大的點對畫成對照圖，供人工分辨是標偏了還是模型失效。

殘差大有兩種完全不同的原因，處理方式相反：

* **標記偏了** —— 例如點到車身而非著地點（差一個車高就是數十像素），
  或兩支點到不同車。這要修標記，模型本身沒問題。
* **模型在該區域真的失效** —— 例如該處地面不平、或超出共視區。
  這要縮小適用範圍或改模型，修標記沒有用。

只有看圖才分得出來，因此這裡把三件事並排：上游點到哪、下游點到哪、
模型預測到哪。預測點與下游點的落差就是殘差。

用法::

    python tools/outlier_sheet.py --clip <素材目錄> \\
        --worst worst_pairs.json --out <輸出>.png

**產出含現場影像，不可放進本 repo。**
"""

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

TILE = 300          # 每格輸出邊長
CROP = 0.20         # 裁切邊長佔畫面寬度的比例
CLICK = (0, 220, 255)      # 人標的點：橘
PREDICT = (255, 200, 0)    # 模型預測：藍


def _load(files, ms):
    best = min(files, key=lambda f: abs(int(os.path.basename(f)[:-4]) - ms))
    return cv2.imdecode(np.fromfile(best, dtype=np.uint8), cv2.IMREAD_COLOR)


def _cross(tile, x, y, colour, size=18):
    x, y = int(x), int(y)
    cv2.line(tile, (x, y - size), (x, y - 6), colour, 2)
    cv2.line(tile, (x, y + 6), (x, y + size), colour, 2)
    cv2.line(tile, (x - size, y), (x - 6, y), colour, 2)
    cv2.line(tile, (x + 6, y), (x + size, y), colour, 2)


def _tile(img, cx, cy, marks, caption):
    """以 (cx, cy) 為中心裁一格，marks 是 [(x, y, colour)] 的畫面比例座標。"""
    h, w = img.shape[:2]
    half = int(w * CROP / 2)
    px, py = int(cx * w), int(cy * h)
    x0, y0 = px - half, py - half
    canvas = np.zeros((half * 2, half * 2, 3), np.uint8)
    # 裁切框可能超出畫面邊界，只貼有效區域，其餘留黑
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + half * 2), min(h, y0 + half * 2)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]

    scale = TILE / (half * 2)
    tile = cv2.resize(canvas, (TILE, TILE), interpolation=cv2.INTER_CUBIC)
    for mx, my, colour in marks:
        _cross(tile, (mx * w - x0) * scale, (my * h - y0) * scale, colour)
    cv2.rectangle(tile, (0, 0), (TILE, 24), (0, 0, 0), -1)
    cv2.putText(tile, caption, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1)
    return tile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--worst", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-sheet", type=int, default=6)
    args = parser.parse_args()

    with open(args.worst, "r", encoding="utf-8") as fp:
        pairs = json.load(fp)["pairs"]

    files = {}
    for pair in pairs:
        for side in ("up", "down"):
            cam = pair[side]["camera"]
            if cam not in files:
                files[cam] = sorted(glob.glob(
                    os.path.join(args.clip, "label", cam, "*.jpg")))

    rows = []
    for pair in pairs:
        up, down, pred = pair["up"], pair["down"], pair["predicted"]
        up_img = _load(files[up["camera"]], up["ms"])
        down_img = _load(files[down["camera"]], down["ms"])

        row = np.hstack([
            _tile(up_img, up["x"], up["y"],
                  [(up["x"], up["y"], CLICK)],
                  f"{up['camera']} you clicked"),
            np.zeros((TILE, 6, 3), np.uint8),
            _tile(down_img, down["x"], down["y"],
                  [(down["x"], down["y"], CLICK)],
                  f"{down['camera']} you clicked"),
            np.zeros((TILE, 6, 3), np.uint8),
            # 第三格以「預測點」為中心：要看的是模型指到什麼東西上
            _tile(down_img, pred["x"], pred["y"],
                  [(pred["x"], pred["y"], PREDICT),
                   (down["x"], down["y"], CLICK)],
                  f"{down['camera']} model predicted"),
        ])
        head = np.zeros((30, row.shape[1], 3), np.uint8)
        cv2.putText(head, f"{pair['id']}   error {pair['error_px']} px"
                          f"   t={up['ms'] / 1000:.1f}s"
                          f"   {'inlier' if pair['inlier'] else 'OUTLIER'}",
                    (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1)
        rows.append(np.vstack([head, row, np.zeros((10, row.shape[1], 3), np.uint8)]))

    base, ext = os.path.splitext(args.out)
    for n in range(0, len(rows), args.per_sheet):
        sheet = np.vstack(rows[n:n + args.per_sheet])
        path = f"{base}{n // args.per_sheet:02d}{ext}"
        ok, buf = cv2.imencode(ext, sheet)
        if ok:
            with open(path, "wb") as fp:
                fp.write(buf.tobytes())
            print(path, sheet.shape, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
