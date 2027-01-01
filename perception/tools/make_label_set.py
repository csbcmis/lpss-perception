"""把原始素材降成可在瀏覽器裡標記的規模，並附上標記頁面。

原始素材是 10 fps / 1920×1080，30 分鐘兩支共約 36000 張、37 GB ——
瀏覽器載不動，人也翻不完。標記只需要認出「這台車在兩支都出現過」，
2 fps / 640 px 就夠：車在單支視野內有數秒，2 fps 仍有十幾次取樣機會。

**降版只給人看，演算法一律吃原始素材。** 不要拿這裡的產出去跑評估。

用法::

    python tools/make_label_set.py --clip <素材目錄>

產出 ``<clip>/label/``：``manifest.json``、``<camera_id>/<毫秒>.jpg``、
以及標記頁面本身，整個目錄用 HTTP 送出去即可標記。

**產出含現場影像，不可放進本 repo。**
"""

import argparse
import glob
import json
import os
import shutil
import sys

import cv2
import numpy as np

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
# 標記頁面與素材必須同源送出，否則 fetch manifest 會被 CORS 擋掉
PAGE_FILES = ("index.html", "label.js")


def _downsample(src_dir, dst_dir, bucket_ms, width, quality):
    """每 bucket_ms 取一張、縮到 width，回傳保留下來的毫秒清單。"""
    os.makedirs(dst_dir, exist_ok=True)
    kept, last_bucket = [], None
    for path in sorted(glob.glob(os.path.join(src_dir, "*.jpg"))):
        ms = int(os.path.basename(path)[:-4])
        bucket = ms // bucket_ms
        if bucket == last_bucket:
            continue
        last_bucket = bucket
        # 中文路徑下 cv2.imread 會靜默失敗，一律用 imdecode
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h = int(img.shape[0] * width / img.shape[1])
        img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            continue
        with open(os.path.join(dst_dir, f"{ms:08d}.jpg"), "wb") as fp:
            fp.write(buf.tobytes())
        kept.append(ms)
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", required=True, help="record_pair.py 的輸出目錄")
    parser.add_argument("--cameras", default="A1,C5",
                        help="順序即上下游，第一個是上游")
    parser.add_argument("--fps", type=float, default=2.0,
                        help="降版後幀率。標記用，不影響評估")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--quality", type=int, default=75)
    args = parser.parse_args()

    out = os.path.join(args.clip, "label")
    os.makedirs(out, exist_ok=True)
    bucket_ms = int(1000 / args.fps)

    frames = {}
    for camera_id in args.cameras.split(","):
        src = os.path.join(args.clip, camera_id)
        if not os.path.isdir(src):
            raise SystemExit(f"{camera_id} 沒有素材：{src}")
        kept = _downsample(src, os.path.join(out, camera_id),
                           bucket_ms, args.width, args.quality)
        print(f"{camera_id}: {len(kept)} 張", flush=True)
        frames[camera_id] = kept

    for name in PAGE_FILES:
        shutil.copy(os.path.join(TOOLS_DIR, "labeler", name),
                    os.path.join(out, name))

    manifest = {
        "clip": os.path.basename(args.clip.rstrip("/")),
        "fps": args.fps,
        "width": args.width,
        "cameras": args.cameras.split(","),
        "frames": frames,
    }
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as fp:
        json.dump(manifest, fp)
    print(f"完成 → {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
