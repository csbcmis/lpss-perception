"""同步錄下兩支攝影機的**原始**影像，供離線重跑與評估。

為什麼要這支：先前拿監看頁面的 MJPEG 當素材，但那已經疊了 HUD 與偵測框，
重跑演算法會被自己畫上去的東西干擾。要驗演算法必須用原始畫面。

而且離線素材是唯一能讓演算法**可量測**的東西。線上「改一版、請人看一眼」
的迴圈無法判斷任何改動有沒有效，只會消耗別人的時間。

用法::

    python tools/record_pair.py --config cameras.json \\
        --out <輸出目錄> --seconds 180 --fps 10

輸出：``<out>/<camera_id>/<毫秒時戳>.jpg``，兩支共用同一個起始時刻，
檔名裡的時戳即為對齊依據。

**產出含現場影像，不可放進本 repo。** 輸出路徑請指到 repo 之外。
"""

import argparse
import json
import os
import sys
import threading
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from urls import build_rtsp_url, mask_url, normalize_rtsp_url  # noqa: E402


def record(entry, out_dir, seconds, fps, started):
    """錄單一攝影機。started 是兩支共用的起始時刻，用來對齊時戳。

    **斷線一律重連，不中止。** 串流可能在錄影中途凍結，
    早期版本一遇讀取失敗就結束該支，結果是「一支錄滿、另一支只有前幾分鐘」——
    兩支不重疊的素材對跨機評估毫無用處，而錄影時段是不可重來的。
    寧可素材中間有洞（時戳看得出來），也不要整段報廢。
    """
    camera_id = entry["camera_id"]
    url = normalize_rtsp_url(build_rtsp_url(
        entry["url"], entry.get("username"), entry.get("password")))

    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
    target = os.path.join(out_dir, camera_id)
    os.makedirs(target, exist_ok=True)
    interval = 1.0 / fps
    written, reconnects, next_at = 0, 0, started
    cap = None

    while time.time() - started < seconds:
        if cap is None:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap.release()
                cap = None
                print(f"[{camera_id}] 開啟失敗 {mask_url(url)}，2 秒後重試",
                      flush=True)
                time.sleep(2.0)
                continue
            # 重連後串流從當下開始，補寫過去的時戳沒有意義，直接對齊到現在
            next_at = max(next_at, time.time())

        # grab 只取封包不解碼，用來丟掉不需要的幀，避免累積延遲
        if time.time() < next_at:
            if not cap.grab():
                cap.release()
                cap = None
                reconnects += 1
                print(f"[{camera_id}] 丟棄積壓幀時中斷於第 {written} 幀，重連",
                      flush=True)
            continue
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            cap = None
            reconnects += 1
            print(f"[{camera_id}] 讀取中斷於第 {written} 幀，重連", flush=True)
            continue
        ms = int((time.time() - started) * 1000)
        # 中文路徑下 cv2.imwrite 會靜默失敗，一律用 imencode + 手動寫檔
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if ok:
            with open(os.path.join(target, f"{ms:08d}.jpg"), "wb") as fp:
                fp.write(buf.tobytes())
            written += 1
        next_at += interval

    if cap is not None:
        cap.release()
    print(f"[{camera_id}] {written} 幀、重連 {reconnects} 次 → {target}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True,
                        help="cameras.json（含帳密）")
    parser.add_argument("--out", required=True,
                        help="輸出目錄。**含現場影像，不可在 repo 內**")
    parser.add_argument("--seconds", type=int, default=180)
    parser.add_argument("--fps", type=float, default=10.0,
                        help="取樣幀率。線上處理約 12~19 fps，取 10 已足夠代表")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fp:
        cameras = json.load(fp)

    os.makedirs(args.out, exist_ok=True)
    # 兩支共用同一個起始時刻 —— 檔名時戳是之後對齊兩支畫面的唯一依據
    started = time.time()
    threads = [threading.Thread(target=record,
                                args=(c, args.out, args.seconds, args.fps, started),
                                name=c["camera_id"])
               for c in cameras]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as fp:
        json.dump({"started_epoch": started, "seconds": args.seconds,
                   "fps": args.fps,
                   "cameras": [c["camera_id"] for c in cameras]}, fp, indent=2)
    print("完成", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
