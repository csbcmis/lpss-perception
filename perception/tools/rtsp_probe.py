"""獨立的 RTSP 讀取探針：判斷串流停送發生在我們的程式裡，還是在程式之外。

**這支工具存在的唯一目的是回答一個二選一的問題。** 感知層的畫面凍結時，可能是：

  (a) 串流真的停送（網路、交換器、攝影機）→ **換掉擷取層也沒有用**
  (b) 我們這個 RTSP 客戶端的問題       → 換掉擷取層（PyAV）才有正當理由

分辨方式是同時跑第二個**完全獨立**的客戶端讀同一支攝影機：兩邊同時停就是 (a)，
只有感知層停就是 (b)。沒有這個實驗，重寫是賭。

**刻意只 grab 不 retrieve。** `grab()` 只做解多工不做完整解碼，CPU 與記憶體
成本極低 —— 這支要能與感知層並存而不搶資源（同一個容器裡再跑一個
完整解碼的測試會耗盡記憶體）。

用法：
    python tools/rtsp_probe.py --camera CAM1 --gap-ms 1000
"""

import argparse
import json
import logging
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from edge.sources import OPEN_TIMEOUT_MS, READ_TIMEOUT_MS  # noqa: E402
from urls import build_rtsp_url, normalize_rtsp_url        # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    stream=sys.stdout)
log = logging.getLogger("rtsp-probe")


def load_camera(camera_id):
    """從 CAMERAS_CONFIG 取出該支的連線設定。**不印 URL** —— 含帳密。"""
    path = os.environ.get("CAMERAS_CONFIG")
    if not path or not os.path.isfile(path):
        raise SystemExit(f"找不到攝影機設定：CAMERAS_CONFIG={path}")
    with open(path, encoding="utf-8") as handle:
        cameras = json.load(handle)
    for camera in cameras:
        if camera.get("camera_id") == camera_id:
            return camera
    raise SystemExit(f"設定裡沒有 {camera_id}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", required=True)
    parser.add_argument("--gap-ms", type=float, default=1000.0,
                        help="間隔超過此值就記一行（預設 1000 ms）")
    parser.add_argument("--report-s", type=float, default=60.0)
    args = parser.parse_args()

    camera = load_camera(args.camera)
    url = normalize_rtsp_url(build_rtsp_url(
        camera["url"], camera.get("username"), camera.get("password")))

    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
    log.info("[探針 %s] 開啟串流（逾時 open %d ms / read %d ms）",
             args.camera, OPEN_TIMEOUT_MS, READ_TIMEOUT_MS)

    gaps, frames = [], 0
    report_at = time.time()
    cap = None
    last = time.perf_counter()

    while True:
        if cap is None:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS,
            ])
            if not cap.isOpened():
                log.warning("[探針 %s] 開啟失敗，2 秒後重試", args.camera)
                cap.release()
                cap = None
                time.sleep(2.0)
                continue
            log.info("[探針 %s] 已連上", args.camera)
            last = time.perf_counter()

        ok = cap.grab()
        now = time.perf_counter()
        gap_ms = (now - last) * 1000.0
        last = now

        if not ok:
            # **停送的時刻要精確到秒，才能跟感知層的 log 對時。**
            log.warning("[探針 %s] grab 失敗（距上一幀 %.0f ms）—— 重新連線",
                        args.camera, gap_ms)
            cap.release()
            cap = None
            continue

        frames += 1
        gaps.append(gap_ms)
        if gap_ms >= args.gap_ms:
            log.warning("[探針 %s] 幀間隔 %.0f ms", args.camera, gap_ms)

        if time.time() - report_at >= args.report_s:
            window = time.time() - report_at
            ordered = sorted(gaps)
            def pct(p):
                if not ordered:
                    return 0.0
                return ordered[min(len(ordered) - 1,
                                   int(round((len(ordered) - 1) * p / 100.0)))]
            log.info("[探針 %s] %.0f 秒：%d 幀（%.1f fps）"
                     "／幀間隔 p50 %.0f p95 %.0f 最大 %.0f ms",
                     args.camera, window, frames, frames / window,
                     pct(50), pct(95), pct(100))
            gaps, frames = [], 0
            report_at = time.time()


if __name__ == "__main__":
    main()
