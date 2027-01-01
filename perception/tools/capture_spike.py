"""Phase 1 Capture Spike —— 只驗擷取層，不接任何感知功能。

**這支存在的目的是回答三個問題，不是做功能。**

    Q1  新的 Capture Path 能否消除我們自己的讀取凍結？
    Q2  Capture 與 Consumer 解耦後，Frame 是否仍保持即時？
    Q3  串流 PTS 能否取得並正確保存？

刻意**不接**：YOLO / 追蹤器 / OCR / Fusion / MJPEG / RPC / Evidence。
接了就分不出「凍結是擷取造成的」還是「凍結是推論造成的」——
舊系統正是因為兩者綁在同一個迴圈裡，查了兩天查不出來。

## Dummy Consumer 為什麼要能刻意變慢

Q2 驗的是「Consumer 慢的時候 Capture 會不會被拖下去」。Consumer 不慢就驗不到。
所以提供兩個旋鈕：

    --consumer-ms       每幀假裝處理幾毫秒（預設 70，≈ 舊系統推論的 p95）
    --freeze-every N --freeze-for M
                        每 N 秒讓 Consumer 完全停 M 秒

**凍結模式是這支工具最重要的部分。** 如果 Consumer 停 30 秒而 capture_fps 掉下來，
就證明反壓存在 —— 那正是舊系統凍結的嫌疑機制，而且證明了換函式庫救不了。

用法：
    python capture_spike.py --camera A1 --metrics /metrics/capture-A1.jsonl \
        --consumer-ms 70 --freeze-every 600 --freeze-for 30
"""

import argparse
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from capture.metrics import MetricsWriter, summarize   # noqa: E402
from capture.pyav_source import PyAvCaptureWorker      # noqa: E402
from capture.store import LatestFrameStore             # noqa: E402
from urls import build_rtsp_url, normalize_rtsp_url    # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    stream=sys.stdout)
log = logging.getLogger("capture-spike")


def load_camera(camera_id):
    """從 CAMERAS_CONFIG 取連線設定。**不印 URL** —— 含帳密。

    與感知層、探針共用同一份 Secret。**不要讓這支有自己的一份設定** ——
    兩份漂開之後，量的可能是別支攝影機，而那看不出來。
    """
    path = os.environ.get("CAMERAS_CONFIG")
    if not path or not os.path.isfile(path):
        raise SystemExit(f"找不到攝影機設定：CAMERAS_CONFIG={path}")
    with open(path, encoding="utf-8") as handle:
        cameras = json.load(handle)
    for camera in cameras:
        if camera.get("camera_id") == camera_id:
            return camera
    raise SystemExit(f"設定裡沒有 {camera_id}")


def run_consumer(store, metrics, args):
    """Dummy Consumer：只量 frame age，不做任何真實處理。

    量兩個時間點是刻意的：

        frame_age_when_inference_started   取到手時畫面多舊
        frame_age_when_inference_finished  處理完時畫面多舊

    前者是判斷即時性的依據。**inference_fps 高不代表處理的是即時畫面** ——
    一個落後 3 秒的管線也可以跑得很順，舊系統就有這個盲點。
    """
    age_started = []
    age_finished = []
    processed = 0
    window_started = time.monotonic()
    started_at = time.monotonic()
    frozen_until = None

    while True:
        now = time.monotonic()

        # ── 刻意凍結 Consumer ──────────────────────────────────────
        if args.freeze_every > 0:
            cycle = (now - started_at) % args.freeze_every
            in_freeze = cycle < args.freeze_for
            if in_freeze:
                if frozen_until is None:
                    frozen_until = now + (args.freeze_for - cycle)
                    log.warning("Consumer 刻意停止 %.0f 秒 —— "
                                "觀察 capture_fps 會不會跟著掉", args.freeze_for)
                    metrics.write("consumer_freeze_begin",
                                  {"freeze_for_s": args.freeze_for})
                time.sleep(0.2)
                continue
            if frozen_until is not None:
                frozen_until = None
                log.info("Consumer 恢復")
                metrics.write("consumer_freeze_end", {})

        frame = store.take(timeout=1.0)
        if frame is None:
            continue

        take_ns = time.monotonic_ns()
        age_start = frame.age_ms(take_ns)

        # 假裝在推論
        if args.consumer_ms > 0:
            time.sleep(args.consumer_ms / 1000.0)

        age_end = frame.age_ms(time.monotonic_ns())

        processed += 1
        age_started.append(age_start)
        age_finished.append(age_end)

        elapsed = time.monotonic() - window_started
        if elapsed >= 1.0:
            counters = store.snapshot_counters()
            metrics.write("consumer", {
                "window_s": round(elapsed, 3),
                "consumer_fps": round(processed / elapsed, 2),
                "frame_age_when_inference_started": summarize(age_started),
                "frame_age_when_inference_finished": summarize(age_finished),
                "consumer_skip_count": counters["replaced_count"],
            }, stream_time_ms=frame.stream_time_ms)
            age_started = []
            age_finished = []
            processed = 0
            window_started = time.monotonic()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", required=True)
    parser.add_argument("--metrics", required=True,
                        help="JSONL 輸出路徑")
    parser.add_argument("--consumer-ms", type=float, default=70.0,
                        help="Consumer 每幀假裝處理幾毫秒（預設 70）")
    parser.add_argument("--freeze-every", type=float, default=0.0,
                        help="每幾秒讓 Consumer 完全停一次（0＝不停）")
    parser.add_argument("--freeze-for", type=float, default=30.0,
                        help="每次停多久")
    parser.add_argument("--open-timeout", type=float, default=5.0)
    parser.add_argument("--read-timeout", type=float, default=5.0)
    args = parser.parse_args()

    camera = load_camera(args.camera)
    url = normalize_rtsp_url(build_rtsp_url(
        camera["url"], camera.get("username"), camera.get("password")))

    metrics = MetricsWriter(args.metrics, args.camera)
    store = LatestFrameStore()
    worker = PyAvCaptureWorker(args.camera, url, store, metrics,
                               open_timeout_s=args.open_timeout,
                               read_timeout_s=args.read_timeout)

    log.info("[%s] Capture Spike 啟動：consumer %.0f ms／凍結 每 %.0f 秒停 %.0f 秒",
             args.camera, args.consumer_ms, args.freeze_every, args.freeze_for)
    metrics.write("spike_start", {
        "consumer_ms": args.consumer_ms,
        "freeze_every_s": args.freeze_every,
        "freeze_for_s": args.freeze_for,
        "open_timeout_s": args.open_timeout,
        "read_timeout_s": args.read_timeout,
    })

    worker.start()
    try:
        run_consumer(store, metrics, args)
    except KeyboardInterrupt:
        pass
    finally:
        worker.stop()
        store.close()
        metrics.close()


if __name__ == "__main__":
    main()
