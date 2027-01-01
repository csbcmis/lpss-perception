"""自架 RTSP 實測 RtspSource：處理幀率、延遲漂移、斷線恢復。

**不連正式使用中的攝影機。** 攝影機的同時 session 數有限，多開連線可能連累正式服務。
改用自架 RTSP 伺服器重播測試畫面，送幀速度、停送、斷線都可以控制。

用法（伺服器與推流的執行檔自行準備，例如 mediamtx 與 ffmpeg）：

    1. 起 RTSP 伺服器（mediamtx 預設聽 8554）
    2. 印出推流指令後執行它（--fps 可給 30、29.97、27、1）：
         python tools/capture_soak.py --print-publish-cmd --fps 29.97 \\
             --url rtsp://127.0.0.1:8554/soak
    3. 跑實測：
         python tools/capture_soak.py --url rtsp://127.0.0.1:8554/soak \\
             --fps 29.97 --minutes 5
       對照舊版：--sources-file <舊版 edge/sources.py 的路徑>，或給 - 從標準輸入讀：
         git show <rev>:perception/edge/sources.py | python tools/capture_soak.py --sources-file - ...
       讀取端停頓注入：--reader-pause 60:3（每 60 秒讓讀取執行緒停 3 秒）

**畫面左上有一列 32 格黑白方塊，編碼推流端的幀序號**（ffmpeg geq 產生）。
推流端用 -re 依時間送幀，所以「此刻應該送到第幾張」可由時間推得；處理端拿到的
那張比它晚多少就是延遲。起點時間未知，因此報告的是**相對最小值的漂移**：
漂移持續成長＝積壓在某一層累積（交接槽看不到的那幾層也包含在內）。
"""

import argparse
import importlib.util
import logging
import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

log = logging.getLogger("capture_soak")

BAR_BITS = 32
BAR_CELL = 40          # 每格 40×40 px，壓縮後仍分得出黑白
BAR_HEIGHT = 40


def publish_cmd(url, fps, ffmpeg="ffmpeg"):
    """推流指令：1080p H.265 測試畫面＋左上幀序號條碼，依 fps 即時送出。"""
    rate = "30000/1001" if abs(fps - 29.97) < 1e-6 else f"{fps:g}"
    bar_w = BAR_BITS * BAR_CELL
    # 第 k 格 = 幀序號 N 的第 k 個位元；白 235／黑 16（limited range）
    geq = (f"geq=lum='if(mod(floor(N/pow(2,floor(X/{BAR_CELL}))),2),235,16)'"
           ":cb=128:cr=128")
    return (
        f'{ffmpeg} -hide_banner -loglevel warning -re '
        f'-f lavfi -i testsrc2=s=1920x1080:r={rate} '
        f'-f lavfi -i color=c=gray:s={bar_w}x{BAR_HEIGHT}:r={rate} '
        f'-filter_complex "[1:v]{geq}[bar];[0:v][bar]overlay=0:0:shortest=1,format=yuv420p" '
        f'-c:v libx265 -preset ultrafast -tune zerolatency -g 30 '
        f'-f rtsp -rtsp_transport tcp {url}'
    )


def decode_frame_number(image):
    """讀左上條碼。回傳幀序號；條碼糊掉（某格不黑不白）時回 None。"""
    if image is None or image.ndim < 2:
        return None
    gray = image if image.ndim == 2 else image.mean(axis=2)
    if gray.shape[0] < BAR_HEIGHT or gray.shape[1] < BAR_BITS * BAR_CELL:
        return None
    value = 0
    for bit in range(BAR_BITS):
        x0 = bit * BAR_CELL + BAR_CELL // 4
        cell = gray[BAR_HEIGHT // 4:BAR_HEIGHT * 3 // 4, x0:x0 + BAR_CELL // 2]
        level = float(cell.mean())
        if 70 < level < 180:
            return None
        if level >= 180:
            value |= 1 << bit
    return value


def load_sources(path):
    """載入要測的 edge/sources.py。不給路徑就用目前的版本。

    給舊版檔案時以 `edge` 套件的子模組身分載入，它的相對 import（`.source`）
    才解析得到同一份基底類。
    """
    if not path:
        from edge import sources
        return sources
    name = "edge._sources_under_test"
    if path == "-":
        # 從標準輸入讀，方便直接對照任一版：git show <rev>:perception/edge/sources.py | ...
        import edge                      # noqa: F401  先載入套件，相對 import 才找得到
        module = types.ModuleType(name)
        module.__package__ = "edge"
        sys.modules[name] = module
        exec(compile(sys.stdin.read(), "<stdin sources.py>", "exec"),  # noqa: S102
             module.__dict__)
        return module
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "edge"
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def install_reader_pause(module, every_s, pause_s):
    """讓讀取執行緒每 every_s 秒停 pause_s 秒（只在這支腳本裡包一層，不動正式程式）。"""
    reader_cls = getattr(module, "_RtspReader", None)
    if reader_cls is None:
        log.warning("這一版 sources.py 沒有讀取執行緒，--reader-pause 不適用")
        return
    original = reader_cls._read
    state = {"next": time.monotonic() + every_s}

    def pausing_read(self, cap):
        now = time.monotonic()
        if now >= state["next"]:
            state["next"] = now + every_s
            log.info("注入讀取端停頓 %.1f 秒", pause_s)
            time.sleep(pause_s)
        return original(self, cap)

    reader_cls._read = pausing_read


def _pct(values, q):
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round((len(ordered) - 1) * q / 100.0)))]


def run(args):
    module = load_sources(args.sources_file)
    if args.reader_pause:
        every, pause = (float(v) for v in args.reader_pause.split(":"))
        install_reader_pause(module, every, pause)

    source = module.RtspSource("SOAK", args.url)
    period = 1.0 / args.loop_fps
    infer_s = args.infer_ms / 1000.0
    end = time.monotonic() + args.minutes * 60.0

    lag_floor = None            # 目前看過的最小延遲（幀），當作 0 點
    window_start = time.monotonic()
    processed, read_ms, drift_ms, bad = 0, [], [], 0
    last_dropped, last_reconnects = 0, 0
    print("時間     處理fps  讀取p50/最大ms  丟棄  重連  收到fps  擷取讀取p50/最大ms"
          "  交接年齡p95ms  漂移p50/最大ms  條碼失敗", flush=True)

    while time.monotonic() < end:
        loop_started = time.monotonic()
        frame = source.read()
        waited = (time.monotonic() - loop_started) * 1000.0
        if frame is None:
            time.sleep(0.01)
        else:
            processed += 1
            read_ms.append(waited)
            number = decode_frame_number(frame.image)
            if number is None:
                bad += 1
            else:
                # 推流端此刻應送到第 (t × fps) 張；拿到的是第 number 張
                lag = time.monotonic() * args.fps - number
                lag_floor = lag if lag_floor is None else min(lag_floor, lag)
                drift_ms.append((lag - lag_floor) / args.fps * 1000.0)
            time.sleep(infer_s)          # 模擬推論
            spare = period - (time.monotonic() - loop_started)
            if spare > 0:
                time.sleep(spare)

        elapsed = time.monotonic() - window_start
        if elapsed >= args.report_s:
            dropped = getattr(source, "dropped_frames", 0)
            reconnects = source.stats.reconnects
            cap = (source.pop_capture_stats()
                   if hasattr(source, "pop_capture_stats") else None)
            capture_cols = ("%7.1f  %7.0f/%-7.0f  %12.0f" % (
                cap["frames"] / elapsed, _pct(cap["read_ms"], 50),
                _pct(cap["read_ms"], 100), _pct(cap["handoff_age_ms"], 95))
                if cap else "      -        -/-              -")
            print("%s  %6.1f  %6.0f/%-7.0f %5d %5d  %s  %6.0f/%-7.0f %6d" % (
                time.strftime("%H:%M:%S"), processed / elapsed,
                _pct(read_ms, 50), _pct(read_ms, 100),
                dropped - last_dropped, reconnects - last_reconnects,
                capture_cols, _pct(drift_ms, 50), _pct(drift_ms, 100), bad),
                flush=True)
            last_dropped, last_reconnects = dropped, reconnects
            window_start = time.monotonic()
            processed, read_ms, drift_ms, bad = 0, [], [], 0

    source.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", required=True,
                        help="自架 RTSP 伺服器的網址（不要指向現場攝影機）")
    parser.add_argument("--fps", type=float, required=True,
                        help="推流端的幀率，與推流指令一致（算延遲漂移要用）")
    parser.add_argument("--minutes", type=float, default=5.0)
    parser.add_argument("--loop-fps", type=float, default=15.0,
                        help="處理迴圈上限，對應 main.py 的 LOOP_FPS")
    parser.add_argument("--infer-ms", type=float, default=40.0,
                        help="模擬推論耗時（推論 p50 約 33～40 ms）")
    parser.add_argument("--report-s", type=float, default=10.0)
    parser.add_argument("--sources-file",
                        help="要測的 edge/sources.py（對照舊版用），- 為標準輸入，"
                             "不給就測目前版本")
    parser.add_argument("--reader-pause",
                        help="每 N 秒讓讀取執行緒停 M 秒，格式 N:M")
    parser.add_argument("--print-publish-cmd", action="store_true",
                        help="只印出推流指令")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    if args.print_publish_cmd:
        print(publish_cmd(args.url, args.fps, args.ffmpeg))
        return
    run(args)


if __name__ == "__main__":
    main()
