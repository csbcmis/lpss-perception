"""Python 層配置量的定期快照（tracemalloc），找「每幀都漏一點」的持有者。

只在環境變數 `MEM_TRACE=1` 時啟用；沒設就是零成本、不 import tracemalloc 以外的東西。
啟用時每 `MEM_TRACE_INTERVAL_S`（預設 600）秒印一行：process RSS、tracemalloc 追到的
Python 配置總量，以及**與上一次快照相比**成長最多的 5 個配置點（檔案:行）。
RSS 漲而 tracemalloc 總量不漲 → 洩漏在原生層（glibc 碎片、PyAV、OpenCV、onnxruntime），
不是 Python 物件；兩者一起漲 → 看 top 5 就是持有者。

**這是診斷工具，驗證完要關**（把環境變數 MEM_TRACE 拿掉或設 0）：tracemalloc 開著
會多 10～20% CPU 與追蹤用的記憶體，長期開著會把要量的東西一起量進去。
啟動時與每次快照都會印提醒，就是怕忘了。

**快照會鎖 GIL**：2026-09-14 實測，heap 4 GB、堆疊 10 層時每次 `take_snapshot` +
`compare_to` 讓整個 process 停數十秒，RTSP 因此逾時、重連。所以堆疊層數預設 1（top 5 只看行號，夠用），間隔別短於 10 分鐘，
而且**只能短期開**：這一次開了 7 小時就找到 scipy splprep 的洩漏，關掉了。

用途：記憶體以固定速率成長，而 Python 層看得到的容器都有上限時，直接看配置點。
"""
import logging
import os
import threading
import time

log = logging.getLogger("memtrace")

DEFAULT_INTERVAL_S = 600
TOP_N = 5
REMINDER = "（MEM_TRACE 是診斷用，驗證完要關）"


def _rss_mb():
    """/proc/self/status 的 VmRSS，MB。非 Linux 回 None。"""
    try:
        with open("/proc/self/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def format_top(stats, top_n=TOP_N):
    """把 tracemalloc 的 StatisticDiff 清單整理成一行一個配置點。"""
    lines = []
    for st in stats[:top_n]:
        frame = st.traceback[0]
        lines.append(f"    {st.size_diff / 1024.0:+9.0f} KB  (總 {st.size / 1024.0:8.0f} KB, {st.count} 塊)  "
                     f"{frame.filename}:{frame.lineno}")
    return "\n".join(lines)


def _run(interval_s, frames):
    import tracemalloc
    tracemalloc.start(frames)
    previous = tracemalloc.take_snapshot()
    while True:
        time.sleep(interval_s)
        snapshot = tracemalloc.take_snapshot()
        current, peak = tracemalloc.get_traced_memory()
        # tracemalloc 自己存 traceback 也吃記憶體，且在配置點收斂前會成長——
        # 拿 RSS 斜率跟部署前的基準比時要把這一欄扣掉，否則會低估 malloc 調校的效果。
        overhead = tracemalloc.get_tracemalloc_memory()
        stats = snapshot.compare_to(previous, "lineno")
        rss = _rss_mb()
        log.info("記憶體快照：RSS %s MB（其中 tracemalloc 自身 %.0f MB，比基準時要扣掉），"
                 "Python 配置 %.0f MB（峰 %.0f MB）%s\n%s",
                 f"{rss:.0f}" if rss is not None else "?", overhead / 1048576.0,
                 current / 1048576.0, peak / 1048576.0, REMINDER, format_top(stats))
        previous = snapshot


def start_if_enabled(environ=None):
    """`MEM_TRACE=1` 才起一條 daemon 執行緒；否則回 None、什麼都不做。"""
    env = os.environ if environ is None else environ
    if env.get("MEM_TRACE", "").strip() not in ("1", "true", "yes"):
        return None
    try:
        interval_s = max(30, int(env.get("MEM_TRACE_INTERVAL_S", str(DEFAULT_INTERVAL_S))))
    except ValueError:
        interval_s = DEFAULT_INTERVAL_S
    try:
        frames = max(1, int(env.get("MEM_TRACE_FRAMES", "1")))
    except ValueError:
        frames = 1
    log.warning("MEM_TRACE 開著：每 %d 秒印 Python 配置快照（堆疊 %d 層），CPU 多 10~20%%，"
                "每次快照會鎖 GIL 讓串流停頓。這是找記憶體洩漏用的，"
                "**驗證完要把環境變數 MEM_TRACE 拿掉**。", interval_s, frames)
    thread = threading.Thread(target=_run, args=(interval_s, frames), daemon=True, name="memtrace")
    thread.start()
    return thread
