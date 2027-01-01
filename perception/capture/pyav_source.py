"""PyAV 擷取工作者 —— 唯一的工作是 read → replace。

## 硬規則

    while running:
        frame = read()
        latest_frame.replace(frame)

以下**一律不得出現在這個檔案裡**：

    YOLO / OCR / Tracker / JPEG encode / HTTP publish / Fusion / Snapshot / Database

理由不是潔癖。舊系統把讀取與推論放在同一個迴圈裡，於是「推論慢」與「讀取慢」
在指標上無法分辨，而實測顯示：串流本身完全正常（獨立探針 15 小時零異常、全程
30.0 fps），凍結卻只發生在感知層 —— 四次凍結、四次探針無恙。把讀取隔離出來，
是要讓「讀取會不會自己卡住」變成一個可以單獨回答的問題。

## 為什麼換 PyAV

不是因為 PyAV 比較好，而是因為需要 **PTS**。OpenCV 的 `VideoCapture` 取不到可靠的
串流時間戳，舊系統因此退而用 `time.time()`，那個語意錯誤是所有跨機時間問題的根源
（見 frame.py）。PyAV 直接給 packet/frame 的 pts 與 time_base。

換函式庫本身**不是**凍結問題的解答 —— 凍結的兩種可能機制（客戶端問題 vs
消費速度追不上造成的反壓）還沒分辨出來。Phase 1 就是要分辨它。

## 逾時

PyAV 的 `timeout` 參數吃 `(open_timeout, read_timeout)`，單位是**秒**。
這與 OpenCV 那組只能用參數列建構子傳、單位是毫秒的常數是兩回事，不要混。
"""

import logging
import re
import threading
import time

import av

from urls import mask_url

from .frame import Frame, stream_time_ms_of

log = logging.getLogger("capture")

# **例外訊息會整段夾帶 URL，而 URL 含帳密。** PyAV／FFmpeg 的錯誤字串長這樣：
#
#     Server returned 5XX Server Error reply: 'rtsp://admin:pw@192.0.2.1/Src/...'
#
# 光是「不主動印 URL」不夠 —— 帳密與 IP 會直接寫進 stdout 與 metrics
# 檔案。任何要外流的字串都必須先過 `_redact`。
#
# 樣式刻意跳過**已經遮過**的字串（`:***@` 的 lookahead）：不跳過的話會把
# `mask_url` 留下的帳號也一起蓋掉，而帳號對除錯有用（是哪個帳號被拒絕），
# 且與 `urls.mask_url` 的既有行為不一致。
_CREDENTIAL_RE = re.compile(r"://[^/\s'\"]*:(?!\*\*\*@)[^/\s'\"]*@")


# 失敗要分類，**不能全部記成同一個 reconnect 計數器**。
#
# 攝影機在網路上不可達時會連續重連（`[Errno 113] No route to host`）。那是**健康行為**（正確偵測、正確重連、
# 自己恢復），與「串流還在但我們自己讀不到」是完全不同的事。
# 混在一起只看到重連次數很多，下一個人會誤判成擷取層很不穩。
FAILURE_NETWORK = "network_unreachable"
FAILURE_TIMEOUT = "read_timeout"
FAILURE_DECODE = "decode"
FAILURE_OTHER = "other"

_NETWORK_MARKERS = ("no route to host", "connection refused",
                    "network is unreachable", "host is unreachable",
                    "connection reset", "broken pipe")
_TIMEOUT_MARKERS = ("timed out", "timeout", "immediate exit requested")


def classify_failure(message):
    """把例外訊息歸到一個失敗類別。訊息已經過 `_redact`。"""
    lowered = message.lower()
    if any(marker in lowered for marker in _NETWORK_MARKERS):
        return FAILURE_NETWORK
    if any(marker in lowered for marker in _TIMEOUT_MARKERS):
        return FAILURE_TIMEOUT
    if "decode" in lowered or "invalid data" in lowered:
        return FAILURE_DECODE
    return FAILURE_OTHER


def _redact(text, url=None):
    """遮蔽字串裡的帳密。先精確取代已知 URL，再用樣式掃過剩下的。

    兩道是刻意的：FFmpeg 有時會重組 URL（改變編碼或補上預設 port），
    精確取代就對不上，那時要靠樣式擋住。
    """
    text = str(text)
    if url:
        text = text.replace(url, mask_url(url))
    return _CREDENTIAL_RE.sub("://***:***@", text)

DEFAULT_OPEN_TIMEOUT_S = 5.0
DEFAULT_READ_TIMEOUT_S = 5.0

# 超過這個讀取耗時就當成一次「卡住」事件逐筆記錄。
# 取 1000 ms 是因為 30 fps 的正常間隔是 33 ms，而獨立探針實測最大間隔約 600 ms ——
# 1 秒已經明顯超出串流本身的正常抖動。
STALL_THRESHOLD_MS = 1000.0


class PyAvCaptureWorker(threading.Thread):
    """獨立執行緒的擷取工作者。

    與 Consumer 之間只透過 `LatestFrameStore` 交接，**不共用任何其他狀態**，
    也不會因為 Consumer 停止而被阻塞。
    """

    daemon = True

    def __init__(self, camera_id, url, store, metrics,
                 open_timeout_s=DEFAULT_OPEN_TIMEOUT_S,
                 read_timeout_s=DEFAULT_READ_TIMEOUT_S,
                 report_interval_s=1.0):
        super().__init__(name=f"capture-{camera_id}")
        self._camera_id = camera_id
        self._url = url
        self._store = store
        self._metrics = metrics
        self._open_timeout_s = open_timeout_s
        self._read_timeout_s = read_timeout_s
        self._report_interval_s = report_interval_s
        self._stop_event = threading.Event()

        self.reconnect_count = 0
        self.exception_count = 0
        self.pts_regression_count = 0
        # 依類別分開記，見 classify_failure 的說明
        self.failure_kinds = {}

    def stop(self):
        self._stop_event.set()

    # ── 連線 ──────────────────────────────────────────────────────────
    def _open(self):
        """開啟串流。**不印 URL** —— 內含帳密。"""
        return av.open(
            self._url,
            options={
                "rtsp_transport": "tcp",
                # 緩衝拉到最小：這是即時系統，函式庫層的緩衝只會讓畫面變舊
                "fflags": "nobuffer",
                "flags": "low_delay",
            },
            timeout=(self._open_timeout_s, self._read_timeout_s),
        )

    # ── 主迴圈 ────────────────────────────────────────────────────────
    def run(self):
        while not self._stop_event.is_set():
            container = None
            try:
                log.info("[%s] 開啟串流（open %.1fs / read %.1fs）",
                         self._camera_id, self._open_timeout_s,
                         self._read_timeout_s)
                container = self._open()
                log.info("[%s] 已連上", self._camera_id)
                self._pump(container)
            except Exception as exc:                      # noqa: BLE001
                # 這裡刻意攔全部：擷取執行緒死掉等於整支攝影機黑掉，
                # 任何例外都必須變成「記錄 + 重連」，不能讓它逃出去。
                self.exception_count += 1
                safe = _redact(exc, self._url)
                kind = classify_failure(safe)
                self.failure_kinds[kind] = self.failure_kinds.get(kind, 0) + 1
                log.warning("[%s] 擷取例外（%s）：%s",
                            self._camera_id, kind, safe)
                self._metrics.write("capture_exception", {
                    "error": safe,
                    "failure_kind": kind,
                    "exception_count": self.exception_count,
                    "failure_kinds": dict(self.failure_kinds),
                })
            finally:
                if container is not None:
                    try:
                        container.close()
                    except Exception:                     # noqa: BLE001
                        pass

            if self._stop_event.is_set():
                break
            self.reconnect_count += 1
            self._metrics.write("capture_reconnect", {
                "reconnect_count": self.reconnect_count,
            })
            log.warning("[%s] 2 秒後重連（累計 %d 次）",
                        self._camera_id, self.reconnect_count)
            self._stop_event.wait(2.0)

    def _pump(self, container):
        """從已開啟的容器持續取幀，直到串流結束或出錯。"""
        stream = container.streams.video[0]
        # 只解關鍵路徑需要的東西；執行緒交給 FFmpeg 自己排
        stream.thread_type = "AUTO"
        time_base = stream.time_base

        read_samples = []
        convert_samples = []
        interval_samples = []
        frames = 0
        last_frame_ns = None
        last_stream_ms = None
        window_started = time.monotonic()

        decoder = container.decode(video=0)

        while not self._stop_event.is_set():
            # ── 讀取（含解碼）───────────────────────────────────────
            read_started = time.monotonic_ns()
            try:
                av_frame = next(decoder)
            except StopIteration:
                log.warning("[%s] 串流結束", self._camera_id)
                return
            read_done = time.monotonic_ns()
            read_ms = (read_done - read_started) / 1_000_000.0

            # ── 轉成 ndarray ────────────────────────────────────────
            # 這是唯一允許在擷取執行緒做的「加工」——它是產生一張可用畫面的
            # 固有成本，不是額外的工作。**單獨計時**，因為如果它意外地貴，
            # 那就等於擷取執行緒被拖慢，必須看得出來。
            image = av_frame.to_ndarray(format="bgr24")
            convert_done = time.monotonic_ns()
            convert_ms = (convert_done - read_done) / 1_000_000.0

            stream_ms = stream_time_ms_of(av_frame.pts, time_base)

            # ── PTS 單調性 ──────────────────────────────────────────
            # PTS 倒退代表時間軸不可信，而跨機關聯完全依賴它 —— 一定要告警，
            # 不能默默吃掉。
            if stream_ms is not None and last_stream_ms is not None \
                    and stream_ms < last_stream_ms:
                self.pts_regression_count += 1
                self._metrics.write("pts_regression", {
                    "previous_stream_ms": last_stream_ms,
                    "current_stream_ms": stream_ms,
                    "pts_regression_count": self.pts_regression_count,
                }, stream_time_ms=stream_ms)
                log.warning("[%s] PTS 倒退：%s → %s",
                            self._camera_id, last_stream_ms, stream_ms)
            if stream_ms is not None:
                last_stream_ms = stream_ms

            frame = Frame(
                image=image,
                pts=av_frame.pts,
                time_base=time_base,
                stream_time_ms=stream_ms,
                received_monotonic_ns=convert_done,
                received_wallclock_ms=int(time.time() * 1000),
            )
            self._store.replace(frame)

            # ── 統計 ────────────────────────────────────────────────
            is_first_frame = last_frame_ns is None

            frames += 1
            read_samples.append(read_ms)
            convert_samples.append(convert_ms)
            if not is_first_frame:
                interval_samples.append(
                    (convert_done - last_frame_ns) / 1_000_000.0)
            last_frame_ns = convert_done

            if is_first_frame:
                # 連線後第一幀包含串流協商與等第一個關鍵幀，本來就是秒級。
                # 混進 capture_stall 會讓**每一次重連都偽裝成一次凍結** ——
                # 那正好是我們要量的東西，不能被自己的雜訊淹掉。分開記。
                self._metrics.write("first_frame_latency", {
                    "read_ms": read_ms,
                }, stream_time_ms=stream_ms)
                log.info("[%s] 首幀 %.0f ms", self._camera_id, read_ms)
            elif read_ms >= STALL_THRESHOLD_MS:
                # 卡住要逐筆記，才能跟獨立探針對時
                self._metrics.write("capture_stall", {
                    "read_ms": read_ms,
                }, stream_time_ms=stream_ms)
                log.warning("[%s] 讀取阻塞 %.0f ms", self._camera_id, read_ms)

            elapsed = time.monotonic() - window_started
            if elapsed >= self._report_interval_s:
                self._report(elapsed, frames, read_samples, convert_samples,
                             interval_samples, stream_ms)
                read_samples = []
                convert_samples = []
                interval_samples = []
                frames = 0
                window_started = time.monotonic()

    def _report(self, elapsed, frames, read_samples, convert_samples,
                interval_samples, stream_ms):
        from .metrics import summarize

        counters = self._store.snapshot_counters()
        self._metrics.write("capture", {
            "window_s": round(elapsed, 3),
            "capture_fps": round(frames / elapsed, 2) if elapsed else 0.0,
            "capture_read_ms": summarize(read_samples),
            "convert_ms": summarize(convert_samples),
            "frame_interval_ms": summarize(interval_samples),
            "reconnect_count": self.reconnect_count,
            "exception_count": self.exception_count,
            # **看 reconnect_count 之前先看這個。** 網路不可達造成的重連是
            # 健康行為，與擷取層自己讀不到是兩回事。
            "failure_kinds": dict(self.failure_kinds),
            "pts_regression_count": self.pts_regression_count,
            "latest_frame_replaced_count": counters["replaced_count"],
            "published_count": counters["published_count"],
            "taken_count": counters["taken_count"],
        }, stream_time_ms=stream_ms)
