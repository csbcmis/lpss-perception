"""影像來源抽象層。

三種來源都是實際需求：MJPEG 讀牌、RTSP 追蹤、錄影檔回放調參。
它們的差別只在「怎麼拿到一張 BGR 影像」，其餘行為（時戳、重連、統計）
完全相同，因此用 template method：子類只實作 _open / _read_raw / _close。

I/O 與邏輯刻意分離 —— MjpegParser 與 MonotonicClock 都是純函式邏輯，
不碰網路也不碰時鐘，否則 multipart 分塊、時鐘回退、退避遞增這些
真正容易出錯的地方就只能靠真攝影機驗證。
"""

import logging
import re
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

# 時鐘回退超過此值視為設定錯誤（NTP 未對齊），計數以便回報。
# 低於此值當作正常抖動。
BACKWARD_TOLERANCE_MS = 1000

# 「不報錯但也不給幀」超過這麼久就重連。
# 必須明顯大於「來源幀率低於輪詢速度」造成的正常空檔（毫秒等級），
# 又要小於人察覺畫面凍結的時間。OpenCV 對 RTSP 的內建逾時是 30 秒，
# 取 10 秒可以在它逾時之前就先動作。
DEFAULT_STALL_TIMEOUT_S = 10.0

# 單幀 MJPEG 實測約 450 KB，緩衝上限需明顯大於單幀但必須有界。
DEFAULT_MAX_BUFFER = 8 * 1024 * 1024

_CONTENT_LENGTH = re.compile(rb"[Cc]ontent-[Ll]ength:[ \t]*(\d+)")
_HEADER_ENDS = (b"\r\n\r\n", b"\n\n")
_JPEG_SOI = b"\xff\xd8"


class MjpegParser:
    """把 HTTP multipart 位元組流切成一張張完整 JPEG。

    刻意不依賴 boundary 字串：實測有攝影機宣告 `boundary=--myboundary`，
    與規範的「分隔線 = '--' + boundary」對不上，照規範解析會失敗。
    改為定位 Content-Length、讀取指定長度、驗證 JPEG SOI —— 對 boundary
    格式變異免疫。

    代價是必須有 Content-Length。常見攝影機會送；若日後遇到不送的裝置，
    資料會累積到緩衝上限後被丟棄並計入 dropped_bytes，不會安靜地吃光記憶體。
    """

    def __init__(self, max_buffer=DEFAULT_MAX_BUFFER):
        self._buf = b""
        self._max_buffer = max_buffer
        self._stats = {"frames": 0, "skipped": 0, "dropped_bytes": 0}

    @property
    def buffer_size(self):
        """目前緩衝的位元組數。"""
        return len(self._buf)

    @property
    def stats(self):
        """frames 成功解出、skipped 非 JPEG 而丟棄、dropped_bytes 超限丟棄。"""
        return dict(self._stats)

    def feed(self, chunk):
        """餵入一段位元組，回傳這次能解出的完整 JPEG 清單（可能為空）。"""
        self._buf += chunk
        frames = []
        while True:
            frame, consumed = self._extract_one()
            if frame is not None:
                frames.append(frame)
            if not consumed:
                break
        return frames

    def _extract_one(self):
        """嘗試取出一個區段。回傳 (jpeg 或 None, 是否消耗了資料)。"""
        m = _CONTENT_LENGTH.search(self._buf)
        if m is None:
            self._trim_if_oversized()
            return None, False

        body_start = self._find_body_start(m.end())
        if body_start is None:
            self._trim_if_oversized()
            return None, False

        length = int(m.group(1))
        body_end = body_start + length
        if len(self._buf) < body_end:
            return None, False          # payload 還沒收完，等下一次 feed

        payload = self._buf[body_start:body_end]
        self._buf = self._buf[body_end:]

        # Content-Length 前的任何內容（boundary、其他標頭、串流開頭的雜訊）
        # 都隨這次切割一併丟掉，因此開頭有垃圾不會讓解析永久卡住。
        if length == 0 or not payload.startswith(_JPEG_SOI):
            self._stats["skipped"] += 1
            return None, True

        self._stats["frames"] += 1
        return payload, True

    def _find_body_start(self, search_from):
        """找標頭區塊結束處，回傳 body 起始位移；標頭未收完則回 None。"""
        rest = self._buf[search_from:]
        found = [(rest.find(sep), len(sep)) for sep in _HEADER_ENDS]
        found = [(pos, size) for pos, size in found if pos >= 0]
        if not found:
            return None
        pos, size = min(found)
        return search_from + pos + size

    def _trim_if_oversized(self):
        """緩衝超限時丟棄前半，保留尾端以免切斷正在到達的標頭。"""
        if len(self._buf) <= self._max_buffer:
            return
        keep = self._max_buffer // 2
        self._stats["dropped_bytes"] += len(self._buf) - keep
        log.warning("MJPEG 緩衝超過 %d bytes 且找不到有效區段，丟棄前段",
                    self._max_buffer)
        self._buf = self._buf[-keep:]


class MonotonicClock:
    """產生嚴格單調遞增的毫秒時戳。

    重複或倒退的時戳會讓同一條軌跡的多幀讀牌無法排序，投票的樣本順序就亂了。
    節點時鐘偏移時，NTP 校正會讓系統時間回跳。
    """

    def __init__(self, now_fn=None):
        self._now = now_fn or (lambda: int(time.time() * 1000))
        self._last = None
        self.backward_jumps = 0

    def peek_ms(self):
        """看現在幾點，**不推進序列**。

        判斷「距離上一幀多久」用這個。若改用 next_ms 會消耗時戳並影響
        影格編號，讓沒有讀到畫面的輪詢也在推進時間軸。
        """
        return int(self._now())

    def next_ms(self):
        """取下一個時戳。與上次相同或更早時強制 +1。"""
        t = int(self._now())
        if self._last is None:
            self._last = t
            return t
        if t <= self._last:
            if t < self._last - BACKWARD_TOLERANCE_MS:
                self.backward_jumps += 1
                log.warning("時鐘回退 %d ms，可能是 NTP 未對齊", self._last - t)
            self._last += 1
        else:
            self._last = t
        return self._last


@dataclass(eq=False)
class Frame:
    """一幀影像與其時戳。eq=False 因為 ndarray 無法直接比較真值。"""

    image: object            # BGR ndarray
    timestamp_ms: int
    seq: int                 # 該來源內單調遞增，用於偵測掉幀
    source_id: str


@dataclass
class SourceStats:
    """餵給 gRPC CameraHealth 的統計。"""

    frames_read: int = 0
    reconnects: int = 0
    read_errors: int = 0
    # 「不報錯但也不給幀」而觸發重連的次數。與 read_errors 分開計 ——
    # 那是兩種不同的故障，混在一起就分不出攝影機是斷線還是停滯。
    stalls: int = 0
    last_frame_ms: int = 0
    fps: float = 0.0                 # 實際讀取速率，非來源宣告值
    last_error: str = ""


class FrameSource(ABC):
    """影像來源基底。子類只需實作 _open / _read_raw / _close。

    read() 永不拋例外 —— 讀取失敗時記錄、重連、回傳 None，讓 worker 主循環
    保持存活。單支攝影機斷線不該讓整個 process 掉線。

    迭代語意是「讀到來源結束」，適合檔案回放；即時串流的 None 只代表
    這一刻沒有新幀，因此 worker 主循環應直接用 read() 自行控制重試節奏，
    不要用 for 迴圈。
    """

    def __init__(self, source_id, now_fn=None, sleep_fn=None,
                 backoff_start=1.0,
                 # **上限必須大於攝影機釋放 RTSP session 所需的時間。**
                 # 攝影機的同時 session 數有限，斷線後要一段時間才會
                 # 判定舊 session 死亡並回收。退避上限若小於它，
                 # 每次重試都在釋放完成前敲進去、把計時器重設，於是**永遠**
                 # 開不回來 —— 不是「比較慢恢復」，是根本不會恢復。
                 backoff_max=90.0, fps_window=10,
                 stall_timeout_s=DEFAULT_STALL_TIMEOUT_S):
        self.source_id = source_id
        self._clock = MonotonicClock(now_fn=now_fn)
        self._sleep = sleep_fn or time.sleep
        self._backoff_start = backoff_start
        self._backoff_max = backoff_max
        self._backoff = backoff_start
        # 只有「第一次嘗試」可以不等。之後每一次重開都必須退避 ——
        # 沒有這個區分的話，服務啟動時的第一次讀取也會白等一秒。
        self._first_attempt = True
        self._stall_timeout_ms = stall_timeout_s * 1000.0
        self._last_frame_ms = None
        self._is_open = False
        self._seq = 0
        self._recent = deque(maxlen=fps_window + 1)
        self._stats = SourceStats()

    # ── 子類實作 ────────────────────────────────────

    @abstractmethod
    def _open(self):
        """建立連線或開檔。失敗請拋例外。"""

    @abstractmethod
    def _read_raw(self):
        """回傳一張 BGR ndarray，暫時無資料回 None，連線壞掉請拋例外。"""

    @abstractmethod
    def _close(self):
        """釋放資源。須可重複呼叫。"""

    # ── 通用行為 ────────────────────────────────────

    @property
    def is_open(self):
        """是否已開啟。"""
        return self._is_open

    @property
    def stats(self):
        """目前統計。"""
        return self._stats

    def open(self):
        """開啟來源。已開啟時為 no-op。"""
        if self._is_open:
            return
        self._open()
        self._is_open = True
        log.info("[%s] 已開啟", self.source_id)

    def close(self):
        """關閉來源。未開啟時為 no-op。"""
        if not self._is_open:
            return
        try:
            self._close()
        finally:
            self._is_open = False
            log.info("[%s] 已關閉", self.source_id)

    def read(self):
        """讀一幀。無新幀或發生錯誤時回 None，不拋例外。"""
        if not self._is_open:
            # **重開一定要走 _reconnect（含退避）。**
            #
            # 先前這裡直接呼叫 open()，失敗就回 None —— 主迴圈立刻再呼叫一次
            # read()，於是變成每幾秒硬敲攝影機一次、**永遠不退避**。
            # 而攝影機釋放 RTSP session 要約 60 秒，等於它的釋放計時器被一直
            # 重設，連線永遠開不回來。實際發生過：兩支攝影機一起鎖死，
            # 最後連攝影機自己的網頁都沒有回應。
            #
            # log 上的特徵是只有一行「第 1 次重連」，之後全是
            # 「RTSP 開啟失敗」以固定間隔重複 —— 那些就是繞過退避的那條路。
            if self._first_attempt:
                # 第一次不必等 —— 服務剛起來時沒有 session 要釋放，
                # 讓它先試一次，失敗才進入退避
                self._first_attempt = False
                try:
                    self.open()
                except Exception as exc:
                    self._note_error(exc)
                    return None
            else:
                self._reconnect()
            if not self._is_open:
                return None

        try:
            raw = self._read_raw()
        except Exception as exc:
            self._note_error(exc)
            self._reconnect()
            return None

        if raw is None:
            # 「不報錯但也不給幀」必須自行重連。RTSP 逾時時 OpenCV 的
            # cap.read() 回傳 False 而不拋例外，走的就是這條路徑 ——
            # 先前這裡直接 return None，於是主迴圈永遠空轉、重連永不觸發，
            # 監看畫面凍結在最後一張而服務看起來還活著。實際發生過。
            self._check_stall()
            return None

        ts = self._clock.next_ms()
        self._last_frame_ms = ts
        frame = Frame(image=raw, timestamp_ms=ts, seq=self._seq,
                      source_id=self.source_id)
        self._seq += 1
        self._stats.frames_read += 1
        self._stats.last_frame_ms = ts
        self._recent.append(ts)
        self._update_fps()
        self._backoff = self._backoff_start     # 成功即重置退避
        return frame

    def _check_stall(self):
        """距離上一幀太久就重連。

        門檻要明顯大於「來源幀率低於輪詢速度」造成的正常空檔，否則會亂重連；
        但要小於人會察覺畫面凍結的時間。
        """
        now_ms = self._clock.peek_ms()
        if self._last_frame_ms is None:
            self._last_frame_ms = now_ms
            return
        idle = now_ms - self._last_frame_ms
        if idle < self._stall_timeout_ms:
            return

        self._stats.stalls += 1
        log.warning("[%s] 已 %.1f 秒沒有新影格（未報錯），重新連線 —— "
                    "串流停滯不會拋例外，只會讓畫面凍結", self.source_id, idle / 1000.0)
        self._last_frame_ms = now_ms      # 先更新，避免重連期間反覆觸發
        self._reconnect()

    def _reconnect(self):
        """關閉後重新開啟，並套用遞增退避。"""
        try:
            self._close()
        except Exception as exc:
            log.debug("[%s] 關閉時發生錯誤（忽略）：%s", self.source_id, exc)
        self._is_open = False
        self._stats.reconnects += 1

        wait = self._backoff
        log.warning("[%s] 第 %d 次重連，等待 %.1f 秒",
                    self.source_id, self._stats.reconnects, wait)
        self._sleep(wait)
        self._backoff = min(self._backoff * 2, self._backoff_max)

        try:
            self._open()
            self._is_open = True
        except Exception as exc:
            self._note_error(exc)

    def _note_error(self, exc):
        """記錄錯誤，供管理端健康頁顯示。"""
        self._stats.read_errors += 1
        self._stats.last_error = f"{type(exc).__name__}: {exc}"
        log.warning("[%s] %s", self.source_id, self._stats.last_error)

    def _update_fps(self):
        """由最近數幀的時戳跨距推算實際幀率。"""
        if len(self._recent) < 2:
            self._stats.fps = 0.0
            return
        span = self._recent[-1] - self._recent[0]
        self._stats.fps = ((len(self._recent) - 1) * 1000.0 / span
                           if span > 0 else 0.0)

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc_info):
        self.close()
        return False

    def __iter__(self):
        return self

    def __next__(self):
        frame = self.read()
        if frame is None:
            raise StopIteration
        return frame
