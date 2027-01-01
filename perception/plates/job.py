"""讀牌工作項與它的佇列。

## 三道約束，缺一個就會出事

**上限**：滿了丟**最舊的**。舊裁切對應的是幾百毫秒前的位置，車已經開走了；
新的比較有用。拒絕最新的會讓佇列裡永遠是過時的東西。

**去重**：同一條軌跡最多一個 pending，新的覆蓋舊的。沒有這一道，一台停在
鏡頭前的車每幀都投遞，一條軌跡就能塞滿整個佇列，
其他車完全沒機會被讀到 —— 而症狀是「某些車讀不到牌」，看不出是佇列被佔滿。

**過期**：太舊的直接丟掉不處理。處理一個 2 秒前的裁切純粹是浪費算力，
而算力正是這一層要省下來的東西。

## job 帶裁切的副本，不帶整張畫面

帶整張 1080p 的參照會讓排隊中的 job 把畫面釘在記憶體裡 —— 32 個 job
就是 200 MB，而且 GC 看起來完全正常（參照是合法的）。
`edge/worker.py` 早就踩過同一件事，它的註解寫著「存 copy 不存 view」。
"""

import collections
import threading
import time
from dataclasses import dataclass, field

DEFAULT_MAX_SIZE = 32
DEFAULT_EXPIRY_MS = 1500.0


@dataclass(frozen=True)
class OcrJob:
    """一次讀牌請求。

    `image` 必須是**裁切後的副本**（見模組說明）。
    `vehicle_box` 是該裁切在原始畫面中的位置，讓 worker 能把車牌框換算回原圖。
    """

    camera_id: str
    local_track_id: int
    image: object                      # 車輛裁切的 BGR 副本
    vehicle_box: tuple                 # 原圖座標 (x1, y1, x2, y2)
    frame_height: int                  # 原圖高度，供幾何過濾用
    scene_time_ms: int
    created_monotonic_ms: float
    seq: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def key(self):
        return (self.camera_id, self.local_track_id)


class JobQueue:
    """有界、去重、會過期的讀牌佇列。

    計數器全部要記 —— 「讀不到牌」有太多可能原因，沒有這些數字分不出是
    佇列滿了、被覆蓋了、過期了，還是真的辨識失敗。
    """

    def __init__(self, max_size=DEFAULT_MAX_SIZE,
                 expiry_ms=DEFAULT_EXPIRY_MS, now_ms=None):
        self._max_size = max_size
        self._expiry_ms = expiry_ms
        # 時間來源可注入 —— 過期是這個類別最容易寫錯的地方，
        # 而用真實時鐘測它只能靠 sleep 碰運氣，測不準也測得慢。
        self._now_ms = now_ms or (lambda: time.monotonic() * 1000.0)
        self._condition = threading.Condition()
        # OrderedDict 同時給我們 FIFO 與依 key 去重，不必自己維護兩個結構
        self._pending = collections.OrderedDict()
        self._closed = False

        self.submitted = 0
        self.replaced = 0
        self.dropped_full = 0
        self.expired = 0
        self.taken = 0

    def submit(self, job):
        """投遞一個 job。**永不阻塞。**

        回傳 `"accepted"`／`"replaced"`／`"dropped_oldest"`，讓呼叫端能記錄，
        而不是靜默地讓 job 消失。
        """
        with self._condition:
            outcome = "accepted"
            if job.key in self._pending:
                self.replaced += 1
                outcome = "replaced"
            self._pending[job.key] = job
            self._pending.move_to_end(job.key)
            self.submitted += 1

            while len(self._pending) > self._max_size:
                self._pending.popitem(last=False)      # 丟最舊的
                self.dropped_full += 1
                outcome = "dropped_oldest"

            self._condition.notify()
            return outcome

    def take(self, timeout=None):
        """取出最舊的未過期 job；沒有就等（或逾時）。

        過期的在這裡被丟掉並計數 —— 在取出端而不是投遞端判斷，
        因為過期是「等太久沒人處理」，那是消費端的狀態。
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while True:
                now_ms = self._now_ms()
                while self._pending:
                    _, job = self._pending.popitem(last=False)
                    if now_ms - job.created_monotonic_ms > self._expiry_ms:
                        self.expired += 1
                        continue
                    self.taken += 1
                    return job
                if self._closed:
                    return None
                remaining = None
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                self._condition.wait(remaining)

    def drop(self, key):
        """軌跡消失時清掉它待處理的 job —— 車走了就不必再讀。"""
        with self._condition:
            self._pending.pop(key, None)

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    @property
    def depth(self):
        with self._condition:
            return len(self._pending)

    def snapshot_counters(self):
        with self._condition:
            return {
                "ocr_job_submitted": self.submitted,
                "ocr_job_deduped": self.replaced,
                "ocr_job_dropped": self.dropped_full,
                "ocr_job_expired": self.expired,
                "ocr_job_taken": self.taken,
                "ocr_queue_depth": len(self._pending),
            }
