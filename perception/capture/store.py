"""LatestFrameStore —— 容量固定為 1 的「只留最新」交接點。

## 為什麼不是 Queue

舊系統用佇列＋補償式 drain：積壓時一次多抓幾幀補回來。那在穩態下是對的
（實測丟棄數≈進出幀率差額），但它的語意是「盡量把每一幀都處理到」，
而這是一個**即時系統**：

    Frame 100  101  102  103  104      ← Consumer 還在處理 100
                                 ↑
                        Consumer 空出來時應該處理 104，不是 101

處理 101 沒有任何價值 —— 那個瞬間已經過去了，車已經開走了。佇列會讓 Consumer
永遠落後且**落後幅度不受控**（佇列有多長就落後多久）。

容量 1 的 store 把落後幅度上限釘死在「一幀」。代價是丟掉中間的畫面，
而那正是我們要的。

    禁止：Queue(maxsize=10) / Queue(maxsize=100) / deque(maxlen=100)

## 為什麼 replace() 永不阻塞

這是 Phase 1 要驗的 Q2。Capture Worker 必須能持續讀取，**即使 Consumer 完全停止**。
只要 replace() 有任何一條路徑會等 Consumer，Consumer 卡住就會反壓到 Capture，
於是 socket 沒人排空 —— 那正是舊系統凍結的嫌疑機制之一。

所以 replace() 只做「覆蓋 + 通知」，不等任何人。
"""

import threading


class LatestFrameStore:
    """單槽畫面交接點。Capture 寫，Consumer 讀，兩邊都不會被對方拖住。

    計數器的用途（對應 metrics schema）：

        published_count   Capture 總共放進來幾幀
        taken_count       Consumer 總共取走幾幀
        replaced_count    **沒被取走就被覆蓋的幀數＝Consumer 落後的幅度**

    `replaced_count` 是這裡最重要的數字。它不是「錯誤」—— 在 30 fps 進、15 fps
    處理的設計下，它本來就該約等於差額。它變成問題是在**它趨近於 0 而 Capture
    幀率同時下降**的時候，那代表 Capture 被 Consumer 拖住了。
    """

    def __init__(self):
        self._condition = threading.Condition()
        self._frame = None
        self._closed = False
        self.published_count = 0
        self.taken_count = 0
        self.replaced_count = 0

    def replace(self, frame):
        """放入最新的一幀。**永不阻塞。**

        若上一幀還沒被取走就被覆蓋，計入 `replaced_count`。
        """
        with self._condition:
            if self._frame is not None:
                self.replaced_count += 1
            self._frame = frame
            self.published_count += 1
            self._condition.notify()

    def take(self, timeout=None):
        """取走目前最新的一幀；沒有就等到有（或逾時）。

        取走之後槽會清空 —— 同一幀不會被取兩次。Consumer 連續呼叫時會等新的一幀，
        而不是拿到剛才那張重複處理。

        回傳 None 代表逾時或已關閉。
        """
        with self._condition:
            if self._frame is None and not self._closed:
                self._condition.wait(timeout)
            frame = self._frame
            self._frame = None
            if frame is not None:
                self.taken_count += 1
            return frame

    def close(self):
        """關閉並喚醒所有等待者，讓 Consumer 執行緒能收工。"""
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def snapshot_counters(self):
        """取出計數器快照。給 metrics 用，避免呼叫端各自加鎖。"""
        with self._condition:
            return {
                "published_count": self.published_count,
                "taken_count": self.taken_count,
                "replaced_count": self.replaced_count,
            }
