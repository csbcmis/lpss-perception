"""Frame 的資料結構 —— 重點在**時鐘語意**，不在容器本身。

## 為什麼要有這個檔案

舊系統的根本缺陷是這一行：

    Frame.timestamp_ms = int(time.time() * 1000)   # 讀取當下的系統時間

那不是場景時間，是「我們收到它的時間」。兩者在單機看起來一樣，在跨攝影機時
完全不同 —— 各支攝影機的串流延遲差被這一行抹平，於是延遲差在資料裡**永遠看不見**，
任何基於時間的跨機閘門都無法真正生效。實測跨機時間偏移分佈是平的（0～3 秒無峰值），
就是這個缺陷的直接後果：量到的「偏移」混雜了真實通行時間與不可見的串流延遲差。

所以這裡把三個時鐘**分開存、分開命名、分開規定用途**，而不是留一個 `timestamp` 讓人猜。

## 三個時鐘

    stream_time_ms          串流 timeline（PTS × time_base）
                            → 跨機時間分析、軌跡壽命、transit time、實際場景時序

    received_monotonic_ns   本機單調時鐘
                            → frame age、latency、capture health、效能指標
                            → **禁止**用於跨攝影機關聯

    received_wallclock_ms   系統牆鐘
                            → **只允許 debug 顯示**，不得參與任何計算

單調時鐘不受 NTP 校時影響，所以量「經過多久」只能用它；牆鐘會跳，拿來算差值會
在校時的瞬間得到負數或暴增。而跨機比較只能用 stream_time_ms —— 那是唯一與
「這個畫面實際發生的時刻」對應的量。
"""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np


@dataclass(frozen=True)
class Frame:
    """一張畫面，以及它的三個時間座標。

    `frozen=True` 是刻意的：Frame 會在 Capture 與 Consumer 兩個執行緒之間傳遞，
    不可變才不需要為了保護欄位再加鎖。`image` 本身是 ndarray（技術上仍可就地改），
    **約定上視為唯讀** —— Consumer 要改就自己 copy。
    """

    image: np.ndarray

    # ── 串流 timeline ────────────────────────────────────────────────
    pts: int
    time_base: Fraction
    stream_time_ms: int

    # ── 本機觀測時間 ─────────────────────────────────────────────────
    received_monotonic_ns: int

    # ── 只給人看 ─────────────────────────────────────────────────────
    received_wallclock_ms: int

    def age_ms(self, now_ns):
        """這張畫面從被收到到現在經過多久（毫秒）。

        **一定要用單調時鐘。** 這個值是判斷「處理的是不是即時畫面」的依據 ——
        推論幀率高不代表畫面新，一個落後 3 秒的管線也可以跑得很順。
        """
        return (now_ns - self.received_monotonic_ns) / 1_000_000.0


def stream_time_ms_of(pts, time_base):
    """把 PTS 換算成毫秒。

    PTS 是以 time_base 為單位的整數刻度，不是毫秒 —— 直接拿 pts 當時間用會
    因為不同來源的 time_base 不同而得到完全錯誤的量值。

    回傳 None 表示這一幀沒有 PTS（B-frame 重排、部分容器的第一幀會這樣）。
    **呼叫端必須處理 None，不要用 0 代替** —— 0 是一個合法的時間點，
    用它代表「沒有時間」會讓單調性檢查誤判。
    """
    if pts is None or time_base is None:
        return None
    return int(pts * time_base * 1000)
