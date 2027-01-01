"""Frame 時鐘語意的測試。

守的是這次重寫最重要的一條規則：**三個時鐘分開，跨機比較只能用 stream_time_ms。**
舊系統把 `time.time()` 當場景時間，導致各攝影機的串流延遲差完全不可見 ——
這幾條測試就是不讓那件事再發生一次。
"""

from fractions import Fraction

import numpy as np

from capture.frame import Frame, stream_time_ms_of


def _frame(**overrides):
    defaults = dict(
        image=np.zeros((2, 2, 3), dtype=np.uint8),
        pts=0,
        time_base=Fraction(1, 90000),
        stream_time_ms=0,
        received_monotonic_ns=0,
        received_wallclock_ms=0,
    )
    defaults.update(overrides)
    return Frame(**defaults)


def test_pts要按time_base換算不能直接當毫秒():
    """不同來源的 time_base 不同，直接拿 pts 當時間會得到完全錯誤的量值。"""
    # 90kHz 時基下，90000 個刻度 = 1 秒
    assert stream_time_ms_of(90000, Fraction(1, 90000)) == 1000
    # 1kHz 時基下，同樣的刻度數 = 90 秒
    assert stream_time_ms_of(90000, Fraction(1, 1000)) == 90000


def test_沒有pts要回傳None不得用0代替():
    """0 是合法的時間點。用 0 代表「沒有時間」會讓單調性檢查誤判。"""
    assert stream_time_ms_of(None, Fraction(1, 90000)) is None
    assert stream_time_ms_of(0, None) is None
    # 真正的 0 刻度仍然要算出 0
    assert stream_time_ms_of(0, Fraction(1, 90000)) == 0


def test_age用單調時鐘計算():
    frame = _frame(received_monotonic_ns=1_000_000_000)
    # 收到後又過了 250 ms
    assert frame.age_ms(1_250_000_000) == 250.0


def test_age與牆鐘無關():
    """牆鐘會因 NTP 校時而跳；age 只能來自單調時鐘，不得受它影響。"""
    a = _frame(received_monotonic_ns=5_000_000_000, received_wallclock_ms=0)
    b = _frame(received_monotonic_ns=5_000_000_000,
               received_wallclock_ms=999_999_999)
    now = 5_100_000_000
    assert a.age_ms(now) == b.age_ms(now) == 100.0


def test_frame是不可變的():
    """Frame 會跨執行緒傳遞，不可變才不需要為欄位加鎖。"""
    frame = _frame()
    try:
        frame.stream_time_ms = 123
    except Exception:
        return
    raise AssertionError("Frame 應該是 frozen")
