"""LatestFrameStore 的語意測試。

守的是 Phase 1 的兩條硬規則：**只留最新**，以及 **Consumer 停擺不得阻塞 Capture**。
後者是這次重寫的核心假設 —— 如果 replace() 會等 Consumer，整個解耦就是假的。
"""

import threading
import time

from capture.store import LatestFrameStore


def test_只留最新一幀():
    store = LatestFrameStore()
    store.replace("A")
    store.replace("B")
    store.replace("C")

    assert store.take(timeout=0.1) == "C"
    # 取走後槽是空的 —— 同一幀不會被取兩次
    assert store.take(timeout=0.05) is None


def test_被覆蓋的幀要計數():
    """replaced_count＝Consumer 落後的幅度，是判讀即時性的關鍵計數器。"""
    store = LatestFrameStore()
    store.replace("A")
    store.replace("B")     # A 沒被取走就被蓋掉
    store.replace("C")     # B 沒被取走就被蓋掉

    assert store.replaced_count == 2
    assert store.published_count == 3

    store.take(timeout=0.1)
    assert store.taken_count == 1


def test_consumer完全停止時replace不得阻塞():
    """**這是 Phase 1 最重要的一條測試。**

    只要 replace() 有任何一條路徑會等 Consumer，Consumer 卡住就會反壓到 Capture，
    socket 沒人排空 —— 那正是舊系統凍結的嫌疑機制之一。
    """
    store = LatestFrameStore()

    started = time.monotonic()
    for i in range(10000):
        store.replace(i)          # 從頭到尾沒有任何 Consumer
    elapsed = time.monotonic() - started

    # 一萬次覆蓋應該是毫秒等級；只要有任何等待行為就會爆掉
    assert elapsed < 1.0, f"replace 被阻塞了：{elapsed:.3f}s"
    assert store.replaced_count == 9999
    assert store.take(timeout=0.1) == 9999


def test_take會等到有新幀():
    store = LatestFrameStore()
    result = {}

    def consumer():
        result["frame"] = store.take(timeout=2.0)

    thread = threading.Thread(target=consumer)
    thread.start()
    time.sleep(0.05)              # 確保 consumer 已經在等
    store.replace("late")
    thread.join(timeout=2.0)

    assert result["frame"] == "late"


def test_close要喚醒等待中的consumer():
    """不喚醒的話 Consumer 執行緒會卡在 wait 上，程式收不了工。"""
    store = LatestFrameStore()
    result = {}

    def consumer():
        result["frame"] = store.take(timeout=5.0)

    thread = threading.Thread(target=consumer)
    thread.start()
    time.sleep(0.05)
    store.close()
    thread.join(timeout=1.0)

    assert not thread.is_alive(), "close 沒有喚醒等待中的 consumer"
    assert result["frame"] is None
