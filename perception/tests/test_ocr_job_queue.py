"""讀牌佇列的三道約束測試：上限、去重、過期。

這三道缺任何一道，症狀都是「某些車讀不到牌」—— 而那與「OCR 辨識失敗」
在結果上完全一樣，只有計數器分得出來。所以計數器也一起守。
"""

import numpy as np

from plates.job import JobQueue, OcrJob


class _Clock:
    """可控時鐘。過期行為用真實時鐘只能靠 sleep 碰運氣，測不準也測得慢。"""

    def __init__(self, now_ms=0.0):
        self.now_ms = now_ms

    def __call__(self):
        return self.now_ms


def _queue(**kwargs):
    """預設給一個停在 0 的時鐘，讓 created_ms=0 的 job 不會被判過期。"""
    kwargs.setdefault("now_ms", _Clock(0.0))
    return JobQueue(**kwargs)


def _job(track_id, created_ms=0.0, camera="A1"):
    return OcrJob(
        camera_id=camera,
        local_track_id=track_id,
        image=np.zeros((4, 4, 3), dtype=np.uint8),
        vehicle_box=(0, 0, 4, 4),
        frame_height=1080,
        scene_time_ms=1000,
        created_monotonic_ms=created_ms,
    )


def test_同一條軌跡只留一個pending新的覆蓋舊的():
    """沒有這一道，一台停等的車每幀投遞就能塞滿佇列，其他車完全沒機會。"""
    queue = _queue(max_size=8)
    assert queue.submit(_job(1, created_ms=0.0)) == "accepted"
    assert queue.submit(_job(1, created_ms=100.0)) == "replaced"

    assert queue.depth == 1
    assert queue.replaced == 1
    # 留下來的是新的那個
    assert queue.take(timeout=0.1).created_monotonic_ms == 100.0


def test_不同攝影機的同號軌跡不互相覆蓋():
    """local_track_id 只在單支攝影機內唯一，跨機同號是不同車。"""
    queue = _queue()
    queue.submit(_job(1, camera="A1"))
    queue.submit(_job(1, camera="C5"))
    assert queue.depth == 2


def test_佇列滿了丟最舊的():
    """舊裁切對應的位置車已經開走，新的比較有用。"""
    queue = _queue(max_size=3)
    for i in range(5):
        queue.submit(_job(i, created_ms=float(i)))

    assert queue.depth == 3
    assert queue.dropped_full == 2
    # 剩下的是最後三個
    assert [queue.take(timeout=0.1).local_track_id for _ in range(3)] == [2, 3, 4]


def test_過期的job在取出時被丟掉():
    """處理 2 秒前的裁切純粹浪費算力，而算力正是這一層要省的。"""
    clock = _Clock(0.0)
    queue = JobQueue(expiry_ms=500, now_ms=clock)
    queue.submit(_job(1, created_ms=0.0))

    clock.now_ms = 501.0                      # 剛好越過期限
    assert queue.take(timeout=0.1) is None
    assert queue.expired == 1


def test_剛好在期限內的job取得出來():
    """邊界要對：過期判斷用嚴格大於，等於期限仍算有效。"""
    clock = _Clock(0.0)
    queue = JobQueue(expiry_ms=500, now_ms=clock)
    queue.submit(_job(1, created_ms=0.0))

    clock.now_ms = 500.0
    job = queue.take(timeout=0.1)
    assert job is not None and job.local_track_id == 1
    assert queue.expired == 0


def test_過期的被跳過但新的仍取得出來():
    """過期不能讓整個佇列失效 —— 只丟過期那幾個。"""
    clock = _Clock(0.0)
    queue = JobQueue(expiry_ms=500, now_ms=clock)
    queue.submit(_job(1, created_ms=0.0))
    queue.submit(_job(2, created_ms=800.0))

    clock.now_ms = 900.0
    job = queue.take(timeout=0.1)
    assert job.local_track_id == 2
    assert queue.expired == 1


def test_take在沒有job時會逾時回None():
    queue = _queue()
    assert queue.take(timeout=0.05) is None


def test_submit永不阻塞():
    """佇列滿了也不能等消費端 —— 這裡是在追蹤迴圈裡呼叫的，
    一阻塞就等於 OCR 反過來拖累追蹤，正是這個 Phase 要消除的事。"""
    import time
    queue = _queue(max_size=4)
    started = time.monotonic()
    for i in range(2000):
        queue.submit(_job(i, created_ms=float(i)))
    assert time.monotonic() - started < 1.0


def test_軌跡消失可以清掉待處理的job():
    queue = _queue()
    queue.submit(_job(7))
    queue.drop(("A1", 7))
    assert queue.depth == 0


def test_close會喚醒等待中的消費端():
    import threading
    queue = _queue()
    result = {}

    def consumer():
        result["job"] = queue.take(timeout=5.0)

    thread = threading.Thread(target=consumer)
    thread.start()
    queue.close()
    thread.join(timeout=1.0)
    assert not thread.is_alive(), "close 沒有喚醒消費端"
    assert result["job"] is None


def test_計數器齊全供metrics使用():
    queue = _queue(max_size=2)
    queue.submit(_job(1, created_ms=1.0))
    queue.submit(_job(1, created_ms=2.0))
    queue.submit(_job(2, created_ms=3.0))
    queue.submit(_job(3, created_ms=4.0))

    counters = queue.snapshot_counters()
    assert counters["ocr_job_submitted"] == 4
    assert counters["ocr_job_deduped"] == 1
    assert counters["ocr_job_dropped"] == 1
    assert counters["ocr_queue_depth"] == 2
