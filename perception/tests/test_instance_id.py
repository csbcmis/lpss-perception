"""`instance_id` 的測試 —— 追蹤器的 id 會被重複使用。

**這是實際踩到才寫的。** 人工標註的資料裡出現同一個 `local_track_id`
對應到兩個不同的候選：

    A1#7  出現在 4.1~15.1 秒   （一台車）
    A1#7  又出現在 16.2~58.2 秒（另一台車）

任何用 `(攝影機, local_track_id)` 當 join 鍵的分析都會把它們混成一台，
而混起來之後**看不出來** —— 數字仍然「合理」，只是錯的。
"""

from perceive.detector import Detection
from perceive.local_track import BBox, TrackState
from perceive.tracker_adapter import LocalTrackAdapter


def _det(track_id, x=100.0):
    return Detection(track_id=track_id,
                     bbox=BBox(x, 200.0, x + 40.0, 260.0),
                     confidence=0.9, class_id=3)


def test_重複使用的track_id會拿到不同的instance_id():
    """同一個 local_track_id 消失後再出現，是兩台不同的車。"""
    adapter = LocalTrackAdapter("A1", lost_after_ms=1000)

    first = adapter.update([_det(7)], scene_time_ms=1000, monotonic_ms=0.0)
    first_instance = first[0].instance_id

    # 消失
    adapter.update([], scene_time_ms=2500, monotonic_ms=1500.0)
    # 同一個 id 再出現
    second = adapter.update([_det(7)], scene_time_ms=9000, monotonic_ms=8000.0)

    assert second[0].local_track_id == 7          # 追蹤器的說法沒變
    assert second[0].instance_id != first_instance
    assert second[0].state is TrackState.NEW


def test_instance_id在同一支攝影機內單調遞增():
    adapter = LocalTrackAdapter("A1")
    seen = []
    for track_id in (1, 2, 3):
        tracks = adapter.update([_det(track_id)], scene_time_ms=1000,
                                monotonic_ms=0.0)
        seen.extend(t.instance_id for t in tracks if t.local_track_id == track_id)
    assert seen == sorted(seen)
    assert len(set(seen)) == 3


def test_同一條軌跡的instance_id不會變():
    """整條生命週期用同一個編號，否則沒辦法當 join 鍵。"""
    adapter = LocalTrackAdapter("A1", lost_after_ms=1000)
    new = adapter.update([_det(5)], scene_time_ms=1000, monotonic_ms=0.0)
    tracked = adapter.update([_det(5)], scene_time_ms=1033, monotonic_ms=33.0)
    lost = adapter.update([], scene_time_ms=3000, monotonic_ms=2000.0)

    assert new[0].instance_id == tracked[0].instance_id == lost[0].instance_id


def test_lost事件也帶得出instance_id():
    """LOST 沒有 bbox 也沒有車種，但**必須**帶得出身分，
    否則下游收到一筆「有東西消失了但不知道是誰」。"""
    adapter = LocalTrackAdapter("A1", lost_after_ms=100)
    adapter.update([_det(9)], scene_time_ms=1000, monotonic_ms=0.0)
    lost = adapter.update([], scene_time_ms=1200, monotonic_ms=200.0)

    assert lost[0].state is TrackState.LOST
    assert lost[0].instance_id > 0
