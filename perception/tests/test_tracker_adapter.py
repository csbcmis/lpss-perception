"""LocalTrackAdapter 的測試 —— 這是換掉追蹤器時唯一要動的接縫。

刻意用純資料測（不載入 ultralytics），所以這些行為在沒有 GPU、沒有模型的
環境下也守得住。
"""

from perceive.detector import Detection
from perceive.local_track import BBox, TrackState
from perceive.tracker_adapter import LocalTrackAdapter


def _det(track_id, x=100.0):
    return Detection(track_id=track_id,
                     bbox=BBox(x, 200.0, x + 40.0, 260.0),
                     confidence=0.9, class_id=3)


def test_第一次出現是new第二次是tracked():
    adapter = LocalTrackAdapter("A1")

    tracks = adapter.update([_det(1)], scene_time_ms=1000, monotonic_ms=0.0)
    assert [t.state for t in tracks] == [TrackState.NEW]

    tracks = adapter.update([_det(1)], scene_time_ms=1033, monotonic_ms=33.0)
    assert [t.state for t in tracks] == [TrackState.TRACKED]
    assert tracks[0].first_scene_time_ms == 1000
    assert tracks[0].last_scene_time_ms == 1033
    assert tracks[0].age_ms() == 33


def test_沒有track_id的偵測不建立軌跡():
    """把未確認的觀測當軌跡，就是舊系統「一天用掉一萬個 ID」的來源。"""
    adapter = LocalTrackAdapter("A1")
    tracks = adapter.update([_det(None), _det(5)],
                            scene_time_ms=1000, monotonic_ms=0.0)
    assert [t.local_track_id for t in tracks] == [5]
    assert adapter.created_count == 1


def test_消失後要發一筆lost並回收():
    adapter = LocalTrackAdapter("A1", lost_after_ms=1000)
    adapter.update([_det(1)], scene_time_ms=1000, monotonic_ms=0.0)

    # 還在寬限期內：不算消失（可能只是漏偵測一兩幀）
    tracks = adapter.update([], scene_time_ms=1500, monotonic_ms=500.0)
    assert tracks == []
    assert adapter.active_count == 1

    # 超過寬限期：發一筆 LOST 並回收
    tracks = adapter.update([], scene_time_ms=2100, monotonic_ms=1100.0)
    assert [t.state for t in tracks] == [TrackState.LOST]
    assert tracks[0].local_track_id == 1
    assert adapter.active_count == 0
    assert adapter.lost_count == 1

    # LOST 只發一次
    assert adapter.update([], scene_time_ms=3000, monotonic_ms=2000.0) == []


def test_lost不編造位置():
    """沒有新的 bbox 就不要生一個 —— 假位置會被下游當成真的觀測。"""
    adapter = LocalTrackAdapter("A1", lost_after_ms=100)
    adapter.update([_det(1)], scene_time_ms=1000, monotonic_ms=0.0)
    lost = adapter.update([], scene_time_ms=1200, monotonic_ms=200.0)
    assert lost[0].bbox is None
    assert lost[0].foot_point is None


def test_過期回收讓狀態不會無限成長():
    """實測本機 id 持續遞增（38 分鐘 9492 個），不回收就是慢性記憶體洩漏。"""
    adapter = LocalTrackAdapter("A1", lost_after_ms=100)
    for i in range(500):
        adapter.update([_det(i)], scene_time_ms=1000 + i,
                       monotonic_ms=float(i) * 10.0)
    # 最後一輪把所有舊的都清掉
    adapter.update([], scene_time_ms=99999, monotonic_ms=999999.0)
    assert adapter.active_count == 0
    assert adapter.lost_count == 500


def test_pts缺漏不影響生命週期():
    """**這是刻意分兩個時鐘的理由。**

    用場景時間做過期判斷會在 PTS 缺漏時整套失效（None 沒辦法相減），
    而串流不穩時 PTS 恰恰最容易缺 —— 那正是最需要它正常運作的時候。
    """
    adapter = LocalTrackAdapter("A1", lost_after_ms=1000)
    # 全程沒有 PTS
    adapter.update([_det(1)], scene_time_ms=None, monotonic_ms=0.0)
    tracks = adapter.update([], scene_time_ms=None, monotonic_ms=1100.0)
    assert [t.state for t in tracks] == [TrackState.LOST]
    assert tracks[0].age_ms() is None      # 時間不知道，但生命週期照常運作


def test_遲來的pts會補上起點():
    """開頭幾幀沒有 PTS 時，不可以用第一個拿到的值當起點謊報成剛出現。"""
    adapter = LocalTrackAdapter("A1")
    adapter.update([_det(1)], scene_time_ms=None, monotonic_ms=0.0)
    tracks = adapter.update([_det(1)], scene_time_ms=5000, monotonic_ms=33.0)
    assert tracks[0].first_scene_time_ms == 5000
    assert tracks[0].age_ms() == 0
