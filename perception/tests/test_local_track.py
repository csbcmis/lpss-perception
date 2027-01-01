"""LocalTrack 的結構測試。

守兩件事：**錨點是底邊中點**，以及**時間缺漏時不得偽造成 0**。
"""

from perceive.local_track import BBox, LocalTrack, TrackState


def _track(**overrides):
    box = BBox(100.0, 200.0, 140.0, 260.0)
    defaults = dict(
        camera_id="A1", local_track_id=7, scene_time_ms=1000,
        bbox=box, foot_point=box.foot_point(), confidence=0.9, class_id=3,
        state=TrackState.TRACKED,
        first_scene_time_ms=1000, last_scene_time_ms=1000,
    )
    defaults.update(overrides)
    return LocalTrack(**defaults)


def test_錨點是底邊中點():
    """全系統唯一的錨點。用中心點會讓同一台車在不同尺度對應到不同地面位置。"""
    box = BBox(100.0, 200.0, 140.0, 260.0)
    foot = box.foot_point()
    assert foot.x == 120.0      # (100+140)/2
    assert foot.y == 260.0      # 底邊，不是中心


def test_bbox尺寸():
    box = BBox(100.0, 200.0, 140.0, 260.0)
    assert box.width == 40.0
    assert box.height == 60.0


def test_存活時間用場景時間相減():
    track = _track(first_scene_time_ms=1000, last_scene_time_ms=4500)
    assert track.age_ms() == 3500


def test_時間缺漏時存活時間是None不是0():
    """「不知道活多久」與「剛出現」是兩件事，混在一起會讓斷軌統計失真。"""
    assert _track(first_scene_time_ms=None).age_ms() is None
    assert _track(last_scene_time_ms=None).age_ms() is None


def test_localtrack是不可變的():
    track = _track()
    try:
        track.local_track_id = 99
    except Exception:
        return
    raise AssertionError("LocalTrack 應該是 frozen")


def test_狀態只有三種():
    """混在一起會讓「新車」與「斷軌重建」在 log 裡看起來一樣。"""
    assert {s.value for s in TrackState} == {"new", "tracked", "lost"}
