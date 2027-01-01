"""boxmot 追蹤器的包裝層。

**這一組驗的是「接得起來」而不是「追得準」。** 追得準不準要在真實畫面上比
數字，不是單元測試能回答的 —— 而接不起來的症狀（回傳格式不對、id 欄位取錯）
會安靜地讓所有軌跡變成新的，看起來就像「追蹤器很爛」。
"""

import numpy as np
import pytest

from perceive.boxmot_tracker import NO_REID, BoxmotTracker

boxmot = pytest.importorskip("boxmot", reason="boxmot 未安裝")


@pytest.fixture
def frame():
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


def test_同一台車跨幀維持同一個_id(frame):
    tracker = BoxmotTracker("bytetrack")
    ids = []
    for step in range(6):
        x = 100.0 + step * 15
        got = tracker.update([[x, 500.0, x + 100, 580.0]], [0.9], [2], frame)
        ids.extend(t[3] for t in got)
    assert ids, "一個 id 都沒給 —— 接線壞了"
    assert len(set(ids)) == 1, f"同一台車被切成多個 id：{ids}"


def test_兩台車拿到不同的_id(frame):
    tracker = BoxmotTracker("bytetrack")
    seen = set()
    for step in range(6):
        x = 100.0 + step * 15
        got = tracker.update(
            [[x, 500.0, x + 90, 580.0], [x + 600, 500.0, x + 690, 580.0]],
            [0.9, 0.9], [2, 2], frame)
        seen.update(t[3] for t in got)
    assert len(seen) == 2, f"兩台車的 id：{seen}"


def test_空的一幀不會爆而且照樣推進(frame):
    """**空幀也要餵進去**，追蹤器才會推進年齡與預測；
    跳過的話車一被遮住就再也接不回來。"""
    tracker = BoxmotTracker("bytetrack")
    assert tracker.update([], [], [], frame) == []
    got = tracker.update([[100.0, 500.0, 200.0, 580.0]], [0.9], [2], frame)
    assert isinstance(got, list)


def test_回傳的框與車種對得上(frame):
    tracker = BoxmotTracker("bytetrack")
    for _ in range(5):
        got = tracker.update([[100.0, 500.0, 200.0, 580.0]], [0.9], [7], frame)
    assert got, "沒有回傳"
    box, score, class_id, track_id = got[0]
    assert len(box) == 4
    assert class_id == 7, "車種欄位取錯了"
    assert 0.0 <= score <= 1.0
    assert isinstance(track_id, int)


def test_結束的軌跡不會在_removed_stracks_無限累積(frame):
    """bytetrack 的 removed_stracks 是永不清空的 list（boxmot 22.0.0），
    長時間執行就是一條每小時多幾百筆的洩漏；包裝層每幀截到最近 100 條。"""
    from perceive.boxmot_tracker import REMOVED_TRACKS_KEEP
    t = BoxmotTracker("bytetrack", device="cpu")
    max_age = int(getattr(t._tracker, "max_time_lost", 30))
    for cycle in range(150):
        # 一台車出現幾幀、確認成軌跡，然後消失到超過 max_age 而被移除
        x = 100 + (cycle % 10) * 150
        for _ in range(4):
            t.update([(x, 200, x + 80, 260)], [0.9], [2], frame)
        for _ in range(max_age + 2):
            t.update([], [], [], frame)
    assert len(t._tracker.removed_stracks) <= REMOVED_TRACKS_KEEP


def test_需要_reid_的追蹤器沒給權重就要明講():
    """執行環境不一定連得到 GitHub releases，權重必須先準備好 ——
    這個錯要在建構時就講清楚，不要等到執行期才神秘地失敗。"""
    with pytest.raises(ValueError, match="ReID"):
        BoxmotTracker("botsort")


def test_不需要權重的清單裡沒有需要權重的():
    from boxmot.trackers.registry import REID_TRACKERS
    assert not (set(NO_REID) & set(REID_TRACKERS))


def test_不要把_frame_rate_參數加回來():
    """**收一個不會生效的參數比不收更糟。**

    `create_tracker()` 沒有 `frame_rate`，傳了會被安靜吃掉。原本這裡收了
    `frame_rate=15` 並印進 log，而 boxmot 自己印的是 30 —— 兩行擺在一起
    才看得出我印的是假的，而 `max_age` 正是從它算的（差一倍）。
    要真的改得走 `evolve_param_dict`。
    """
    import inspect

    params = inspect.signature(BoxmotTracker.__init__).parameters
    assert "frame_rate" not in params, (
        "frame_rate 被加回來了 —— 確認它真的有生效（去看 create_tracker 的簽名），"
        "沒有的話不要收")
