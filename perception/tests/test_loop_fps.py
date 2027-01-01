"""每支攝影機各自的迴圈幀率上限（環境變數 LOOP_FPS）。

幀率直接決定讀牌的投票樣本數（`aggregate.MAX_SAMPLES` 是 8，一台車經過的
時間固定，幀率掉一半就少一半投票機會），所以**一個打錯的設定值不可以
悄悄改變幀率** —— 那種錯在畫面上看不出來，只會表現為「讀牌變不準」。

守的是：解析得動的照用、解析不動的沿用預設並留下 WARNING、
範圍外的值一律拒絕。
"""

import logging

import pytest

from main import MAX_LOOP_FPS, _loop_fps_overrides


def test_空值與_None_都回空(caplog):
    assert _loop_fps_overrides(None) == {}
    assert _loop_fps_overrides("") == {}
    assert _loop_fps_overrides("   ") == {}


def test_解析多支():
    assert _loop_fps_overrides("A1:15,C5:8") == {"A1": 15.0, "C5": 8.0}


def test_容忍空白與尾逗號():
    assert _loop_fps_overrides(" A1 : 15 , C5:8 , ") == {"A1": 15.0, "C5": 8.0}


def test_小數可用():
    assert _loop_fps_overrides("C5:7.5") == {"C5": 7.5}


@pytest.mark.parametrize("raw", ["C5:abc", "C5:", "C5:0", "C5:-3", "C5:120"])
def test_不合法的值要拒絕並留下警告(raw, caplog):
    """**不可以靜默沿用預設。** 打錯的設定與沒設定在行為上相同，
    只有 log 分得出來。"""
    with caplog.at_level(logging.WARNING, logger="perception"):
        assert _loop_fps_overrides(raw) == {}
    assert any("LOOP_FPS" in r.message for r in caplog.records), \
        f"{raw!r} 被忽略但沒有留下 WARNING"


def test_壞的那一項不影響好的那一項(caplog):
    with caplog.at_level(logging.WARNING, logger="perception"):
        assert _loop_fps_overrides("A1:12,C5:oops") == {"A1": 12.0}


def test_沒有覆寫時用預設值():
    """呼叫端用 `.get(camera_id, MAX_LOOP_FPS)`，這裡確認預設仍是 15。"""
    over = _loop_fps_overrides("C5:8")
    assert over.get("C5") == 8.0
    assert over.get("A1", MAX_LOOP_FPS) == 15.0
