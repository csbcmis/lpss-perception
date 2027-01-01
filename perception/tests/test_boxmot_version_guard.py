"""裝錯 boxmot 版本時，錯誤訊息要講得出是版本問題。

**這支是實際踩過才補的（2026-08-18）。** boxmot 22.0.0 的 wheel 裡
`boxmot/__init__.py` 仍寫著 `__version__ = "19.0.0"` —— 上游忘了改。
照著它把 Dockerfile 釘成 `boxmot==19.0.0`，pip 就會裝到一個 **API 完全不同**
的版本，而症狀是：

    ModuleNotFoundError: No module named 'boxmot.trackers.registry'

那句話看不出「你裝錯版本」，我自己就在上面猜了一輪。映像建置本身是成功的，
服務也起得來，只有 `CameraThread.__init__` 第一行會炸 —— 兩支攝影機執行緒
開機即死，而服務看起來還活著。

**這一組不需要裝 boxmot**（另外那支 `test_boxmot_tracker.py` 才需要），
因為要驗的正是「boxmot 不對的時候」發生什麼事。
"""

import sys
from unittest import mock

import pytest

from perceive.boxmot_tracker import _registry


def _without_registry():
    """把 `boxmot.trackers.registry` 換成 None。

    `sys.modules` 裡的 None 會讓 `import` 直接拋 ImportError ——
    這正是裝到 19.0.0 時的行為，不必真的降版去測。
    """
    return mock.patch.dict(sys.modules, {"boxmot.trackers.registry": None})


def test_版本不對時錯誤訊息要指出版本():
    with _without_registry(), pytest.raises(ImportError) as exc:
        _registry()
    message = str(exc.value)
    assert "22.0.0" in message, f"沒講需要哪個版本：{message}"
    assert "__version__" in message, (
        f"沒警告 __version__ 不可信 —— 那正是踩坑的原因：{message}")


def test_原始例外要留著():
    """**`from exc` 不能省。** 少了它就看不到究竟是哪個 import 失敗，
    而「API 對不上」這句話本身不足以定位。"""
    with _without_registry(), pytest.raises(ImportError) as exc:
        _registry()
    assert exc.value.__cause__ is not None
