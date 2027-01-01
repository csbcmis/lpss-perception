"""真的跑一圈擷取迴圈。

**這支測試是實際把兩支攝影機的執行緒弄死之後補的。** 當時的錯誤是
`NameError: name 'MIN_LOOP_PERIOD_S' is not defined` —— 一個常數沒被寫進檔案，
而迴圈裡引用了它。測試全部通過、映像部署上線，
然後兩個 camera thread 開機就死，log 只剩 gRPC 那條執行緒在回話。

原因是**沒有任何測試會執行 `CameraThread.run()`**。那是整個服務最重要的迴圈，
卻是唯一沒被測到的地方：語法檢查過得了、import 過得了，只有真的跑進去才會炸。

所以這裡用假的來源與假的模型跑真正的 `run()` 一圈。不驗證畫面內容，
只驗證**跑得完而且不拋例外** —— 那正是先前漏掉的那一格。
"""

import logging
import threading
import time

import numpy as np
import pytest

import main
from edge.source import Frame


class _FakeSource:
    """給固定張數的畫面，給完就讓迴圈停下來。

    **用 callback 停止而不是另開一條執行緒去 busy-wait** —— 那樣會搶 GIL
    讓迴圈跑不動，測試就變成掛住而不是失敗。
    """

    def __init__(self, frames=2, on_exhausted=None):
        self._left = frames
        self._on_exhausted = on_exhausted
        self.dropped_frames = 0
        self.is_open = True
        self.stats = type("S", (), {"reconnects": 0, "stalls": 0,
                                    "last_error": ""})()
        self.closed = False

    def read(self):
        if self._left <= 0:
            if self._on_exhausted is not None:
                self._on_exhausted()
            return None
        self._left -= 1
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return Frame(image=image, timestamp_ms=1000 + self._left,
                          seq=self._left, source_id="A1")

    def close(self):
        self.closed = True


class _FakeWorker:
    region = None
    stats = {}
    _ocr = None

    def process(self, image, timestamp_ms):
        return []

    def apply_settings(self, **kwargs):
        pass


class _FakeService:
    def __init__(self):
        self.health_calls = 0
        self.traffic = []

    def update_health(self, *args, **kwargs):
        self.health_calls += 1

    def publish_plate(self, *args, **kwargs):
        pass

    def publish_traffic(self, camera_id, **kwargs):
        self.traffic.append((camera_id, kwargs))


@pytest.fixture
def thread(monkeypatch):
    """把 CameraThread 組起來，但不連任何真東西。"""
    source = _FakeSource()
    monkeypatch.setattr(main, "open_source", lambda cam, url: source)
    service = _FakeService()
    cam = main.CameraThread("A1", "rtsp://x", worker_factory=lambda fn: _FakeWorker(),
                            service=service, vehicle_model=None)
    cam._source = source
    cam._worker = _FakeWorker()
    return cam, source, service


def test_迴圈跑得完一圈不拋例外(thread):
    """**這一條就是當初漏掉的那一格。**

    常數沒寫進檔案、迴圈引用了不存在的名字 —— 語法檢查與 import 都過得了，
    只有真的跑進迴圈才會炸成 NameError，而執行緒死掉時服務看起來還活著。
    """
    cam, source, service = thread
    cam._running = threading.Event()
    cam._running.set()
    source._on_exhausted = cam._running.clear

    cam.run()               # 拋任何例外就是測試失敗

    assert service.health_calls > 0, "一圈都沒跑完"
    assert source.closed, "離開迴圈要關掉來源"


def _run_after_census_due(cam, source):
    """把普查計時調到「已滿 60 秒」再跑，讓迴圈進到 60 秒分支。

    先前這支測試只跑一圈、計時未到，60 秒分支（普查、管線指標）從沒被執行過
    （外部審查 2026-10-15 指出）。
    """
    cam._census_at = time.time() - 61.0
    cam._running = threading.Event()
    cam._running.set()
    source._on_exhausted = cam._running.clear
    cam.run()


def test_沒有讀到幀就不送普查(thread):
    """**普查兼業務層的每支攝影機心跳**：串流斷線、一張都讀不到時不可以送，
    否則斷線看起來就像沒車，業務層的停擺告警永遠不會響。"""
    cam, source, service = thread
    source._left = 0
    _run_after_census_due(cam, source)
    assert service.traffic == []


def test_讀到幀但沒車也要送零普查(thread):
    """白天也常連續 5 分鐘以上沒車。沒車不送的話，業務層會天天誤判停擺。"""
    cam, source, service = thread
    source._left = 1
    _run_after_census_due(cam, source)
    assert len(service.traffic) == 1
    camera_id, kwargs = service.traffic[0]
    assert camera_id == "A1"
    assert kwargs["tally"] == {}


def test_管線指標帶上擷取端欄位(thread, caplog):
    """RTSP 來源有讀取執行緒的統計，60 秒那一行要印出來。"""
    cam, source, service = thread
    source._left = 1
    source.pop_capture_stats = lambda: {
        "frames": 1800, "read_ms": [33.0, 34.0, 30.0], "handoff_age_ms": [5.0]}
    with caplog.at_level(logging.INFO, logger="perception"):
        _run_after_census_due(cam, source)
    line = next(r.getMessage() for r in caplog.records
                if "60 秒管線" in r.getMessage())
    assert "收到" in line and "擷取讀取" in line and "交接年齡" in line


def test_沒有擷取統計的來源照樣印管線指標(thread, caplog):
    """回放用的 FileSource 沒有讀取執行緒，那一行不能因此拋例外。"""
    cam, source, service = thread
    source._left = 1
    with caplog.at_level(logging.INFO, logger="perception"):
        _run_after_census_due(cam, source)
    line = next(r.getMessage() for r in caplog.records
                if "60 秒管線" in r.getMessage())
    assert "收到" not in line


def test_幀率上限的常數存在且合理():
    """引用得到、而且值不能荒謬 —— 0 或負數會讓 sleep 算出負值而失去保護。"""
    assert main.MAX_LOOP_FPS > 0
    # 上限太高就等於沒有上限（來源是 30 fps）
    assert main.MAX_LOOP_FPS <= 25.0


def test_grpc_server_容許業務層的_keepalive_ping():
    """業務層每 20 秒送一個 keepalive ping；server 預設要求「無資料時
    ping 間隔 >= 5 分鐘」，違規 2 次就 GOAWAY too_many_pings 砍連線 ——
    串流沒車時每 5~10 分鐘必斷，斷線窗口發布的讀牌沒有訂閱者直接丟掉。
    options 被拿掉的症狀就是回到那個狀態，log 才看得到、車已經漏了。
    """
    opts = dict(main.GRPC_SERVER_OPTIONS)
    assert opts.get("grpc.keepalive_permit_without_calls") == 1
    interval = opts.get("grpc.http2.min_ping_interval_without_data_ms")
    # 必須小於 client 的 20 秒，否則等於沒設
    assert interval is not None and 0 < interval < 20_000
