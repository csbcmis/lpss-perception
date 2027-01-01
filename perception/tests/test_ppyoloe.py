"""PP-YOLOE+ 偵測器的封裝（ONNX Runtime）。

用假的 session 驗證前處理與過濾，不載入真的模型 —— 那要 32 MB 權重，
測試不該碰。

守的是五件事，每一件都對應一個踩過或差點踩到的坑：
  * `/255` 有做（漏掉時幾乎什麼都偵測不到，看起來像模型不適用）
  * `imgsz` 給錯值會**拒絕**而不是安靜吃掉
  * scale_factor 的順序是 (y, x)，不是 (x, y)
  * NMS 補的 -1 列與低分、非目標類別都要濾掉
  * 要求 GPU 卻掉回 CPU 時要**大聲**（onnxruntime 預設是靜靜退回）
"""

import logging
import sys
import types

import numpy as np
import pytest


class _FakeSession:
    """記錄餵進來的東西，並吐出預設的偵測結果。"""

    def __init__(self, path, providers=None):
        self.path = path
        self._requested = list(providers or [])
        self.fed = None
        self.rows = np.empty((0, 6), dtype="float32")
        # 由測試指定實際生效的 provider，用來模擬「CUDA 起不來」
        self.active = list(self._requested)

    def get_providers(self):
        return self.active

    def run(self, _outputs, feed):
        self.fed = {k: np.array(v, copy=True) for k, v in feed.items()}
        return [self.rows, np.array([len(self.rows)])]


@pytest.fixture
def fake_ort(monkeypatch):
    """把 onnxruntime 換成假的，回傳一個 dict 供測試取用 session。"""
    holder = {}

    def _session(path, providers=None):
        session = _FakeSession(path, providers)
        session.rows = np.asarray(holder.get("rows", []), dtype="float32")
        if "active" in holder:
            session.active = list(holder["active"])
        holder["session"] = session
        return session

    module = types.ModuleType("onnxruntime")
    module.InferenceSession = _session
    monkeypatch.setitem(sys.modules, "onnxruntime", module)
    return holder


def _build(fake_ort, rows=(), **kwargs):
    from perceive.ppyoloe import PPYoloeDetector

    fake_ort["rows"] = rows
    return PPYoloeDetector("/nowhere/model.onnx", **kwargs)


def test_給錯_imgsz_要拒絕而不是安靜吃掉(fake_ort):
    """**安靜吃掉參數的代價付過一次**（frame_rate=15 印進 log 而實際跑 30）。"""
    with pytest.raises(ValueError, match="640"):
        _build(fake_ort, imgsz=960)


def test_imgsz_剛好等於輸入邊長可以通過(fake_ort):
    from perceive.ppyoloe import INPUT_SIZE

    assert _build(fake_ort, imgsz=INPUT_SIZE) is not None


def test_前處理要把值域縮到_0_1(fake_ort):
    """漏掉 /255 時實測 140 張只抓到 27 個，且與另一個偵測器零重疊。"""
    detector = _build(fake_ort)
    detector.detect(np.full((480, 640, 3), 255, dtype=np.uint8))
    blob = fake_ort["session"].fed["image"]
    assert blob.max() <= 1.0 + 1e-6
    assert blob.min() >= 0.0


def test_scale_factor_是_y_x_的順序(fake_ort):
    """順序寫反時座標會還原錯，而框仍然畫得出來 —— 看不出是 bug。"""
    from perceive.ppyoloe import INPUT_SIZE

    detector = _build(fake_ort)
    detector.detect(np.zeros((360, 1280, 3), dtype=np.uint8))
    scale = fake_ort["session"].fed["scale_factor"]
    assert scale.shape == (1, 2)
    assert scale[0][0] == pytest.approx(INPUT_SIZE / 360)
    assert scale[0][1] == pytest.approx(INPUT_SIZE / 1280)


def test_過濾低分與非目標類別(fake_ort):
    rows = [
        [2, 0.90, 10, 20, 30, 40],     # 汽車，留
        [3, 0.80, 11, 21, 31, 41],     # 機車，留
        [2, 0.10, 12, 22, 32, 42],     # 汽車但低於門檻，丟
        [0, 0.95, 13, 23, 33, 43],     # 人，不是車，丟
    ]
    detector = _build(fake_ort, rows, conf=0.30, classes=[2, 3, 5, 7])
    xyxy, conf, cls, _ = detector.detect(np.zeros((100, 100, 3), np.uint8))
    assert list(cls) == [2, 3]
    assert xyxy.shape == (2, 4)
    assert conf.min() >= 0.30


def test_丟掉_NMS_補的負一列(fake_ort):
    """輸出沒填滿時 NMS 會補 -1，照收會變成一個座標亂跳的框。"""
    rows = [[2, 0.9, 10, 20, 30, 40], [-1, 0.0, 0, 0, 0, 0]]
    detector = _build(fake_ort, rows, classes=None)
    _, _, cls, _ = detector.detect(np.zeros((100, 100, 3), np.uint8))
    assert list(cls) == [2]


def test_沒有偵測時回空陣列而不是_None(fake_ort):
    """回 None 會讓呼叫端在 len() 上炸，而那與「路上沒車」是同一件事。"""
    detector = _build(fake_ort)
    xyxy, conf, cls, elapsed = detector.detect(
        np.zeros((100, 100, 3), np.uint8))
    assert xyxy.shape == (0, 4)
    assert len(conf) == 0 and len(cls) == 0
    assert elapsed >= 0.0


def test_要求_gpu_時_cpu_要留在候選裡(fake_ort):
    """只給 CUDA 的話 provider 起不來就直接失敗；留 CPU 當退路。"""
    _build(fake_ort, device="gpu")
    assert fake_ort["session"]._requested == [
        "CUDAExecutionProvider", "CPUExecutionProvider"]


def test_掉回_cpu_要大聲(fake_ort, caplog):
    """**onnxruntime 掉回 CPU 是靜靜發生的**，症狀只是幀率莫名掉一個數量級。

    留 CPU 當退路是對的（總比整支起不來好），但不能不講。
    """
    fake_ort["active"] = ["CPUExecutionProvider"]
    with caplog.at_level(logging.ERROR, logger="perceive.ppyoloe"):
        _build(fake_ort, device="gpu")
    assert any("CPU" in r.message or "CUDAExecutionProvider" in r.message
               for r in caplog.records), "掉回 CPU 沒有留下 ERROR"


def test_用_cpu_時不要求_cuda(fake_ort):
    _build(fake_ort, device="cpu")
    assert fake_ort["session"]._requested == ["CPUExecutionProvider"]
