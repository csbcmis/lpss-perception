"""可讀性 CNN（alpr/readability_cnn.py）與它接進 worker／gRPC 的合約。

守三件事：前處理的形狀與數值定義（訓練是照這個定義擬合的，改了分數就失真）、
沒模型時退回邏輯回歸且版本字串跟著換、版本字串傳到 proto。用假 session，不需要權重。
"""
import numpy as np
import pytest

from alpr import readability as lr
from alpr.readability_cnn import (CnnReadability, INPUT_H, INPUT_W, model_version_from_path,
                                  preprocess)


class _FakeInput:
    name = "image"


class _FakeSession:
    """回傳固定不可讀機率，並記下收到的輸入。"""

    def __init__(self, value=0.8, providers=("CPUExecutionProvider",)):
        self.value = value
        self.seen = []
        self._providers = list(providers)

    def get_inputs(self):
        return [_FakeInput()]

    def get_providers(self):
        return self._providers

    def run(self, _outputs, feeds):
        x = feeds["image"]
        self.seen.append(x)
        return [np.full((x.shape[0],), self.value, dtype=np.float32)]


def test_前處理形狀與正規化():
    img = np.full((50, 80, 3), 255, np.uint8)      # 全白 BGR
    x = preprocess(img)
    assert x.shape == (1, 3, INPUT_H, INPUT_W) and x.dtype == np.float32
    # 全白 → (1 - mean) / std，逐通道
    assert np.allclose(x[0, 0], (1 - 0.485) / 0.229, atol=1e-5)
    assert np.allclose(x[0, 2], (1 - 0.406) / 0.225, atol=1e-5)


def test_前處理是_BGR_轉_RGB():
    img = np.zeros((40, 60, 3), np.uint8)
    img[:, :, 2] = 255                              # BGR 的 R 通道
    x = preprocess(img)
    assert x[0, 0].mean() > x[0, 1].mean()          # RGB 第 0 通道最亮


def test_版本從檔名取():
    assert model_version_from_path("/runs/models/readability_resnet18_20260921.onnx") == "resnet18-20260921"
    assert model_version_from_path("readability-foo_bar.onnx") == "foo-bar"
    assert model_version_from_path("whatever.onnx") == "whatever"


def test_分數與可讀性互補_空影像回_None():
    m = CnnReadability("readability_resnet18_20260921.onnx", device="cpu", session=_FakeSession(0.8))
    img = np.zeros((30, 90, 3), np.uint8)
    assert m.unreadable(img) == pytest.approx(0.8)
    assert m.readability(img) == pytest.approx(0.2)
    assert m.unreadable(np.zeros((0, 0, 3), np.uint8)) is None
    assert m.unreadable(None) is None
    assert m.model_version == "resnet18-20260921"


def test_worker_有_scorer_用_CNN_沒有就退回_LR():
    from edge.worker import CameraWorker
    scorer = CnnReadability("readability_resnet18_x.onnx", device="cpu", session=_FakeSession(0.9))
    w_cnn = CameraWorker("A1", detect_vehicles=lambda f: [], readability_scorer=scorer)
    w_lr = CameraWorker("A1", detect_vehicles=lambda f: [])
    img = np.zeros((40, 100, 3), np.uint8)
    detail = dict(nchar=7, mean_conf=0.99, min_conf=0.98, min_margin=0.9, max_ent=0.1,
                  mean_ent=0.05, max_pblank=0.1, blank_ratio=0.6)
    assert w_cnn._score_readability(detail, img) == pytest.approx(0.1)
    assert w_cnn.readability_model == "resnet18-x"
    assert w_lr._score_readability(detail, img) == pytest.approx(lr.readability(detail, 40, 100))
    assert w_lr.readability_model == lr.MODEL_VERSION


def test_proto_帶出實際用到的模型版本():
    from edge.worker import VehicleObservation
    from rpc.service import to_plate_read
    obs = VehicleObservation(camera_id="A1", local_track_id=1, vehicle_class=2, box=(0, 0, 10, 10), timestamp_ms=0)
    obs.readability = 0.3
    obs.readability_model = "resnet18-20260921"
    msg = to_plate_read(obs)
    assert msg.HasField("readability") and msg.readability == pytest.approx(0.3)
    assert msg.readability_model == "resnet18-20260921"
    # 沒帶版本（舊路徑）→ 退回邏輯回歸的版本常數，不留空字串
    obs.readability_model = None
    assert to_plate_read(obs).readability_model == lr.MODEL_VERSION
