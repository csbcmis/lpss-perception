"""可讀性分數的影像版：看牌面本身，而不是看 OCR 有多自信（2026-09-21）。

`alpr/readability.py` 的邏輯回歸只用 OCR 解碼內部訊號，對反光無感 —— 牌面過曝時
OCR 常常自信地讀出一串字。這裡直接拿裁切影像微調 ImageNet 預訓練 ResNet18
（彩色 64×128）。訓練與匯出腳本含現場影像，不在本 repo；權重與其他模型同處。

**前處理必須與訓練逐位元一致**：BGR 裁切 → cv2.resize 到 128×64（INTER_AREA）→
RGB → /255 → ImageNet mean/std。ONNX 輸入 `image[N,3,64,128]` float32，輸出
`unreadable[N]` 不可讀機率；可讀性 = 1 − 不可讀機率，門檻在業務層。

沒給模型檔就不建立本類別，`edge/worker.py` 退回邏輯回歸 —— 模型檔缺失不能讓服務掛掉。
"""
import logging
import os
import re

import cv2
import numpy as np

log = logging.getLogger(__name__)

INPUT_H, INPUT_W = 64, 128
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
_STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def preprocess(plate_img_bgr):
    """BGR 裁切 → `[1,3,64,128]` float32，已正規化。與訓練腳本的 preprocess 同定義。"""
    img = cv2.resize(plate_img_bgr, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)
    img = img[:, :, ::-1].astype(np.float32) / 255.0          # BGR → RGB
    return ((img.transpose(2, 0, 1) - _MEAN) / _STD)[None]


def model_version_from_path(model_path):
    """`readability_resnet18_20260921.onnx` → `resnet18-20260921`。

    版本隨分數送給業務層（proto readability_model），重訓後靠它切資料，
    所以從檔名取而不寫死常數 —— 換權重檔就自動換版本。
    """
    stem = os.path.splitext(os.path.basename(model_path))[0]
    m = re.match(r"readability[_-](.+)$", stem)
    return (m.group(1) if m else stem).replace("_", "-")


class CnnReadability:
    """一個 process 一個實例，所有攝影機共用（無狀態）。"""

    def __init__(self, model_path, device="gpu", session=None):
        self.model_version = model_version_from_path(model_path)
        if session is None:
            import onnxruntime as ort          # 延後匯入：載入很重
            # CPU 一定要留在候選裡（與 ppyoloe.py 同理由）：只給 CUDA 時
            # provider 起不來 onnxruntime 只印 warning 然後靜靜退回 CPU。
            providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                         if device == "gpu" else ["CPUExecutionProvider"])
            session = ort.InferenceSession(model_path, providers=providers)
        self._session = session
        self._input = session.get_inputs()[0].name
        active = session.get_providers()
        log.info("可讀性 CNN 載入 %s（版本 %s，providers=%s，輸入 %dx%d）",
                 model_path, self.model_version, active, INPUT_H, INPUT_W)
        if device == "gpu" and "CUDAExecutionProvider" not in active:
            log.warning("可讀性 CNN 要求 GPU 但 CUDAExecutionProvider 沒起來，"
                        "現在跑在 CPU 上（每張約數毫秒，不致命，但要知道）")

    def unreadable(self, plate_img_bgr):
        """回傳不可讀機率 0.0～1.0；影像空或壞掉回 None（＝沒算）。"""
        if plate_img_bgr is None or plate_img_bgr.size == 0:
            return None
        out = self._session.run(None, {self._input: preprocess(plate_img_bgr)})[0]
        return float(np.clip(out.reshape(-1)[0], 0.0, 1.0))

    def readability(self, plate_img_bgr):
        """回傳可讀性 0.0～1.0，越高越可信；沒算回 None。"""
        p = self.unreadable(plate_img_bgr)
        return None if p is None else 1.0 - p
