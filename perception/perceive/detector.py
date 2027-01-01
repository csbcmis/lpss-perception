"""偵測的封裝 —— ultralytics 只出現在這個檔案裡。

## 這裡只偵測，不追蹤

**ultralytics 內建的 BoT-SORT 已整個移除**（`model.track()` 不要加回來）。
追蹤交給 boxmot，見 `perceive/boxmot_tracker.py`。

拆開之後界線更乾淨：這裡吐出中性的 `Detection`，追蹤器把它們串成軌跡，
`tracker_adapter.py` 再轉成 `LocalTrack`。要換追蹤器只動 boxmot 那一支。

## 每支攝影機仍然要有自己的模型實例

偵測本身無狀態，但追蹤器有 —— 兩支攝影機共用一個追蹤器會把兩邊的軌跡混在
一起，症狀是 id 亂跳而不是明顯的錯誤。模型也各自一份，記憶體代價很小
（yolo26m，實測 GPU 尚有 12 GB 空間）。
"""

import logging
import os
import sys
import time
from dataclasses import dataclass

from .local_track import BBox

log = logging.getLogger("perceive.detector")

# COCO 的車輛類別：汽車、機車、巴士、貨車。與舊系統 main.VEHICLE_CLASSES 一致 ——
# **兩邊必須一樣**，否則新舊路徑的偵測數量無法比較。
VEHICLE_CLASSES = [2, 3, 5, 7]


@dataclass(frozen=True)
class Detection:
    """一次偵測的中性表示 —— **不含任何 ultralytics 型別**。

    `track_id` 為 None 表示追蹤器這一幀沒有給它 id（信心不足、尚未確認）。
    這種觀測**不該被當成軌跡**，交給 adapter 決定怎麼處理。
    """

    track_id: int
    bbox: BBox
    confidence: float
    class_id: int


class Detector:
    """單一攝影機的偵測＋追蹤器。一支攝影機一個實例。"""

    def __init__(self, camera_id, model_path, imgsz=960, conf=0.30,
                 classes=None, device=None):
        from ultralytics import YOLO      # 延後匯入：載入很重，測試不該碰到

        self._camera_id = camera_id
        self._imgsz = imgsz
        self._conf = conf
        self._classes = list(classes) if classes else list(VEHICLE_CLASSES)
        self._device = device
        log.info("[%s] 載入模型 %s（imgsz=%d conf=%.2f classes=%s）",
                 camera_id, model_path, imgsz, conf, self._classes)
        self._model = YOLO(model_path)

    def infer(self, image):
        """跑一次偵測＋追蹤，回傳 `(detections, elapsed_ms)`。

        計時只包含這一次呼叫 —— 這是判斷「推論慢不慢」的依據，
        不可把畫面轉換或後處理算進來，否則分不出瓶頸在哪。
        """
        started = time.monotonic_ns()
        # **只偵測，不追蹤。** 追蹤交給 boxmot（見 perceive/boxmot_tracker.py）——
        # ultralytics 內建的 BoT-SORT 已整個移除，不要用 model.track() 加回來。
        kwargs = dict(classes=self._classes, conf=self._conf,
                      imgsz=self._imgsz, verbose=False)
        if self._device is not None:
            kwargs["device"] = self._device
        result = self._model(image, **kwargs)[0]
        elapsed_ms = (time.monotonic_ns() - started) / 1_000_000.0

        detections = []
        boxes = getattr(result, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            # **未確認的偵測（沒有 track_id）也要回傳。**
            #
            # 原本在這裡就丟掉了，但那讓「有偵測但追蹤器沒接上」與
            # 「根本沒有偵測」在下游變成同一件事 —— 而那兩者的修法完全相反
            # （前者換追蹤器，後者要查偵測與可見度）。
            # `LocalTrackAdapter` 本來就會跳過 track_id 為 None 的，
            # 所以軌跡行為不變；改變的是 `handoff/continuity.py` 看得到全貌。
            xyxy = boxes.xyxy.tolist()
            confs = boxes.conf.tolist()
            classes = boxes.cls.int().tolist()
            ids = (boxes.id.int().tolist() if boxes.id is not None
                   else [None] * len(xyxy))
            for box, track_id, confidence, class_id in zip(
                    xyxy, ids, confs, classes):
                detections.append(Detection(
                    track_id=None if track_id is None else int(track_id),
                    bbox=BBox(float(box[0]), float(box[1]),
                              float(box[2]), float(box[3])),
                    confidence=float(confidence),
                    class_id=int(class_id)))
        return detections, elapsed_ms
