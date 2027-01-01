"""讀牌工作執行緒 —— 把既有的 `alpr/` 演算法搬到主路徑之外。

**這個檔案不含任何辨識邏輯。** 車牌偵測、幾何過濾、前處理、CTC 解碼、
格式判定、投票，全部呼叫既有的 `alpr/`：

    alpr.gating.is_plausible_plate    幾何過濾（模型會把車身文字當車牌）
    alpr.ocr.PaddleOcrRecognizer      固定 3.0:1 拉伸 + 34 字元集
    alpr.base.normalize_plate         I→1、O→0
    alpr.aggregate.TrackAggregator    多幀投票，MAX_SAMPLES=8

前處理、解碼與格式判定由 alpr 統一維護。

## 讀出來的結果怎麼回到主路徑

用 `lookup((攝影機, 軌跡))` 拉，**不用 callback**。

理由：callback 會讓 worker 執行緒跑進主路徑的程式碼，於是「OCR 慢」又能
影響主路徑 —— 那正是這個 Phase 要消除的東西。拉取模式下 worker 只寫自己的
字典，主路徑要用才讀，兩邊完全不互相等待。
"""

import logging
import threading
import time

from alpr.aggregate import PlateVote, TrackAggregator
from alpr.base import normalize_plate
from alpr.gating import is_plausible_plate

log = logging.getLogger("plates.worker")

# 車牌高度中約 60% 是字元高度（台灣車牌的字元佔比）。
# 與 edge/worker.py 的 CHAR_HEIGHT_RATIO 相同 —— **兩邊必須一致**，
# 否則新舊路徑的 char_height_px 不可比，而 20 px 門檻正是用它判斷的。
CHAR_HEIGHT_RATIO = 0.6

PLATE_IMGSZ = 416       # 與舊路徑一致（main.make_plate_detector）


class PlateWorker(threading.Thread):
    """單一執行緒消費 JobQueue，結果存在自己的字典裡供主路徑拉取。"""

    daemon = True

    def __init__(self, queue, metrics, plate_model_path=None,
                 ocr_model_path=None, charset_path=None,
                 plate_conf=0.25, device=None):
        super().__init__(name="plate-worker")
        self._queue = queue
        self._metrics = metrics
        self._plate_conf = plate_conf
        self._device = device
        self._stop_event = threading.Event()

        self._aggregator = TrackAggregator()
        self._results = {}
        self._results_lock = threading.Lock()

        self._plate_model = self._load_plate_model(plate_model_path)
        self._ocr = self._load_ocr(ocr_model_path, charset_path)

        self.read_count = 0
        self.filtered_count = 0
        self.no_plate_count = 0
        self.error_count = 0
        self._latency_samples = []

    # ── 載入 ──────────────────────────────────────────────────────────
    @staticmethod
    def _load_plate_model(path):
        """缺車牌模型就停用讀牌。**不要讓服務掛掉** —— 沒有車號仍然能追蹤，
        而追蹤才是攔截的必要條件。"""
        if not path:
            log.warning("未提供車牌模型，讀牌停用")
            return None
        try:
            from ultralytics import YOLO
            log.info("載入車牌模型 %s", path)
            return YOLO(path)
        except Exception as exc:                        # noqa: BLE001
            log.warning("車牌模型載入失敗，讀牌停用：%s", exc)
            return None

    @staticmethod
    def _load_ocr(model_path, charset_path):
        if not model_path or not charset_path:
            log.warning("未提供 OCR 模型或字元表，字元辨識停用")
            return None
        try:
            from alpr.ocr import PaddleOcrRecognizer
            return PaddleOcrRecognizer(model_path, charset_path)
        except Exception as exc:                        # noqa: BLE001
            log.warning("字元辨識停用：%s", exc)
            return None

    # ── 對外 ──────────────────────────────────────────────────────────
    def lookup(self, camera_id, local_track_id):
        """取這條軌跡目前的投票結果；沒有就 None。主路徑呼叫，不會被阻塞。"""
        with self._results_lock:
            return self._results.get((camera_id, local_track_id))

    def drop(self, camera_id, local_track_id):
        """軌跡消失時釋放。長時間執行不可無限累積。"""
        key = (camera_id, local_track_id)
        self._queue.drop(key)
        with self._results_lock:
            self._results.pop(key, None)
        self._aggregator.drop(key)

    def sample_count(self, camera_id, local_track_id):
        """已累積幾個樣本 —— 生產端用它決定還要不要繼續投遞。"""
        result = self.lookup(camera_id, local_track_id)
        return result.sample_count if result else 0

    def stop(self):
        self._stop_event.set()
        self._queue.close()

    def process(self, job):
        """同步處理一個 job。**離線分析用** ——

        讓離線掃描走與線上完全相同的路徑。自己另寫一份讀牌流程，
        量到的就是另一套程式的表現，那沒有意義。
        """
        self._process(job)

    def results(self):
        """目前所有軌跡的投票結果快照。"""
        with self._results_lock:
            return list(self._results.values())

    # ── 主迴圈 ────────────────────────────────────────────────────────
    def run(self):
        while not self._stop_event.is_set():
            job = self._queue.take(timeout=1.0)
            if job is None:
                continue
            started = time.monotonic_ns()
            try:
                self._process(job)
            except Exception as exc:                    # noqa: BLE001
                # 讀牌失敗不能讓執行緒死掉 —— 死了就再也讀不到任何車牌，
                # 而追蹤照常運作，症狀是「突然都讀不到牌」查不出原因。
                self.error_count += 1
                log.warning("[%s] 讀牌例外：%s", job.camera_id, exc)
                self._metrics.write("ocr_exception", {"error": str(exc)})
            self._latency_samples.append(
                (time.monotonic_ns() - started) / 1_000_000.0)

    def _process(self, job):
        if self._plate_model is None:
            return
        kwargs = dict(conf=self._plate_conf, imgsz=PLATE_IMGSZ, verbose=False)
        if self._device is not None:
            kwargs["device"] = self._device
        result = self._plate_model(job.image, **kwargs)[0]
        if result.boxes is None or len(result.boxes) == 0:
            self.no_plate_count += 1
            return

        # 幾何過濾是**必要的第二道防線** —— 實測模型會把車門上的多行電話號碼
        # 框成車牌（長寬比 0.70）。見 alpr/gating.py 與 tests/test_gating.py。
        #
        # **車輛框要用裁切自己的範圍 `(0, 0, w, h)`，不是原圖座標。**
        # 車牌偵測跑在裁切上，回傳的框是裁切內座標；拿原圖座標的車輛框去比，
        # 中心點檢查必定失敗。而且 `is_plausible_plate` 的第三個位置參數是
        # `min_aspect` 不是 frame_height —— 傳錯會讓長寬比門檻變成 1080。
        # 兩個錯任一個都會讓辨識數歸零，而 log 只顯示「幾何過濾」很多。
        crop_h, crop_w = job.image.shape[:2]
        crop_bounds = (0, 0, crop_w, crop_h)

        plausible = []
        for box, confidence in zip(result.boxes.xyxy.cpu().numpy(),
                                   result.boxes.conf.cpu().numpy()):
            plate_box = [int(v) for v in box]
            verdict = is_plausible_plate(plate_box, crop_bounds)
            if verdict.ok:
                plausible.append((plate_box, float(confidence)))
            else:
                self.filtered_count += 1

        if not plausible:
            return

        # 只對最佳候選做 OCR —— 對全部做是浪費，而且會引入雜訊
        (px1, py1, px2, py2), _ = max(plausible, key=lambda p: p[1])
        char_height_px = (py2 - py1) * CHAR_HEIGHT_RATIO

        plate_img = job.image[max(0, py1):py2, max(0, px1):px2]
        if plate_img.size == 0 or self._ocr is None:
            return

        text, confidence = self._ocr.read_text(plate_img)
        if not text:
            return

        self.read_count += 1
        plate = normalize_plate(text)
        self._aggregator.add(job.key, PlateVote(
            plate=plate, confidence=confidence,
            char_height_px=char_height_px, seq=job.seq))

        voted = self._aggregator.result(job.key)
        if voted is not None:
            with self._results_lock:
                self._results[job.key] = voted

    # ── 指標 ──────────────────────────────────────────────────────────
    def report(self):
        """取出並清空這一輪的統計。由主迴圈定期呼叫。"""
        from capture.metrics import summarize

        samples = self._latency_samples
        self._latency_samples = []
        payload = {
            "ocr_latency_ms": summarize(samples),
            "ocr_reads": self.read_count,
            "ocr_geometry_filtered": self.filtered_count,
            "ocr_no_plate": self.no_plate_count,
            "ocr_errors": self.error_count,
            "ocr_tracks_held": len(self._results),
        }
        payload.update(self._queue.snapshot_counters())
        return payload
