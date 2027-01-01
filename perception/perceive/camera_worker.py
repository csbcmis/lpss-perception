"""單支攝影機的完整感知管線：擷取 → 偵測 → 追蹤 → LocalTrack。

## 結構

    PyAvCaptureWorker  ──►  LatestFrameStore(1)  ──►  本執行緒
      （自己的執行緒）                                  Detector → Adapter

擷取在自己的執行緒、以來源速率（30 fps）持續讀；這裡以推論的速率消費，
每次都拿**最新的一幀**。推論慢就丟掉中間的畫面，不排隊。

Phase 1 已實測這個結構成立：42 次刻意讓消費端停 30 秒，capture_fps 維持 30.0
完全不受影響，取到手的畫面只舊 15 ms。

## 一支攝影機一個實例，狀態完全不共用

`CameraWorker` 自己持有 store、擷取工作者、Detector（含追蹤器狀態）、Adapter。
**沒有任何一項是類別層級或跨實例共用的。**

舊系統的 global_id 每 0.2 秒跳一號、10 分鐘 320 次身分改變，根源就是共用狀態。
這裡從結構上讓那件事無法發生。

## 這一層刻意不做的事

不做地面投影、不做關注區域過濾、不做車牌偵測、不做 OCR、不做融合。
那些都是後面的 Phase —— 混進來就會重現舊架構「一個 CameraThread 牽動整條鏈」
的問題，而那正是這次重寫要拆掉的東西。
"""

import logging
import threading
import time

from alpr.aggregate import MAX_SAMPLES
from alpr.gating import ReadGate
from capture.metrics import summarize
from capture.pyav_source import PyAvCaptureWorker
from capture.store import LatestFrameStore
from plates.job import OcrJob

from .detector import Detector
from .local_track import TrackState
from .tracker_adapter import LocalTrackAdapter

log = logging.getLogger("perceive.worker")

# 同一條軌跡最快多久投遞一次讀牌。
#
# **不要每幀都投遞。** 30 fps 下一台車通過要十幾秒，那是數百次投遞，
# 而投票上限只有 8 個樣本 —— 多投的部分純粹在搶佇列。200 ms 對 8 個樣本
# 來說是 1.6 秒，遠短於車輛在可讀範圍內停留的時間。
DEFAULT_SUBMIT_INTERVAL_MS = 200.0


class CameraWorker(threading.Thread):
    """一支攝影機的感知執行緒。"""

    daemon = True

    def __init__(self, camera_id, url, model_path, metrics,
                 imgsz=960, conf=0.30, device=None,
                 report_interval_s=60.0, on_tracks=None, on_detections=None,
                 crop_buffer=None, region=None,
                 dump_dir=None, dump_frames=0,
                 plate_queue=None, plate_worker=None,
                 submit_interval_ms=DEFAULT_SUBMIT_INTERVAL_MS,
                 crop_padding=0.0):
        super().__init__(name=f"perceive-{camera_id}")
        self._camera_id = camera_id
        self._metrics = metrics
        self._report_interval_s = report_interval_s
        self._on_tracks = on_tracks
        self._on_detections = on_detections
        # 交接證據用的裁切暫存（可以完全不接）
        self._crop_buffer = crop_buffer
        # 關注區域。**None 代表不過濾，不是全部排除** ——
        # 空區域會讓這支攝影機一台車都不回報，而症狀與「路上沒車」一模一樣。
        self._region = region
        self._outside_region = 0
        # 離線掃描用：存下 N 張**完整畫面**。
        # 不另開 RTSP 連線 —— 攝影機的同時 session 數有限。
        self._dump_dir = dump_dir
        self._dump_remaining = dump_frames
        self._dump_frames_total = dump_frames
        if dump_dir and dump_frames:
            import os
            os.makedirs(os.path.join(dump_dir, camera_id), exist_ok=True)

        self._store = LatestFrameStore()
        self._capture = PyAvCaptureWorker(camera_id, url, self._store, metrics)
        self._detector = Detector(camera_id, model_path, imgsz=imgsz,
                                  conf=conf, device=device)
        self._adapter = LocalTrackAdapter(camera_id)
        self._stop_event = threading.Event()

        # ── 讀牌（非同步，可以完全不接）─────────────────────────────
        self._plate_queue = plate_queue
        self._plate_worker = plate_worker
        self._submit_interval_ms = submit_interval_ms
        # 裁切的外擴比例。**做成參數而不是寫死** —— 後續要看異常紀錄的截圖
        # 時很可能要調整取景範圍，那時改設定而不是改程式。
        self._crop_padding = crop_padding
        self._gate = ReadGate()
        self._last_submit_ms = {}
        self._seq = 0
        self._submit_stats = {"投遞": 0, "覆蓋": 0, "佇列滿": 0,
                              "閘門擋下": 0, "樣本已足": 0, "太頻繁": 0}

    def stop(self):
        self._stop_event.set()
        self._capture.stop()
        self._store.close()

    def start(self):
        # 擷取先起來：它與消費端無關，越早開始讀越早進入穩態
        self._capture.start()
        super().start()

    def run(self):
        age_started = []
        age_finished = []
        detect_samples = []
        processed = 0
        window_started = time.monotonic()

        while not self._stop_event.is_set():
            frame = self._store.take(timeout=1.0)
            if frame is None:
                continue

            take_ns = time.monotonic_ns()
            age_start = frame.age_ms(take_ns)

            if self._dump_remaining > 0:
                self._dump(frame)

            try:
                detections, detect_ms = self._detector.infer(frame.image)
            except Exception as exc:                      # noqa: BLE001
                # 推論失敗不能讓執行緒死掉 —— 一支攝影機黑掉在畫面上與
                # 「路上沒車」完全一樣，是最難察覺的故障。
                log.warning("[%s] 推論例外：%s", self._camera_id, exc)
                self._metrics.write("inference_exception", {"error": str(exc)})
                continue

            # **原始偵測要先送出去，再更新軌跡。** 稽核要用「這一幀有哪些框」
            # 去解釋「這一幀誕生的軌跡」，順序反了就對不上幀。
            #
            # 稽核拿到的是**未過濾**的偵測：要回答「前後有沒有相近的框」，
            # 區域外的框一樣是證據。過濾只作用在軌跡上。
            if self._on_detections is not None:
                self._on_detections(detections, frame.stream_time_ms,
                                    frame.image)

            detections = self._within_region(detections, frame)

            if self._crop_buffer is not None:
                for detection in detections:
                    if detection.track_id is not None:
                        self._crop_buffer.observe(detection.track_id,
                                                  frame.image, detection.bbox,
                                                  detection.class_id)

            tracks = self._adapter.update(
                detections,
                scene_time_ms=frame.stream_time_ms,
                monotonic_ms=take_ns / 1_000_000.0)

            if self._plate_queue is not None:
                self._submit_plate_jobs(tracks, frame, take_ns)

            if self._on_tracks is not None:
                # 帶上單調時間：下游要量「消失到再出現隔多久」，
                # 而場景時間可能是 None（那一幀沒有 PTS）。
                self._on_tracks(tracks, take_ns / 1_000_000.0)

            age_end = frame.age_ms(time.monotonic_ns())
            processed += 1
            age_started.append(age_start)
            age_finished.append(age_end)
            detect_samples.append(detect_ms)

            elapsed = time.monotonic() - window_started
            if elapsed >= self._report_interval_s:
                self._report(elapsed, processed, age_started, age_finished,
                             detect_samples, frame.stream_time_ms)
                age_started = []
                age_finished = []
                detect_samples = []
                processed = 0
                window_started = time.monotonic()

    def _dump(self, frame):
        """存一張完整畫面供離線掃描。**存原始解析度** ——
        縮圖會讓 imgsz 的比較失去意義（那正是要掃的變數之一）。
        """
        import os

        import cv2
        index = self._dump_frames_total - self._dump_remaining
        path = os.path.join(self._dump_dir, self._camera_id,
                            "%05d.jpg" % index)
        ok, buf = cv2.imencode(".jpg", frame.image,
                               [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if ok:
            with open(path, "wb") as handle:
                handle.write(buf.tobytes())
        self._dump_remaining -= 1
        if self._dump_remaining == 0:
            log.info("[%s] 已存下 %d 張完整畫面供離線掃描",
                     self._camera_id, self._dump_frames_total)

    def _within_region(self, detections, frame):
        """濾掉關注區域外的偵測。

        **判定點是 bbox 底邊中點**（車與地面的接觸處），與地面投影、跨視角
        映射同一個錨點 —— 用中心點會隨車高浮動，大車在邊界會忽進忽出。

        區域外的車不該佔 track、不該參與跨機關聯、不該吃 OCR 算力。
        例如道路旁停放的車：量得準也映射得準，但**不該管** ——
        沒有這道過濾時，停著的車會產生存活很久的軌跡，污染交接候選。
        """
        if self._region is None:
            return detections
        height, width = frame.image.shape[:2]
        kept = []
        for detection in detections:
            foot = detection.bbox.foot_point()
            if self._region.contains((foot.x, foot.y), (width, height)):
                kept.append(detection)
            else:
                self._outside_region += 1
        return kept

    def _submit_plate_jobs(self, tracks, frame, take_ns):
        """把值得讀牌的軌跡投遞給讀牌執行緒。

        **這裡只做裁切與投遞，不做辨識。** 一旦在這個迴圈裡跑車牌偵測或 OCR，
        「OCR 慢」就會直接變成「追蹤掉幀」，而那正是舊架構的問題 ——
        追蹤掉幀又讓跨機交接失敗，兩件事的因果在指標上分不開。

        每一種不投遞的理由都要記數。「讀不到牌」的可能原因太多，
        沒有這些數字就分不出是閘門擋掉、佇列滿了，還是真的辨識失敗。
        """
        now_ms = take_ns / 1_000_000.0
        frame_height = frame.image.shape[0]

        for track in tracks:
            if track.state is TrackState.LOST:
                # 車走了：清掉待處理的 job 與累積的結果，不要無限累積
                self._last_submit_ms.pop(track.local_track_id, None)
                if self._plate_worker is not None:
                    self._plate_worker.drop(self._camera_id,
                                            track.local_track_id)
                continue

            box = (track.bbox.x1, track.bbox.y1, track.bbox.x2, track.bbox.y2)

            if not self._gate.evaluate(box, frame_height).ok:
                self._submit_stats["閘門擋下"] += 1
                continue

            if self._plate_worker is not None and \
                    self._plate_worker.sample_count(
                        self._camera_id, track.local_track_id) >= MAX_SAMPLES:
                # 投票上限已滿，再讀也不會進投票 —— 純粹在搶佇列
                self._submit_stats["樣本已足"] += 1
                continue

            last = self._last_submit_ms.get(track.local_track_id)
            if last is not None and now_ms - last < self._submit_interval_ms:
                self._submit_stats["太頻繁"] += 1
                continue

            crop = self._crop(frame.image, track.bbox, frame_height)
            if crop is None:
                continue

            self._last_submit_ms[track.local_track_id] = now_ms
            self._seq += 1
            outcome = self._plate_queue.submit(OcrJob(
                camera_id=self._camera_id,
                local_track_id=track.local_track_id,
                image=crop,
                vehicle_box=tuple(int(v) for v in box),
                frame_height=frame_height,
                scene_time_ms=track.scene_time_ms,
                created_monotonic_ms=now_ms,
                seq=self._seq))
            if outcome == "replaced":
                self._submit_stats["覆蓋"] += 1
            elif outcome == "dropped_oldest":
                self._submit_stats["佇列滿"] += 1
            else:
                self._submit_stats["投遞"] += 1

    def _crop(self, image, bbox, frame_height):
        """裁出車輛區域。**必須回傳副本，不是 view。**

        view 會讓整張 1080p 畫面在 job 排隊期間無法回收 —— 32 個 job
        就是 200 MB，而且參照合法，GC 看起來完全正常。
        `edge/worker.py` 早就踩過同一件事。
        """
        pad_x = bbox.width * self._crop_padding
        pad_y = bbox.height * self._crop_padding
        x1 = max(0, int(bbox.x1 - pad_x))
        y1 = max(0, int(bbox.y1 - pad_y))
        x2 = min(image.shape[1], int(bbox.x2 + pad_x))
        y2 = min(frame_height, int(bbox.y2 + pad_y))
        if x2 <= x1 or y2 <= y1:
            return None
        crop = image[y1:y2, x1:x2]
        return crop.copy() if crop.size else None

    def _report(self, elapsed, processed, age_started, age_finished,
                detect_samples, scene_time_ms):
        counters = self._store.snapshot_counters()
        self._metrics.write("inference", {
            "window_s": round(elapsed, 3),
            "inference_fps": round(processed / elapsed, 2) if elapsed else 0.0,
            # **這是本節最重要的欄位。** inference_fps 高不代表處理的是即時畫面 ——
            # 一個落後 3 秒的管線也可以跑得很順，舊系統就有這個盲點。
            "frame_age_when_inference_started": summarize(age_started),
            "frame_age_when_inference_finished": summarize(age_finished),
            "detector_ms": summarize(detect_samples),
            "skipped_frames": counters["replaced_count"],
            "tracks_created": self._adapter.created_count,
            "tracks_lost": self._adapter.lost_count,
            "tracks_active": self._adapter.active_count,
            # 讀牌的投遞統計。**這是每支攝影機各自的** ——
            # 讀牌執行緒本身的統計由擁有它的主迴圈記錄（它是共用的，
            # 兩支攝影機都來報會把樣本切成兩半，數字失真）。
            "plate_submit": dict(self._submit_stats),
            # **這個數字必須看得到。** 沒有它就分不出「路上沒車」與
            # 「區域畫錯了」—— 兩者的畫面一模一樣。
            "outside_region": self._outside_region,
        }, stream_time_ms=scene_time_ms)
        log.info("[%s] %.0f 秒：推論 %.1f fps／取到手畫面舊 p50 %.0f p95 %.0f ms"
                 "／偵測 p50 %.0f ms／軌跡 建立 %d 消失 %d 存活 %d",
                 self._camera_id, elapsed, processed / elapsed,
                 summarize(age_started)["p50"], summarize(age_started)["p95"],
                 summarize(detect_samples)["p50"],
                 self._adapter.created_count, self._adapter.lost_count,
                 self._adapter.active_count)
