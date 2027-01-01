"""PerceptionService 的 gRPC 實作。

把感知層的內部型別轉成 proto 訊息並廣播給訂閱者。轉換層刻意獨立成函式
（to_plate_read），因為內部欄位名與 proto 欄位名並不一致，這種錯配不會有
型別錯誤，只會讓某些欄位安靜地變成預設值。

執行緒模型：worker 執行緒呼叫 publish_*，gRPC handler 執行緒各自從自己的
訂閱佇列取值。兩者透過 EventBroker 解耦，publish 永不阻塞 ——
一個卡住的客戶端不能拖慢偵測管線。

**地面座標已整段移除（2026-08-20）**，因此 `SubscribeGroundTracks` 與
`GetActiveTracks` 明確回 UNIMPLEMENTED，而不是回一條永遠沒有資料的串流。
proto 的定義刻意留著（C# 側有一份副本，需手動同步），但服務端不再假裝
支援 —— 安靜的空串流會讓客戶端一直等，那正是這個專案一路在避免的故障。
"""

import logging
import threading
import time

import grpc

from perceive.local_track import vehicle_class_name

from . import lpss_pb2, lpss_pb2_grpc
from .broker import EventBroker

log = logging.getLogger(__name__)

TOPIC_PLATES = "plates"
TOPIC_TRAFFIC = "traffic"

# 快取上限。超過就丟最舊的 —— 快照只在警報當下有用，過期的沒有保留價值。
DEFAULT_SNAPSHOT_CACHE = 64


def to_plate_read(observation, global_track_id=0, snapshot_ref="", crop_jpeg=b"",
                  vehicle_crop_jpeg=b""):
    """VehicleObservation → proto PlateRead。"""
    # 框用**最佳樣本幀**的（有投票結果時），與 plate_crop／vehicle_crop／
    # snapshot_ref 同一幀 —— 佐證圖的所有元素必須同源，業務層拿這兩組框
    # 疊在 GetSnapshot 拉回的全景上，框與圖不同幀就會指錯位置。
    # 沒有投票結果時退回當下幀的框（發布只發生在有結果時，這是防禦）。
    x1, y1, x2, y2 = (getattr(observation, "evidence_vehicle_box", None)
                      or observation.box)
    # 沒偵測到車牌時送 0 —— proto3 的 int32 沒有「未設定」，四個 0 是
    # 業務層判斷「沒有牌面座標」的約定（合法的框不可能是 0,0,0,0）。
    px1, py1, px2, py2 = (getattr(observation, "evidence_plate_box", None)
                          or observation.plate_box or (0, 0, 0, 0))
    # 可讀性是 optional 欄位：沒算（None）就不設定，讓 has_readability 為 False；
    # 算出來的 0.0 是合法分數，要設定。不拿分數當 sentinel。
    # 版本由 worker 帶出（CNN 是檔名版本、LR 是常數）；舊觀測沒帶就退回 LR 常數，
    # 不留空字串 —— 業務層拿它切資料，空的等於這筆分數不知道誰算的。
    from alpr.readability import MODEL_VERSION as lr_readability_version
    readability = getattr(observation, "readability", None)
    optional_fields = {}
    if readability is not None:
        optional_fields["readability"] = float(readability)
        optional_fields["readability_model"] = (getattr(observation, "readability_model", None)
                                                or lr_readability_version)
    return lpss_pb2.PlateRead(
        **optional_fields,
        camera_id=observation.camera_id,
        local_track_id=max(0, observation.local_track_id),
        global_track_id=global_track_id,
        plate=observation.plate,
        raw_text=observation.frame_raw_text,
        confidence=observation.plate_confidence,
        format_ok=observation.format_ok,
        char_height_px=observation.char_height_px,
        # 投票統計：業務層的信心閘門靠這兩欄。少了它們，對方只看得到最後那個
        # 字串，分不出「讀得很穩」與「每幀都在跳」——
        # 實測同一台車 3 秒內讀出 AB123 → AB1234 → AXB123（車牌為示意），
        # agreement 只有 0.38。
        agreement=observation.agreement,
        sample_count=observation.sample_count,
        box_x1=x1, box_y1=y1, box_x2=x2, box_y2=y2,
        # 牌面座標。業務層在全景圖上框出牌面並拉引線到放大的車牌裁切圖，
        # 只有車輛框的話引線指不出是哪一面牌（大車佔滿半個畫面時尤其明顯）。
        plate_box_x1=px1, plate_box_y1=py1,
        plate_box_x2=px2, plate_box_y2=py2,
        captured_ms=observation.timestamp_ms,
        snapshot_ref=snapshot_ref,
        plate_crop_jpeg=crop_jpeg,
        # ReID 資料收集：車輛全身裁切（與車牌裁切同一筆最佳樣本）與車種。
        # 車種名稱走 perceive.local_track.vehicle_class_name —— 全系統唯一一份。
        vehicle_crop_jpeg=vehicle_crop_jpeg,
        vehicle_class=vehicle_class_name(observation.vehicle_class),
        # OCR 第二選擇（2026-09-07）。可讀性在上面以 optional 欄位處理。
        plate_alternatives=list(getattr(observation, "plate_alternatives", ()) or ()),
    )


class PerceptionService(lpss_pb2_grpc.PerceptionServiceServicer):
    """感知層對外的 gRPC 服務。"""

    def __init__(self, broker=None, snapshot_cache_size=DEFAULT_SNAPSHOT_CACHE):
        self._broker = broker or EventBroker()
        self._health = {}
        self._snapshots = {}
        self._snapshot_order = []
        self._cache_size = snapshot_cache_size
        self._lock = threading.Lock()
        self._model_name = ""
        self._alpr_name = ""
        # camera_id -> 套用設定的 callable。由 main 註冊，讓 gRPC 執行緒
        # 能把設定交給對應的攝影機執行緒。沒註冊的攝影機一律回報 unknown，
        # 不可靜默接受 —— 「設定存了但沒作用」是最難查的一種故障。
        self._settings_sinks = {}

    def register_settings_sink(self, camera_id, apply_fn):
        """註冊某支攝影機的設定套用函式。"""
        with self._lock:
            self._settings_sinks[camera_id] = apply_fn

    # ── 供 worker 呼叫（非 gRPC 介面）──────────────────

    def set_engine_names(self, model_name, alpr_name):
        """記錄目前使用的模型名稱，供健康查詢回報。"""
        self._model_name = model_name
        self._alpr_name = alpr_name

    def publish_plate(self, observation, global_track_id=0,
                      snapshot_ref="", crop_jpeg=b"", vehicle_crop_jpeg=b""):
        """發布一次讀牌事件。"""
        self._broker.publish(TOPIC_PLATES, to_plate_read(
            observation, global_track_id, snapshot_ref, crop_jpeg,
            vehicle_crop_jpeg))

    def publish_traffic(self, camera_id, window_start_ms, window_seconds, tally):
        """發布一次軌跡普查（偵測到幾台車，不需讀到牌）。

        tally 是 {車種 class id: 軌跡數}，與 log 的車種普查同一份數字 ——
        兩者必須永遠一致，報表對不上 log 時會查不出哪邊才是真的。
        """
        self._broker.publish(TOPIC_TRAFFIC, lpss_pb2.TrafficStat(
            camera_id=camera_id,
            window_start_ms=window_start_ms,
            window_seconds=window_seconds,
            total_tracks=sum(tally.values()),
            classes=[
                lpss_pb2.TrafficClassCount(
                    vehicle_class=vehicle_class_name(class_id), tracks=count)
                for class_id, count in sorted(tally.items())
            ],
        ))

    def update_health(self, camera_id, **fields):
        """更新單支攝影機的健康狀態。"""
        with self._lock:
            self._health[camera_id] = fields

    def store_snapshot(self, ref, jpeg, camera_id, captured_ms):
        """存入全景快照。超過上限丟最舊的 —— 快照只在警報當下有價值。"""
        with self._lock:
            self._snapshots[ref] = (jpeg, camera_id, captured_ms)
            self._snapshot_order.append(ref)
            while len(self._snapshot_order) > self._cache_size:
                self._snapshots.pop(self._snapshot_order.pop(0), None)

    # ── gRPC 介面 ──────────────────────────────────────

    def SubscribeGroundTracks(self, request, context):
        """已移除。地面座標不再產生 —— 明確拒絕，不回空串流。"""
        log.info("拒絕軌跡訂閱（來自 %s）：地面座標已移除",
                 request.client.client_id or "unknown")
        context.abort(grpc.StatusCode.UNIMPLEMENTED,
                      "地面座標已移除，請改訂閱 SubscribePlateReads")

    def SubscribePlateReads(self, request, context):
        """讀牌事件串流。"""
        cameras = set(request.camera_ids)
        with self._broker.subscribe(TOPIC_PLATES) as sub:
            context.add_callback(sub.close)
            for read in sub:
                if cameras and read.camera_id not in cameras:
                    continue
                yield read

    def SubscribeTrafficStats(self, request, context):
        """軌跡普查串流。每支攝影機約 60 秒一筆，低頻。"""
        cameras = set(request.camera_ids)
        with self._broker.subscribe(TOPIC_TRAFFIC) as sub:
            context.add_callback(sub.close)
            for stat in sub:
                if cameras and stat.camera_id not in cameras:
                    continue
                yield stat

    def GetActiveTracks(self, request, context):
        """已移除。地面座標不再產生 —— 明確拒絕，不回空清單。"""
        context.abort(grpc.StatusCode.UNIMPLEMENTED,
                      "地面座標已移除，請改訂閱 SubscribePlateReads")

    def GetSnapshot(self, request, context):
        """取回指定 ref 的全景圖。"""
        with self._lock:
            entry = self._snapshots.get(request.snapshot_ref)
        if entry is None:
            return lpss_pb2.SnapshotReply(found=False)
        jpeg, camera_id, captured_ms = entry
        return lpss_pb2.SnapshotReply(
            found=True, jpeg=jpeg, camera_id=camera_id, captured_ms=captured_ms)

    def GetHealth(self, request, context):
        """各攝影機健康狀態。server_time_ms 讓客戶端能偵測時鐘偏移 ——
        節點時鐘可能不同步。"""
        with self._lock:
            cameras = [
                lpss_pb2.CameraHealth(camera_id=cid, **fields)
                for cid, fields in self._health.items()
            ]
        return lpss_pb2.HealthReply(
            cameras=cameras,
            server_time_ms=int(time.time() * 1000),
            model_name=self._model_name,
            alpr_name=self._alpr_name,
        )

    def ApplyCameraSettings(self, request, context):
        """套用業務層推來的操作性設定（讀牌開關、關注區域）。

        **每一支的結果都要回報。** 套用了哪些、哪些攝影機不存在、哪些設定被
        拒絕，三者分開回 —— 只回一個成功與否，會讓「管理端存了設定卻沒生效」
        變成無從查起的問題。
        """
        applied, unknown, rejected = [], [], []
        with self._lock:
            sinks = dict(self._settings_sinks)

        for settings in request.cameras:
            apply_fn = sinks.get(settings.camera_id)
            if apply_fn is None:
                unknown.append(settings.camera_id)
                log.warning("收到未知攝影機的設定：%s", settings.camera_id)
                continue
            try:
                apply_fn(settings)
            except Exception as exc:      # noqa: BLE001 —— 一支失敗不影響其他支
                rejected.append(f"{settings.camera_id}: {exc}")
                log.error("[%s] 套用設定失敗：%s", settings.camera_id, exc)
                continue
            applied.append(settings.camera_id)

        log.info("套用攝影機設定：成功 %s／未知 %s／拒絕 %s",
                 applied or "無", unknown or "無", rejected or "無")
        return lpss_pb2.ApplySettingsReply(
            applied=applied, unknown=unknown, rejected=rejected)

