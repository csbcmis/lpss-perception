"""內部型別 → proto 訊息的轉換。

這層最容易安靜出錯：內部欄位名與 proto 欄位名不一致，寫錯不會有型別錯誤，
只會讓欄位變成預設值 —— C# 端收到的就是 0 或空字串，而且從 log 完全看不出來。

地面座標於 2026-08-20 移除，`to_ground_track` 與相關測試一併刪除。
`SubscribeGroundTracks` / `GetActiveTracks` 現在明確回 UNIMPLEMENTED，
測試守的是「不可以安靜回空資料」這件事。
"""

import time

import pytest

from edge.worker import VehicleObservation
from rpc import lpss_pb2
from rpc.service import (
    PerceptionService,
    to_plate_read,
)


def observation(**kw):
    o = VehicleObservation(
        camera_id=kw.get("camera_id", "A1"),
        local_track_id=kw.get("local_track_id", 3),
        vehicle_class=2, box=kw.get("box", (10, 20, 110, 70)),
        timestamp_ms=kw.get("timestamp_ms", 1500))
    o.plate = kw.get("plate", "ABC1234")
    o.plate_confidence = kw.get("plate_confidence", 0.88)
    o.char_height_px = kw.get("char_height_px", 25.2)
    o.frame_raw_text = kw.get("frame_raw_text", "ABC-1234")
    o.format_ok = kw.get("format_ok", True)
    o.agreement = kw.get("agreement", 1.0)
    o.sample_count = kw.get("sample_count", 5)
    o.plate_box = kw.get("plate_box", (40, 50, 90, 68))
    return o


class TestPlateReadConversion:
    def test_box_split_into_four_fields(self):
        m = to_plate_read(observation(box=(10, 20, 110, 70)))
        assert (m.box_x1, m.box_y1, m.box_x2, m.box_y2) == (10, 20, 110, 70)

    def test_plate_box_split_into_four_fields(self):
        """牌面座標要獨立於車輛框送出 —— 業務層靠它在全景圖上指出是哪一面牌。"""
        m = to_plate_read(observation(plate_box=(40, 50, 90, 68)))
        assert (m.plate_box_x1, m.plate_box_y1,
                m.plate_box_x2, m.plate_box_y2) == (40, 50, 90, 68)

    def test_evidence_boxes_override_current_frame_boxes(self):
        """有投票結果時，框送**最佳樣本幀**的 —— 與 plate_crop／snapshot_ref
        同一幀。業務層把框疊在 GetSnapshot 的全景上，框與圖不同幀會指錯位置。"""
        o = observation(box=(10, 20, 110, 70), plate_box=(40, 50, 90, 68))
        o.evidence_vehicle_box = (5, 6, 105, 66)
        o.evidence_plate_box = (30, 40, 80, 58)
        m = to_plate_read(o)
        assert (m.box_x1, m.box_y1, m.box_x2, m.box_y2) == (5, 6, 105, 66)
        assert (m.plate_box_x1, m.plate_box_y1,
                m.plate_box_x2, m.plate_box_y2) == (30, 40, 80, 58)

    def test_plate_box_none_becomes_zeros(self):
        """proto3 的 int32 沒有「未設定」。沒偵測到牌就四個 0，
        而合法的框不可能是 0,0,0,0 —— 業務層據此判斷「沒有牌面座標」。"""
        m = to_plate_read(observation(plate_box=None))
        assert (m.plate_box_x1, m.plate_box_y1,
                m.plate_box_x2, m.plate_box_y2) == (0, 0, 0, 0)

    def test_core_fields(self):
        m = to_plate_read(observation(), global_track_id=9)
        assert m.camera_id == "A1"
        assert m.local_track_id == 3
        assert m.global_track_id == 9
        assert m.plate == "ABC1234"
        assert m.confidence == pytest.approx(0.88)
        assert m.char_height_px == pytest.approx(25.2)

    def test_negative_local_track_id_clamped(self):
        """proto 的 local_track_id 是 uint64，負值會讓序列化爆炸。
        追蹤器在還沒指派 ID 時會給 -1。"""
        m = to_plate_read(observation(local_track_id=-1))
        assert m.local_track_id == 0

    def test_crop_bytes_carried(self):
        m = to_plate_read(observation(), crop_jpeg=b"\xff\xd8jpeg")
        assert m.plate_crop_jpeg == b"\xff\xd8jpeg"

    def test_vehicle_crop_bytes_carried(self):
        """ReID 資料收集：車輛全身裁切要跟事件一起送，漏接欄位不會有
        型別錯誤，只會讓 C# 永遠收到空 bytes。"""
        m = to_plate_read(observation(), vehicle_crop_jpeg=b"\xff\xd8veh")
        assert m.vehicle_crop_jpeg == b"\xff\xd8veh"

    def test_vehicle_class_name_carried(self):
        """車種送名稱不送代號，與 log 用同一組字（VEHICLE_CLASS_NAMES
        全系統唯一一份）—— 業務層存起來才對得回現場 log。"""
        m = to_plate_read(observation())
        assert m.vehicle_class == "汽車"

    def test_raw_text_carried(self):
        """未正規化的原始輸出。少了它，事後無法分辨是 OCR 讀錯字
        還是正規化規則有問題。"""
        m = to_plate_read(observation(frame_raw_text="ＡBC-l234"))
        assert m.raw_text == "ＡBC-l234"

    def test_format_ok_comes_from_observation_not_truthiness(self):
        """format_ok 必須反映真正的格式判定。曾經寫成 bool(plate)，
        任何非空字串都變 true，C# 端會信任一堆亂碼。"""
        m = to_plate_read(observation(plate="ABCDEFGH", format_ok=False))
        assert m.plate == "ABCDEFGH"
        assert m.format_ok is False

    def test_snapshot_ref_carried(self):
        m = to_plate_read(observation(), snapshot_ref="A1-1500-3")
        assert m.snapshot_ref == "A1-1500-3"

    def test_vote_statistics_carried(self):
        """投票統計是業務層信心閘門的依據，不能漏。

        實測同一台車 3 秒內讀出 AB123 → AB1234 → AXB123 → AXB12（車牌為示意），
        agreement 只有 0.38。少了這兩欄，業務層只看得到最後那個字串，
        分不出「讀得很穩」與「每幀都在跳」。
        """
        m = to_plate_read(observation(agreement=0.38, sample_count=8))
        assert m.agreement == pytest.approx(0.38)
        assert m.sample_count == 8


class TestRemovedGroundTrackRpcs:
    """地面座標移除後，這兩個 rpc 必須**明確拒絕**，不可以回空資料。

    回一條永遠沒有資料的串流或一個空清單，客戶端會一直等而看不出原因 ——
    那正是這個專案一路在避免的安靜故障。
    """

    def test_get_active_tracks_aborts(self):
        svc = PerceptionService()
        calls = []
        ctx = type("Ctx", (), {"abort": lambda self, code, msg: calls.append(code)})()
        svc.GetActiveTracks(None, ctx)
        assert calls and calls[0].name == "UNIMPLEMENTED"

    def test_subscribe_ground_tracks_aborts(self):
        svc = PerceptionService()
        calls = []
        ctx = type("Ctx", (), {"abort": lambda self, code, msg: calls.append(code)})()
        req = lpss_pb2.SubscribeRequest()
        svc.SubscribeGroundTracks(req, ctx)
        assert calls and calls[0].name == "UNIMPLEMENTED"


class TestServiceState:
    def test_snapshot_roundtrip(self):
        svc = PerceptionService()
        svc.store_snapshot("ref1", b"\xff\xd8data", "A1", 1234)
        reply = svc.GetSnapshot(lpss_pb2.SnapshotRequest(snapshot_ref="ref1"), None)
        assert reply.found is True
        assert reply.jpeg == b"\xff\xd8data"
        assert reply.camera_id == "A1"

    def test_missing_snapshot_reports_not_found(self):
        svc = PerceptionService()
        reply = svc.GetSnapshot(lpss_pb2.SnapshotRequest(snapshot_ref="nope"), None)
        assert reply.found is False

    def test_snapshot_cache_bounded(self):
        """快照只在警報當下有價值，過期的不保留，否則記憶體會持續成長。"""
        svc = PerceptionService(snapshot_cache_size=3)
        for i in range(6):
            svc.store_snapshot(f"r{i}", b"x", "A1", i)
        assert svc.GetSnapshot(lpss_pb2.SnapshotRequest(snapshot_ref="r0"), None).found is False
        assert svc.GetSnapshot(lpss_pb2.SnapshotRequest(snapshot_ref="r5"), None).found is True

    def test_health_reports_cameras(self):
        svc = PerceptionService()
        svc.update_health("A1", connected=True, fps=14.2, calibrated=False)
        reply = svc.GetHealth(None, None)
        assert len(reply.cameras) == 1
        assert reply.cameras[0].camera_id == "A1"
        assert reply.cameras[0].fps == pytest.approx(14.2)

    def test_health_includes_server_time(self):
        """客戶端要靠這個偵測時鐘偏移 —— 節點時鐘可能不同步。"""
        svc = PerceptionService()
        assert svc.GetHealth(None, None).server_time_ms > 0

    def test_engine_names_reported(self):
        svc = PerceptionService()
        svc.set_engine_names("yolo26s", "paddleocr-onnx")
        reply = svc.GetHealth(None, None)
        assert reply.model_name == "yolo26s"
        assert reply.alpr_name == "paddleocr-onnx"


class TestTrafficStats:
    """軌跡普查串流（SubscribeTrafficStats，2026-08-25 加）。

    這是「偵測到幾台車、不需讀到牌」的唯一資料通道 —— 讀牌事件只涵蓋
    讀得出車牌的車次，兩者的差就是「看得到車、讀不到牌」的缺口。
    數字必須與 log 的車種普查同一份（同一個 tally），報表對不上 log
    會查不出哪邊才是真的。
    """

    def test_traffic_stat_carries_tally(self):
        svc = PerceptionService()
        received = []

        def consume():
            req = lpss_pb2.SubscribeRequest()
            ctx = type("Ctx", (), {"add_callback": lambda self, cb: None})()
            for stat in svc.SubscribeTrafficStats(req, ctx):
                received.append(stat)
                break

        import threading
        t = threading.Thread(target=consume)
        t.start()
        time.sleep(0.1)   # 等訂閱建立，避免發布先於訂閱而被丟棄
        # COCO class id：2 汽車、3 機車
        svc.publish_traffic("C5", window_start_ms=1723600000000,
                            window_seconds=60, tally={2: 7, 3: 4})
        t.join(timeout=2)

        assert len(received) == 1
        stat = received[0]
        assert stat.camera_id == "C5"
        assert stat.window_start_ms == 1723600000000
        assert stat.total_tracks == 11
        counts = {c.vehicle_class: c.tracks for c in stat.classes}
        # 車種名必須與 log 同一組字（VEHICLE_CLASS_NAMES），報表才對得回 log
        assert counts == {"汽車": 7, "機車": 4}

    def test_camera_filter_applies(self):
        svc = PerceptionService()
        received = []

        def consume():
            req = lpss_pb2.SubscribeRequest(camera_ids=["A1"])
            ctx = type("Ctx", (), {"add_callback": lambda self, cb: None})()
            for stat in svc.SubscribeTrafficStats(req, ctx):
                received.append(stat)
                break

        import threading
        t = threading.Thread(target=consume)
        t.start()
        time.sleep(0.1)
        svc.publish_traffic("C5", 0, 60, {2: 1})   # 不在訂閱清單，應被濾掉
        svc.publish_traffic("A1", 0, 60, {2: 2})
        t.join(timeout=2)

        assert len(received) == 1
        assert received[0].camera_id == "A1"
