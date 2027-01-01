"""關注區域（ROI）。

道路旁停放的車量得準、映射得準，但**不該管** ——
它們會佔用 track、參與跨機關聯、吃掉 OCR 算力，並讓關聯候選變多而更常
落入「模稜兩可」被拒絕。

測試重點不是「幾何算得對」，而是**設定出錯時不能安靜地漏車**：
沒設定就全部保留、設定無效就跳過該支、被排除的數量必須看得到。
"""

import pytest

from region import RegionError, RegionOfInterest

# 畫面左半邊的矩形。右半邊當作「停車場」。
LEFT_HALF = [(0, 0), (960, 0), (960, 1080), (0, 1080)]


def region(polygon=None, **kwargs):
    return RegionOfInterest("A1", polygon or LEFT_HALF, **kwargs)


class TestContainment:
    def test_point_inside(self):
        assert region().contains((500.0, 500.0)) is True

    def test_point_outside(self):
        assert region().contains((1500.0, 500.0)) is False

    def test_boundary_counts_as_inside(self):
        """邊界視為在內 —— 邊界上的車忽進忽出比多收一台更糟。"""
        assert region().contains((960.0, 500.0)) is True
        assert region().contains((0.0, 0.0)) is True

    def test_concave_polygon(self):
        """L 形：凹多邊形要正確，道路很少是凸的。"""
        shape = [(0, 0), (1000, 0), (1000, 400), (400, 400), (400, 1000), (0, 1000)]
        roi = RegionOfInterest("A1", shape)
        assert roi.contains((200.0, 200.0)) is True     # L 的內側
        assert roi.contains((700.0, 700.0)) is False    # L 的缺口
        assert roi.contains((700.0, 200.0)) is True

    def test_rejects_polygon_with_too_few_points(self):
        with pytest.raises(RegionError):
            RegionOfInterest("A1", [(0, 0), (10, 10)])


class TestResolutionScaling:
    """實際影像解析度與設定基準不同時必須換算 —— 不換算會靜默偏移。"""

    def test_half_resolution(self):
        roi = region(resolution=(1920, 1080))
        # 960x540 影像上的 x=480 等於基準的 x=960，剛好在界上
        assert roi.contains((470.0, 270.0), resolution=(960, 540)) is True
        assert roi.contains((490.0, 270.0), resolution=(960, 540)) is False


class TestWorkerIntegration:
    """濾在 worker 而不是融合層：區域外的車不該佔 track、不該吃 OCR。"""

    @staticmethod
    def _worker(region_arg):
        import numpy as np

        from edge.worker import CameraWorker

        vehicles = [
            {"track_id": 1, "box": [400, 400, 600, 600], "class_id": 2},   # 著地點 x=500
            {"track_id": 2, "box": [1400, 400, 1600, 600], "class_id": 2},  # x=1500
        ]
        worker = CameraWorker("A1", lambda frame: vehicles, region=region_arg)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return worker, worker.process(frame, 1000)

    def test_filters_vehicles_outside_region(self):
        worker, observations = self._worker(region())
        assert [o.local_track_id for o in observations] == [1]
        assert worker.stats["outside_roi"] == 1

    def test_without_region_everything_is_kept(self):
        """**沒設定時全部保留，不是全部丟棄。**"""
        worker, observations = self._worker(None)
        assert len(observations) == 2
        assert worker.stats["outside_roi"] == 0


class TestSettingsFromGrpc:
    """業務層推來的設定。

    ROI 是**業務意圖**，鏡頭一調就要重畫，必須由管理者在管理端自己完成 ——
    做成開發者機器上的離線工具是錯的。設定的單一真相是攝影機主檔，
    這裡只負責把推來的值轉成可用的區域。
    """

    @staticmethod
    def _settings(points, width=1920, height=1080, reads_plates=True):
        from rpc import lpss_pb2
        return lpss_pb2.CameraSettings(
            camera_id="A1", reads_plates=reads_plates,
            region=[lpss_pb2.ImagePoint(x=x, y=y) for x, y in points],
            region_width=width, region_height=height)

    def test_builds_region_from_points(self):
        from region import from_settings
        region = from_settings("A1", self._settings(LEFT_HALF))
        assert region.contains((500.0, 500.0)) is True
        assert region.contains((1500.0, 500.0)) is False

    def test_empty_points_means_clear_not_exclude_all(self):
        """**空的頂點是「不過濾」，不是「全部排除」。**

        回 False 而不是 None，讓呼叫端分得出「沒有指定」與「明確清除」——
        混在一起會讓清除變成無聲的漏車，症狀與正常狀態相同。
        """
        from region import from_settings
        assert from_settings("A1", self._settings([])) is False

    def test_too_few_points_is_rejected(self):
        from region import RegionError, from_settings
        with pytest.raises(RegionError):
            from_settings("A1", self._settings([(0, 0), (10, 10)]))

    def test_resolution_travels_with_the_points(self):
        """頂點是在哪個解析度上畫的必須跟著走，否則會靜默偏移。"""
        from region import from_settings
        region = from_settings(
            "A1", self._settings([(0, 0), (480, 0), (480, 540), (0, 540)],
                                 width=960, height=540))
        # 960x540 上的 x<480 等於 1920x1080 上的 x<960
        assert region.contains((940.0, 500.0), resolution=(1920, 1080)) is True
        assert region.contains((980.0, 500.0), resolution=(1920, 1080)) is False


class TestRuntimeSettings:
    """執行期換設定：管理者改完要立刻生效，不必重啟。

    重啟會中斷所有攝影機的追蹤狀態，為了改一個區域付這個代價不合理。
    """

    @staticmethod
    def _worker():
        from edge.worker import CameraWorker
        vehicles = [
            {"track_id": 1, "box": [400, 400, 600, 600], "class_id": 2},
            {"track_id": 2, "box": [1400, 400, 1600, 600], "class_id": 2},
        ]
        return CameraWorker("A1", lambda frame: vehicles,
                            detect_plates=lambda crop: [],
                            ocr=object())

    @staticmethod
    def _frame():
        import numpy as np
        return np.zeros((1080, 1920, 3), dtype=np.uint8)

    def test_region_applies_without_restart(self):
        worker = self._worker()
        assert len(worker.process(self._frame(), 1000)) == 2
        worker.apply_settings(region=region())
        assert len(worker.process(self._frame(), 2000)) == 1

    def test_region_can_be_cleared(self):
        worker = self._worker()
        worker.apply_settings(region=region())
        assert len(worker.process(self._frame(), 1000)) == 1
        worker.apply_settings(region=False)      # False = 明確清除
        assert len(worker.process(self._frame(), 2000)) == 2

    def test_none_region_means_unchanged_not_cleared(self):
        """**None 是「不變更」不是「清除」。**

        混在一起會讓只想改讀牌開關的推播意外清掉區域，而清掉的症狀
        （全部保留）與正常狀態相同，發現不了。
        """
        worker = self._worker()
        worker.apply_settings(region=region())
        worker.apply_settings(reads_plates=False)   # 沒有指定 region
        assert len(worker.process(self._frame(), 2000)) == 1

    def test_plate_reading_can_be_toggled_and_restored(self):
        worker = self._worker()
        assert worker.reads_plates is True
        worker.apply_settings(reads_plates=False)
        assert worker.reads_plates is False
        worker.apply_settings(reads_plates=True)
        assert worker.reads_plates is True

    def test_in_region_does_not_count_as_excluded(self):
        """疊圖用的檢查不可累計 outside_roi。

        同一台車每幀都會問一次，計進統計會讓那個數字變成「幀數」而不是
        「被排除的觀測數」，HUD 上就再也讀不出實際有幾台車被擋掉。
        """
        worker = self._worker()
        worker.apply_settings(region=region())
        for _ in range(5):
            worker.in_region((1500.0, 500.0), (1920, 1080))
        assert worker.stats["outside_roi"] == 0

    def test_in_region_without_region_is_always_true(self):
        worker = self._worker()
        assert worker.in_region((1500.0, 500.0), (1920, 1080)) is True


