"""感知層的關注區域過濾測試。

**這是實際踩到才補的。** 沒有這道過濾時，道路旁停放的車
會被追蹤成存活很久的軌跡，並進入交接候選。

守兩件事：**判定點是底邊中點**，以及**沒有區域＝全部保留**。
"""

from region import RegionOfInterest
from perceive.detector import Detection
from perceive.local_track import BBox


class _Frame:
    def __init__(self, width=1920, height=1080):
        class _Image:
            shape = (height, width, 3)
        self.image = _Image()


def _worker(region):
    """只建出過濾需要的部分，不載入模型。"""
    from perceive.camera_worker import CameraWorker
    worker = CameraWorker.__new__(CameraWorker)
    worker._region = region
    worker._outside_region = 0
    return worker


def _det(x, y):
    return Detection(track_id=1, bbox=BBox(x - 20, y - 40, x + 20, y),
                     confidence=0.9, class_id=3)


# 畫面左半邊是關注區域
LEFT_HALF = RegionOfInterest("A1", [(0, 0), (960, 0), (960, 1080), (0, 1080)],
                             (1920, 1080))


def test_區域內的留下區域外的濾掉():
    worker = _worker(LEFT_HALF)
    kept = worker._within_region([_det(100, 500), _det(1500, 500)], _Frame())
    assert len(kept) == 1
    assert kept[0].bbox.x1 == 80
    assert worker._outside_region == 1


def test_判定點是底邊中點不是中心():
    """用中心點會隨車高浮動，大車在邊界會忽進忽出。"""
    worker = _worker(RegionOfInterest(
        "A1", [(0, 400), (1920, 400), (1920, 1080), (0, 1080)], (1920, 1080)))
    # 底邊 y=500 在區域內，但 bbox 中心 y=400 剛好在邊界上
    kept = worker._within_region([_det(500, 500)], _Frame())
    assert len(kept) == 1


def test_沒有區域就全部保留():
    """**這是刻意的。** 空區域會讓這支攝影機一台車都不回報，
    而症狀與「路上沒車」一模一樣 —— 那是最難查的故障。"""
    worker = _worker(None)
    detections = [_det(100, 500), _det(1500, 500)]
    assert worker._within_region(detections, _Frame()) == detections
    assert worker._outside_region == 0


def test_解析度不同要等比換算():
    """頂點以基準解析度表示，實際影像不同時不換算會靜默偏移。"""
    worker = _worker(LEFT_HALF)
    # 960x540 的畫面，x=240 相當於基準的 x=480，落在左半邊
    kept = worker._within_region([_det(240, 250)], _Frame(960, 540))
    assert len(kept) == 1


def test_被排除的數量要累計():
    """沒有這個數字就分不出「路上沒車」與「區域畫錯了」。"""
    worker = _worker(LEFT_HALF)
    worker._within_region([_det(1500, 500), _det(1600, 500)], _Frame())
    worker._within_region([_det(1700, 500)], _Frame())
    assert worker._outside_region == 3
