"""關注區域（ROI）：這支攝影機**該不該管**畫面上的這個位置。

這是**業務意圖**，不是幾何能力。例如道路旁停放的車：看得清楚、
也讀得到牌，但不需要管，卻會佔用 track、產生候選、吃掉 OCR 算力。

**判定點是車輛與地面的接觸點（bbox 底邊中點，見 ``bbox_ground_anchor``）**。
用 bbox 中心會隨車高浮動，大車在區域邊界會忽進忽出。

**畫錯區域會安靜地漏車。** 這與本專案一路踩到的故障同一類，因此：

* 沒有設定區域時一律**全部保留**，不是全部丟棄
* 被排除的數量要看得到（`CameraWorker.stats["outside_roi"]`，會上 HUD）
* 區域頂點少於 3 個視為無效並記錄，不是默默當成空區域

多邊形頂點以**基準解析度下的像素**表示，並連同「在哪個解析度畫的」一起存 ——
換攝影機解析度而沒換算會靜默偏移。
"""

import logging

log = logging.getLogger(__name__)


def bbox_ground_anchor(box):
    """回傳 bbox 與地面的接觸點：底邊中點。

    不用 bbox 中心 —— 中心會隨車輛高度浮動，車越大偏得越多。
    """
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, float(y2))


class RegionError(Exception):
    """區域設定無效。"""


class RegionOfInterest:
    """單支攝影機的關注區域。

    :param camera_id: 攝影機代號，只用於記錄。
    :param polygon: ``[(x, y), ...]`` 至少三點，順時針逆時針皆可。
    :param resolution: 頂點所在的解析度。實際影像不同時等比換算 ——
        不換算會靜默偏移，而那種錯誤在畫面上看不出來。
    """

    def __init__(self, camera_id, polygon, resolution=(1920, 1080)):
        points = [(float(p[0]), float(p[1])) for p in (polygon or [])
                  if p is not None and len(p) >= 2]
        if len(points) < 3:
            raise RegionError(
                f"[{camera_id}] 區域至少需要 3 個頂點，收到 {len(points)} 個")

        self.camera_id = camera_id
        self.polygon = points
        self.width = float(resolution[0])
        self.height = float(resolution[1])

    def __repr__(self):
        return (f"RegionOfInterest({self.camera_id}, {len(self.polygon)} 點, "
                f"{self.width:.0f}x{self.height:.0f})")

    def contains(self, point, resolution=None):
        """點是否落在區域內（含邊界）。

        射線法：從該點往 +X 射一條線，數穿過幾條邊。奇數即在內部。
        """
        x, y = self._to_reference(point, resolution)
        inside = False
        count = len(self.polygon)
        for i in range(count):
            x1, y1 = self.polygon[i]
            x2, y2 = self.polygon[(i + 1) % count]
            # 邊上的點視為在內 —— 邊界車輛忽進忽出比多收一台更糟
            if self._on_segment(x, y, x1, y1, x2, y2):
                return True
            if (y1 > y) != (y2 > y):
                # 邊與水平射線相交的 x 位置
                crossing = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                if crossing > x:
                    inside = not inside
        return inside

    @staticmethod
    def _on_segment(x, y, x1, y1, x2, y2, tolerance=1e-9):
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if abs(cross) > tolerance:
            return False
        return (min(x1, x2) - tolerance <= x <= max(x1, x2) + tolerance
                and min(y1, y2) - tolerance <= y <= max(y1, y2) + tolerance)

    def _to_reference(self, point, resolution):
        if resolution is None:
            return float(point[0]), float(point[1])
        return (float(point[0]) * self.width / float(resolution[0]),
                float(point[1]) * self.height / float(resolution[1]))


def from_settings(camera_id, settings):
    """從 gRPC 推來的 ``CameraSettings`` 建區域。

    :returns: :class:`RegionOfInterest`，或 ``False`` 表示「清除區域」。

    **空的頂點清單代表不過濾，不是排除全部。** 回 ``False`` 而不是 ``None``，
    是為了讓呼叫端分得出「沒有指定」與「明確清除」—— 混在一起會讓清除變成
    無聲的漏車（症狀與正常狀態相同）。
    """
    points = [(p.x, p.y) for p in settings.region]
    if not points:
        return False
    width = settings.region_width or 1920
    height = settings.region_height or 1080
    return RegionOfInterest(camera_id, points, (width, height))
