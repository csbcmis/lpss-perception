"""讀牌觸發條件與車牌候選的幾何過濾。

兩層職責不同：

  ReadGate            這台車值不值得花一次推論。純粹省算力，因此刻意寬鬆 ——
                      漏掉真車牌的代價遠高於多跑一次推論。
  is_plausible_plate  這個候選框像不像車牌。準確率靠這裡。

車身朝向也會影響讀牌，尺寸條件過窄容易漏檢。回歸案例見 tests/test_gating.py。
"""

import logging
from dataclasses import dataclass

log = logging.getLogger(__name__)

# 以車輛高度佔畫面的比例，排除過小或過近的車輛。
MIN_HEIGHT_RATIO = 0.09
MAX_HEIGHT_RATIO = 0.45

# 車牌長寬比。汽車牌 380x160mm = 2.4、機車牌 210x150mm = 1.4，
# 斜角俯視會讓兩個方向都被壓縮，故放寬到 1.15–2.8。
# 長寬比下限也能排除部分直排文字。
MIN_ASPECT = 1.15
MAX_ASPECT = 2.8

# 機車的車牌相對車身較大，面積比例上限需保留餘裕。
MAX_AREA_RATIO = 0.15

# 車牌在保險桿或車尾下緣。不用 0.5（正中間）是因為機車的牌位置偏高。
MIN_VERTICAL_POSITION = 0.30


@dataclass(frozen=True)
class Decision:
    """判定結果。reason 會進 log，被拒時必須說得出實際數值。"""

    ok: bool
    reason: str


def box_size(box):
    """回傳 (寬, 高)。"""
    x1, y1, x2, y2 = box
    return x2 - x1, y2 - y1


def box_centre(box):
    """回傳中心座標 (cx, cy)。"""
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def plate_aspect_ratio(box):
    """寬高比。高度為 0 時回 0.0，不拋例外。"""
    w, h = box_size(box)
    return w / h if h > 0 else 0.0


class ReadGate:
    """依車輛在畫面中的相對高度決定是否嘗試讀牌。

    用相對比例而非絕對像素，換攝影機或解析度時不必重新調參。
    """

    def __init__(self, min_h_ratio=MIN_HEIGHT_RATIO, max_h_ratio=MAX_HEIGHT_RATIO):
        self._min = min_h_ratio
        self._max = max_h_ratio

    def evaluate(self, vehicle_box, frame_height):
        """判斷這台車是否值得送進車牌偵測。"""
        if frame_height <= 0:
            return Decision(False, f"畫面高度無效（{frame_height}）")

        _, h = box_size(vehicle_box)
        if h <= 0:
            return Decision(False, f"車輛框高度無效（{h}）")

        ratio = h / frame_height
        if ratio < self._min:
            return Decision(False, (
                f"車輛過小（高 {h} px、佔畫面 {ratio:.1%}，"
                f"下限 {self._min:.1%}）：裁切後看不清，易產生誤檢"))
        if ratio > self._max:
            return Decision(False, (
                f"車輛過大（高 {h} px、佔畫面 {ratio:.1%}，"
                f"上限 {self._max:.1%}）：近距離為側面視角，車牌不可見"))

        return Decision(True, f"高 {h} px、佔畫面 {ratio:.1%}")


def is_plausible_plate(plate_box, vehicle_box,
                       min_aspect=MIN_ASPECT, max_aspect=MAX_ASPECT,
                       max_area_ratio=MAX_AREA_RATIO,
                       min_vertical=MIN_VERTICAL_POSITION):
    """判斷候選框在幾何上是否可能是車牌。

    純幾何、不看影像內容，因此便宜且不受樣本量限制。檢查順序是先確認
    候選與車輛的關係，再看候選本身的形狀與大小。
    """
    pw, ph = box_size(plate_box)
    vw, vh = box_size(vehicle_box)

    if pw <= 0 or ph <= 0:
        return Decision(False, f"車牌框無效（{pw}x{ph}）")
    if vw <= 0 or vh <= 0:
        return Decision(False, f"車輛框無效（{vw}x{vh}）")

    # 中心必須落在車輛框內。裁切帶 padding 時邊緣略微超出可接受，
    # 但中心跑到車外就不是這台車的牌。
    pcx, pcy = box_centre(plate_box)
    vx1, vy1, vx2, vy2 = vehicle_box
    if not (vx1 <= pcx <= vx2 and vy1 <= pcy <= vy2):
        return Decision(False, (
            f"中心 ({pcx:.0f},{pcy:.0f}) 落在車輛框外 "
            f"({vx1},{vy1})-({vx2},{vy2})"))

    aspect = plate_aspect_ratio(plate_box)
    if not (min_aspect <= aspect <= max_aspect):
        return Decision(False, (
            f"長寬比 {aspect:.2f} 不在 {min_aspect}–{max_aspect}"
            f"（框 {pw}x{ph}）"))

    area_ratio = (pw * ph) / float(vw * vh)
    if area_ratio > max_area_ratio:
        return Decision(False, (
            f"面積佔車輛 {area_ratio:.1%}，超過上限 {max_area_ratio:.0%}"
            f"（框 {pw}x{ph} vs 車輛 {vw}x{vh}）"))

    vertical = (pcy - vy1) / float(vh)
    if vertical < min_vertical:
        return Decision(False, (
            f"位置過高（車輛高度的 {vertical:.0%} 處，下限 {min_vertical:.0%}）："
            f"車牌在保險桿或車尾下緣"))

    return Decision(True, (
        f"長寬比 {aspect:.2f}、面積佔比 {area_ratio:.1%}、"
        f"垂直位置 {vertical:.0%}"))
