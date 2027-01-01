"""讀牌觸發條件與車牌候選的幾何過濾。

兩件不同的事：
  ReadGate          這台車值不值得花一次推論 —— 純粹省算力，寧鬆不緊
  is_plausible_plate  這個候選框像不像車牌 —— 擋誤檢，這裡才是準確率的關鍵

車身方向也會影響辨識，因此 ReadGate 採用較寬鬆的高度範圍。
"""

import pytest

from alpr.gating import (
    Decision,
    ReadGate,
    is_plausible_plate,
    plate_aspect_ratio,
)

FRAME_H = 1080


def box(x1, y1, x2, y2):
    return (x1, y1, x2, y2)


def vehicle(h, w=None, top=200):
    """建立高度為 h 的車輛框，預設長寬比為 1.4。"""
    w = w if w is not None else int(h * 1.4)
    return box(500, top, 500 + w, top + h)


class TestPlateAspectRatio:
    """長寬比是擋掉車身文字塊最有效的單一規則。"""

    def test_car_plate(self):
        """汽車牌 380x160mm = 2.4。"""
        assert plate_aspect_ratio(box(0, 0, 48, 20)) == pytest.approx(2.4)

    def test_motorcycle_plate(self):
        """機車牌 210x150mm = 1.4。"""
        assert plate_aspect_ratio(box(0, 0, 42, 30)) == pytest.approx(1.4)

    def test_zero_height_returns_zero(self):
        """退化的框不可造成除以零。"""
        assert plate_aspect_ratio(box(10, 10, 50, 10)) == 0.0


class TestReadGate:
    """尺寸閘門。只排除明顯無意義的，不做精細判斷。"""

    def setup_method(self):
        self.gate = ReadGate()

    def test_accepts_measured_successes(self):
        """四種有效高度都必須通過。"""
        for h in (111, 163, 195, 411):
            d = self.gate.evaluate(vehicle(h), FRAME_H)
            assert d.ok is True, f"高度 {h} 應通過但被拒：{d.reason}"

    def test_rejects_too_small(self):
        """67 px 那個案例產生了誤檢 —— 太小的裁切內容根本看不清。"""
        d = self.gate.evaluate(vehicle(67), FRAME_H)
        assert d.ok is False
        assert "小" in d.reason

    def test_rejects_too_large(self):
        """排除超過高度上限的車輛。"""
        for h in (560, 625, 697):
            d = self.gate.evaluate(vehicle(h), FRAME_H)
            assert d.ok is False, f"高度 {h} 應被拒"
            assert "大" in d.reason or "側" in d.reason

    def test_reason_is_informative(self):
        """reason 會進 log，必須說得出被拒的實際數值。"""
        d = self.gate.evaluate(vehicle(30), FRAME_H)
        assert d.ok is False
        assert any(c.isdigit() for c in d.reason)

    def test_uses_ratio_not_absolute_pixels(self):
        """改用相對畫面比例，換解析度不必重新調參。"""
        g = ReadGate()
        assert g.evaluate(vehicle(163), 1080).ok is True
        assert g.evaluate(vehicle(109), 720).ok is True     # 720p 的等比高度
        assert g.evaluate(vehicle(326), 2160).ok is True    # 4K 的等比高度

    def test_boundaries(self):
        """用能整除 1080 的比例，避免換算舍入讓邊界值本身落在界外。"""
        g = ReadGate(min_h_ratio=0.10, max_h_ratio=0.40)
        assert g.evaluate(vehicle(108), FRAME_H).ok is True      # 108/1080 = 0.10
        assert g.evaluate(vehicle(107), FRAME_H).ok is False
        assert g.evaluate(vehicle(432), FRAME_H).ok is True      # 432/1080 = 0.40
        assert g.evaluate(vehicle(433), FRAME_H).ok is False

    def test_zero_frame_height_rejected(self):
        """畫面高度為 0 表示上游有問題，不可拋例外。"""
        d = self.gate.evaluate(vehicle(163), 0)
        assert d.ok is False

    def test_degenerate_vehicle_box_rejected(self):
        d = self.gate.evaluate(box(500, 200, 500, 200), FRAME_H)
        assert d.ok is False


class TestIsPlausiblePlate:
    """幾何過濾。準確率靠這裡，因此規則要能解釋為什麼拒絕。"""

    VEH = vehicle(200)      # (500,200)-(780,400)，寬 280 高 200

    def _plate_at(self, cx_ratio, cy_ratio, w, h):
        """在車輛框內的相對位置放一個車牌框。"""
        x1, y1, x2, y2 = self.VEH
        cx = x1 + (x2 - x1) * cx_ratio
        cy = y1 + (y2 - y1) * cy_ratio
        return box(int(cx - w/2), int(cy - h/2), int(cx + w/2), int(cy + h/2))

    def test_accepts_typical_car_plate(self):
        p = self._plate_at(0.5, 0.8, 46, 21)
        assert is_plausible_plate(p, self.VEH).ok is True

    def test_accepts_typical_motorcycle_plate(self):
        p = self._plate_at(0.5, 0.75, 42, 30)
        assert is_plausible_plate(p, self.VEH).ok is True

    def test_rejects_upright_text_block(self):
        """排除長寬比過小的直排文字。"""
        p = self._plate_at(0.5, 0.6, 73, 104)
        d = is_plausible_plate(p, self.VEH)
        assert d.ok is False
        assert "長寬比" in d.reason

    def test_rejects_too_wide(self):
        """整條車身側面被框起來時長寬比會過大。"""
        p = self._plate_at(0.5, 0.8, 200, 20)
        d = is_plausible_plate(p, self.VEH)
        assert d.ok is False
        assert "長寬比" in d.reason

    def test_rejects_oversized_area(self):
        """排除佔車身面積過大的候選框。"""
        p = self._plate_at(0.5, 0.5, 230, 135)
        d = is_plausible_plate(p, self.VEH)
        assert d.ok is False
        assert "面積" in d.reason

    def test_rejects_plate_in_upper_half(self):
        """車牌在保險桿或車尾下緣，不會出現在車頂或擋風玻璃位置。"""
        p = self._plate_at(0.5, 0.1, 46, 21)
        d = is_plausible_plate(p, self.VEH)
        assert d.ok is False
        assert "位置" in d.reason

    def test_accepts_plate_slightly_above_middle(self):
        """機車的牌較高，門檻不可設在正中間。"""
        p = self._plate_at(0.5, 0.45, 42, 30)
        assert is_plausible_plate(p, self.VEH).ok is True

    def test_rejects_centre_outside_vehicle(self):
        """裁切有 padding，框稍微超出可接受，但中心跑到車外就不合理。"""
        p = box(200, 800, 246, 821)
        d = is_plausible_plate(p, self.VEH)
        assert d.ok is False
        assert "車輛" in d.reason

    def test_degenerate_boxes_rejected(self):
        assert is_plausible_plate(box(0, 0, 0, 0), self.VEH).ok is False
        assert is_plausible_plate(self._plate_at(0.5, 0.8, 46, 21),
                                  box(0, 0, 0, 0)).ok is False

    def test_returns_decision_type(self):
        d = is_plausible_plate(self._plate_at(0.5, 0.8, 46, 21), self.VEH)
        assert isinstance(d, Decision)
        assert isinstance(d.ok, bool)
        assert isinstance(d.reason, str)


class TestMeasuredCasesRegression:
    """車輛框與車牌候選框的幾何回歸案例。

    調參數導致這些案例改變結果時，測試會立刻失敗。
    每筆為 (車輛框高, 裁切寬, 裁切高, 車牌寬, 車牌高, 是否真陽性)。
    車牌為 None 表示該次沒有偵測到任何候選。
    """

    CASES = [
        (111, 164, 121, 31, 15, True),
        (67,  79,  73,  78, 46, False),   # 誤檢：框佔 62% 面積
        (247, 65,  266, None, None, None),
        (195, 301, 213, 46, 21, True),
        (163, 260, 179, 41, 19, True),
        (465, 747, 511, None, None, None),
        (455, 247, 481, None, None, None),
        (411, 672, 451, 46, 36, True),
        (323, 223, 355, None, None, None),
        (697, 633, 755, 73, 104, False),  # 誤檢：車門電話號碼，長寬比 0.70
        (625, 558, 687, None, None, None),
        (560, 825, 616, None, None, None),
    ]

    def test_gate_keeps_all_true_positives(self):
        """四個真陽性都不能被閘門擋掉 —— 漏掉真車牌比多花算力嚴重得多。"""
        gate = ReadGate()
        for bh, cw, ch, pw, ph, tp in self.CASES:
            if tp is not True:
                continue
            d = gate.evaluate(vehicle(bh), FRAME_H)
            assert d.ok is True, f"真陽性 {bh}px 被閘門擋掉：{d.reason}"

    def test_gate_rejects_both_false_positive_sources(self):
        """兩個誤檢案例的車輛尺寸都應該先被閘門排除。"""
        gate = ReadGate()
        for bh in (67, 697):
            assert gate.evaluate(vehicle(bh), FRAME_H).ok is False

    def test_geometry_filter_rejects_false_positives(self):
        """即使閘門放過，幾何過濾仍必須擋下這兩個誤檢 —— 雙重防線。"""
        for bh, cw, ch, pw, ph, tp in self.CASES:
            if tp is not False:
                continue
            veh = box(0, 0, cw, ch)
            cx, cy = cw // 2, int(ch * 0.7)
            plate = box(cx - pw//2, cy - ph//2, cx + pw//2, cy + ph//2)
            d = is_plausible_plate(plate, veh)
            assert d.ok is False, f"誤檢 {pw}x{ph} 未被擋下"

    def test_geometry_filter_keeps_true_positives(self):
        """四個真陽性通過幾何過濾。"""
        for bh, cw, ch, pw, ph, tp in self.CASES:
            if tp is not True:
                continue
            veh = box(0, 0, cw, ch)
            cx, cy = cw // 2, int(ch * 0.8)
            plate = box(cx - pw//2, cy - ph//2, cx + pw//2, cy + ph//2)
            d = is_plausible_plate(plate, veh)
            assert d.ok is True, f"真陽性 {pw}x{ph} 被誤擋：{d.reason}"
