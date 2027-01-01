"""量測工具的計算函式。

這些數字直接決定「開源 OCR 路線能不能用」以及「攝影機要調到字元幾 px」，
算錯會導出錯誤的結論，因此每個邊界都要釘住。
"""

import numpy as np
import pytest

from alpr_bench import (
    bucket_of,
    char_accuracy,
    edit_distance,
    resize_to_char_height,
    truth_from_name,
)

EDGES = [12, 16, 20, 25, 30, 40, 60]


class TestEditDistance:
    """Levenshtein 距離。長度不同時仍要能量化字元層級的錯誤量。"""

    def test_identical(self):
        assert edit_distance("ABC1234", "ABC1234") == 0

    @pytest.mark.parametrize("a,b,expected", [
        ("ABC1234", "ABC1235", 1),    # 替換
        ("ABC1234", "ABC123", 1),     # 刪除
        ("ABC123", "ABC1234", 1),     # 插入
        ("ABC1234", "ACB1234", 2),    # 相鄰交換算兩次操作
        ("ABC1234", "XYZ5678", 7),    # 全錯
    ])
    def test_distances(self, a, b, expected):
        assert edit_distance(a, b) == expected

    @pytest.mark.parametrize("a,b", [("ABC1234", ""), ("", "ABC1234")])
    def test_empty_side_equals_other_length(self, a, b):
        assert edit_distance(a, b) == 7

    def test_both_empty(self):
        assert edit_distance("", "") == 0

    def test_symmetric(self):
        assert edit_distance("ABC1234", "AB123") == edit_distance("AB123", "ABC1234")


class TestCharAccuracy:
    """字元準確率 = 1 - 編輯距離 / 正解長度，下限 0。"""

    def test_perfect(self):
        assert char_accuracy("ABC1234", "ABC1234") == 1.0

    def test_one_wrong_of_seven(self):
        assert char_accuracy("ABC1234", "ABC1235") == pytest.approx(6 / 7)

    def test_empty_prediction(self):
        assert char_accuracy("ABC1234", "") == 0.0

    def test_clamped_at_zero_when_prediction_much_longer(self):
        """預測遠長於正解時編輯距離會超過正解長度，結果不可為負。"""
        assert char_accuracy("AB123", "XXXXXXXXXX") == 0.0

    def test_empty_truth_gives_zero(self):
        """正解為空表示檔名取不出車牌，不可當成滿分。"""
        assert char_accuracy("", "ABC1234") == 0.0


class TestBucketOf:
    """字元高度分組。分組邊界直接對應調整目標，不能算錯。"""

    @pytest.mark.parametrize("height,expected", [
        (9, "<12"),
        (11.9, "<12"),
        (12, "12-16"),       # 等於邊界值落入上一區間
        (15, "12-16"),
        (16, "16-20"),
        (20, "20-25"),       # 現有系統的 20 px 門檻落在此區
        (29.9, "25-30"),
        (45, "40-60"),
        (59.9, "40-60"),
        (60, ">=60"),
        (200, ">=60"),
    ])
    def test_boundaries(self, height, expected):
        assert bucket_of(height, EDGES) == expected

    def test_zero_height(self):
        """讀不到任何文字時高度為 0，仍須歸入最低區間而非拋例外。"""
        assert bucket_of(0, EDGES) == "<12"


class TestTruthFromName:
    """由檔名取出正解車牌。"""

    @pytest.mark.parametrize("filename,expected", [
        ("ABC-1234_01.jpg", "ABC1234"),
        ("ABC-1234.jpg", "ABC1234"),
        ("1234AB.png", "1234AB"),
        ("abc-1234.jpg", "ABC1234"),
        ("ABC-1234_moto_day.jpeg", "ABC1234"),
        ("ABC-1234_.png", "ABC1234"),
    ])
    def test_extracts_plate(self, filename, expected):
        assert truth_from_name(filename) == expected

    def test_full_path_uses_basename_only(self):
        assert truth_from_name(r"C:\samples\ABC-1234_01.jpg") == "ABC1234"

    def test_extra_dots_are_not_separators(self):
        """實作只切最後一個副檔名與第一個底線，中間的點會被當成車牌內容。

        docstring 寫「底線或點之前」並不精確 —— 中間的點不是分隔符。
        素材檔名不要在車牌與後綴之間用點，一律用底線。
        """
        assert truth_from_name("ABC-1234.01.jpg") == "ABC123401"

    def test_unparseable_name_gives_empty(self):
        """取不出車牌時回空字串，讓呼叫端跳過該張並記錄警告。"""
        assert truth_from_name("___.jpg") == ""


class TestResizeToCharHeight:
    """縮放模擬不同拍攝距離。"""

    def test_downscale_ratio(self):
        img = np.zeros((100, 300, 3), dtype=np.uint8)
        out = resize_to_char_height(img, current_h=40, target_h=20)
        assert out.shape[0] == 50
        assert out.shape[1] == 150

    def test_refuses_upscale(self):
        """放大無法還原不存在的細節，硬放大會做出比實際更好的假數據，
        讓 px 門檻判斷失準。"""
        img = np.zeros((100, 300, 3), dtype=np.uint8)
        assert resize_to_char_height(img, current_h=20, target_h=40) is None

    def test_refuses_equal_height(self):
        img = np.zeros((100, 300, 3), dtype=np.uint8)
        assert resize_to_char_height(img, current_h=20, target_h=20) is None

    @pytest.mark.parametrize("current", [0, -5])
    def test_invalid_current_height(self, current):
        """原圖讀不到文字時 current_h 為 0，不可據此縮放。"""
        img = np.zeros((100, 300, 3), dtype=np.uint8)
        assert resize_to_char_height(img, current_h=current, target_h=20) is None
