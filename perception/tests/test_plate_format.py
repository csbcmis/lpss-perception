"""車牌正規化與格式判定。

這是全系統最關鍵的純邏輯：同一台車在不同攝影機讀出的牌號要能對上，
正規化規則就必須一致且穩定。這裡的斷言等於把規則釘死，之後改動會立刻反映。
"""

import pytest

from alpr.base import (
    MAX_LEN,
    MIN_LEN,
    is_known_format,
    is_plausible,
    normalize_plate,
)


class TestNormalizePlate:
    """去符號、轉大寫、修正 I/O 混淆。"""

    @pytest.mark.parametrize("raw,expected", [
        ("ABC-1234", "ABC1234"),
        ("ABC 1234", "ABC1234"),
        ("abc-1234", "ABC1234"),
        ("  ABC-1234  ", "ABC1234"),
        ("ABC.1234", "ABC1234"),
        ("ABC_1234", "ABC1234"),
    ])
    def test_removes_separators_and_uppercases(self, raw, expected):
        assert normalize_plate(raw) == expected

    @pytest.mark.parametrize("raw,expected", [
        # 台灣車牌不使用 I 與 O，正是為了避免與 1、0 混淆，
        # 因此 OCR 讀到它們一律視為誤判並轉回數字。
        ("IBC-1234", "1BC1234"),
        ("OBC-1234", "0BC1234"),
        ("ABC-I234", "ABC1234"),
        ("ABC-123O", "ABC1230"),
        ("iBC-123o", "1BC1230"),
        ("IO-1234", "101234"),
    ])
    def test_fixes_io_confusion(self, raw, expected):
        assert normalize_plate(raw) == expected

    @pytest.mark.parametrize("raw", ["", None, "---", "  ", "！＠＃"])
    def test_empty_inputs_give_empty_string(self, raw):
        assert normalize_plate(raw) == ""

    def test_fullwidth_characters_are_dropped(self):
        """全形字元不在 A-Za-z0-9 範圍內，會被整批移除。

        這是目前的已知行為 —— 若日後 OCR 會輸出全形，需要先做全形轉半形。
        """
        assert normalize_plate("ＡＢＣ－１２３４") == ""

    def test_is_idempotent(self):
        """正規化後再正規化結果不變。跨攝影機比對依賴這個性質。"""
        once = normalize_plate("abc-1234")
        assert normalize_plate(once) == once

    @pytest.mark.parametrize("raw,expected", [
        ("軍A12345", "軍A12345"),
        ("軍A-12345", "軍A12345"),
        (" 軍a-I2345", "軍A12345"),
        ("A軍12345", "A12345"),     # 只有開頭的「軍」是前綴，其他位置照舊去掉
        ("軍", ""),                 # 只有前綴沒有車牌等於沒讀到
    ])
    def test_keeps_leading_military_prefix(self, raw, expected):
        assert normalize_plate(raw) == expected

    def test_military_is_idempotent(self):
        once = normalize_plate("軍A-12345")
        assert normalize_plate(once) == once


class TestIsKnownFormat:
    """已知台灣車牌格式。僅用於標記，不用於過濾。"""

    @pytest.mark.parametrize("plate", [
        "ABC1234",   # 汽車 2012 年起
        "123ABC",    # 機車
        "ABC123",    # 機車 2015 年起
        "AB1234",    # 汽車舊制
        "1234AB",    # 汽車舊制，數字在前
        "A1B234",    # **英數交錯**，見下方 test_interleaved_format_is_real
        "1234A5",    # 短碼段英數混合
        "A12345",
        "9AB123",
        "1A2345",
        "123AB",
        "123A4",
        "AB123",     # 機車舊制
        "A1234",
        "AB12345",
        "軍A12345",  # 軍用牌（2026-11 OCR 認得「軍」後收）
    ])
    def test_accepts_known_formats(self, plate):
        """**這些全部是實際存在的車牌型式**，字面值是示意值。

        前一版的格式表是照網路資料手寫的七條，有一部分真車牌被判成格式錯誤，
        症狀看起來像「OCR 讀錯」。
        """
        assert is_known_format(plate) is True

    def test_interleaved_format_is_real(self):
        """**不要把格式表「簡化」成「一段英文＋一段數字」的通則。**

        看起來像，實際不是：`A9A999` 這種英數交錯的型式確實存在。
        照分段通則寫會把這一類全部判成格式錯誤。
        """
        assert is_known_format("A1B234") is True

    @pytest.mark.parametrize("plate", [
        "ABCD1234",   # 四英文開頭，無此格式
        "A1B2C3",     # 英數交錯但長度型式不存在（與 A1B234 不同）
        "A101230",    # I/O 修正後產生的亂碼
        "ABCDEFG",    # 全英文
        "1234",       # 全數字 —— 判定為輸入雜訊刻意不收
        "ABC",        # 全英文 3 碼 —— 同上
        "軍AB1234",   # 軍用牌只有 軍A99999 一種
    ])
    def test_rejects_unknown_formats(self, plate):
        """只收錄樣本數足夠的型式。

        零星型式刻意不收 —— `1234`、`ABC` 這類幾乎確定是
        輸入雜訊，收進來會讓格式檢查失效：OCR 讀出的任何殘缺字串都會被判成
        「格式正確」，那比漏掉幾台車糟得多。漏掉的方向是少抓不是誤報。
        """
        assert is_known_format(plate) is False

    @pytest.mark.parametrize("plate,expected", [
        ("AB12", False),        # 4 字元，短於下限
        ("AB123", True),        # 剛好下限
        ("ABC12345", False),    # 8 字元但無此格式
        ("ABC123456", False),   # 9 字元，超過上限
    ])
    def test_length_boundaries(self, plate, expected):
        assert is_known_format(plate) is expected

    @pytest.mark.parametrize("plate", ["", None])
    def test_empty_is_not_known(self, plate):
        assert is_known_format(plate) is False


class TestIsPlausible:
    """寬鬆可用性判定。格式表之外的真車牌必須能通過這一關。"""

    def test_accepts_plate_outside_format_table(self):
        """A101230 不符任何已知格式，但長度與組成合理，仍應進入後續比對。

        格式表永遠可能不全（外交、軍用、新制），硬過濾會把真車牌丟掉。
        """
        assert is_known_format("A101230") is False
        assert is_plausible("A101230") is True

    @pytest.mark.parametrize("plate", ["ABC1234", "AB123", "12345678"])
    def test_accepts_reasonable(self, plate):
        assert is_plausible(plate) is True

    def test_rejects_without_digit(self):
        """全英文不可能是車牌，通常是車身文字或標誌。"""
        assert is_plausible("ABCDEF") is False

    @pytest.mark.parametrize("plate,expected", [
        ("ABCD", False),          # 4 字元
        ("ABC12", True),          # 剛好 MIN_LEN
        ("ABC12345", True),       # 剛好 MAX_LEN
        ("ABC123456", False),     # 超過 MAX_LEN
    ])
    def test_length_boundaries(self, plate, expected):
        assert len("ABC12") == MIN_LEN
        assert len("ABC12345") == MAX_LEN
        assert is_plausible(plate) is expected

    @pytest.mark.parametrize("plate", ["", None, "ABC-123"])
    def test_rejects_empty_or_unnormalized(self, plate):
        """帶分隔符的字串不該直接傳進來 —— 必須先經過 normalize_plate。"""
        assert is_plausible(plate) is False
