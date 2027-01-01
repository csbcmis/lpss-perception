"""車牌字元辨識：CTC 解碼與前處理。

用 PaddleOCR 的 ONNX recognition 模型。ONNX 的好處是不必安裝 paddlepaddle
（省 100 MB+），onnxruntime 是 MIT。

這裡測的是模型前後的純邏輯 —— 那才是最容易出錯又最難察覺的部分：
CTC 解碼錯了不會拋例外，只會安靜地讀出錯誤字元，看起來像「OCR 不準」。

CTC 的兩條規則必須分清楚：
  連續相同的索引要合併成一個字元（模型會在多個時間步輸出同一字元）
  但被 blank 隔開的相同字元是兩個字元（車牌 "AA1234" 的兩個 A）
搞反其中一條，重複字元的車牌就會永遠讀錯。
"""

import numpy as np
import pytest

from alpr.base import MILITARY_PREFIX, PLATE_CHARSET
from alpr.ocr import (
    TARGET_RATIO,
    CtcDecoder,
    build_charset,
    preprocess_plate,
)

# blank 在索引 0，其後依序為字元；末尾補 space（PaddleOCR 的慣例）
CHARS = build_charset(["A", "B", "C", "1", "2", "3"])


def logits_from(indices, confidence=0.9, n_classes=None):
    """由索引序列造出 softmax 後的機率矩陣，供解碼測試。"""
    n = n_classes or len(CHARS)
    out = np.full((len(indices), n), (1.0 - confidence) / (n - 1), dtype=np.float32)
    for t, i in enumerate(indices):
        out[t, i] = confidence
    return out


class TestBuildCharset:
    """字典組裝。索引對錯會讓整串字元系統性偏移一格。"""

    def test_blank_is_index_zero(self):
        assert CHARS[0] == ""

    def test_characters_follow_blank(self):
        assert CHARS[1] == "A"
        assert CHARS[6] == "3"

    def test_space_appended_at_end(self):
        assert CHARS[-1] == " "

    def test_total_length(self):
        """PaddleOCR 模型輸出 6625 維 = 6623 字元 + blank + space。"""
        assert len(CHARS) == len(["A", "B", "C", "1", "2", "3"]) + 2


class TestCtcDecode:
    """CTC 解碼。"""

    def setup_method(self):
        self.dec = CtcDecoder(CHARS)

    def test_simple_sequence(self):
        text, _ = self.dec.decode(logits_from([1, 2, 3]))
        assert text == "ABC"

    def test_consecutive_duplicates_collapse(self):
        """模型會在多個時間步輸出同一字元，必須合併。"""
        text, _ = self.dec.decode(logits_from([1, 1, 1, 2, 2, 3]))
        assert text == "ABC"

    def test_blank_separated_duplicates_kept(self):
        """被 blank 隔開的相同字元是兩個字元 —— 車牌 'AA1234' 靠這條才讀得對。"""
        text, _ = self.dec.decode(logits_from([1, 0, 1]))
        assert text == "AA"

    def test_leading_and_trailing_blanks_ignored(self):
        text, _ = self.dec.decode(logits_from([0, 0, 1, 2, 0, 0]))
        assert text == "AB"

    def test_all_blank_gives_empty(self):
        text, conf = self.dec.decode(logits_from([0, 0, 0]))
        assert text == ""
        assert conf == 0.0

    def test_empty_input(self):
        text, conf = self.dec.decode(np.zeros((0, len(CHARS)), dtype=np.float32))
        assert (text, conf) == ("", 0.0)

    def test_realistic_plate(self):
        """模擬真實輸出：字元重複、中間夾 blank。"""
        seq = [0, 1, 1, 0, 2, 2, 2, 3, 0, 4, 4, 5, 6, 6, 0]
        text, _ = self.dec.decode(logits_from(seq))
        assert text == "ABC123"

    def test_confidence_is_mean_of_emitted_chars(self):
        """信心值只計入實際輸出的字元，blank 不列入 —— 否則長串 blank
        會把信心值稀釋到毫無意義。"""
        out = logits_from([1, 2], confidence=0.8)
        _, conf = self.dec.decode(out)
        assert conf == pytest.approx(0.8, abs=0.01)

    def test_low_confidence_reported(self):
        _, conf = self.dec.decode(logits_from([1, 2, 3], confidence=0.35))
        assert conf == pytest.approx(0.35, abs=0.01)

    def test_batch_dimension_is_accepted(self):
        """模型輸出常帶 batch 維 (1, T, C)，解碼端要能直接吃。"""
        out = logits_from([1, 2, 3])[None]
        text, _ = self.dec.decode(out)
        assert text == "ABC"


class TestCtcDecodeAllowedCharset:
    """限制輸出字元集。模型字典有 6625 類，車牌只可能是其中 34 種。"""

    # CHARS = ["", "A", "B", "C", "1", "2", "3", " "]；假設只允許 A 與 1
    ALLOWED = {"A", "1"}

    def test_disallowed_character_is_never_emitted(self):
        """B 的機率最高也不該被選中 —— 它不在允許集合裡。"""
        decoder = CtcDecoder(CHARS, allowed=self.ALLOWED)
        text, _ = decoder.decode(logits_from([2]))     # 索引 2 = "B"
        assert "B" not in text

    def test_second_best_allowed_character_wins(self):
        """壓掉 B 之後，該時間步應改選允許集合裡機率最高的那個。"""
        probs = np.zeros((1, len(CHARS)), dtype=np.float32)
        probs[0, 2] = 0.7      # B（不允許）
        probs[0, 1] = 0.2      # A（允許）
        probs[0, 4] = 0.1      # 1（允許）
        text, confidence = CtcDecoder(CHARS, allowed=self.ALLOWED).decode(probs)
        assert text == "A"
        # 信心值要反映**限制之後**的把握程度，不是原本那個 0.7
        assert confidence == pytest.approx(0.2, abs=0.01)

    def test_blank_survives_the_mask(self):
        """**blank 一定要留在允許集合裡。**

        它是 CTC 分隔重複字元的機制 —— 被壓掉的話 "AA" 會合併成 "A"，
        而且不會有任何錯誤訊息。
        """
        decoder = CtcDecoder(CHARS, allowed=self.ALLOWED)
        text, _ = decoder.decode(logits_from([1, 0, 1]))   # A, blank, A
        assert text == "AA"

    def test_without_allowed_everything_is_permitted(self):
        """不給 allowed 時行為與原本完全相同。"""
        text, _ = CtcDecoder(CHARS).decode(logits_from([2]))
        assert text == "B"

    def test_military_prefix_is_allowed_alongside_plate_charset(self):
        """線上解碼允許 34 類加「軍」（PaddleOcrRecognizer 用的集合）。"""
        chars = build_charset(["軍", "A", "1", "國"])
        decoder = CtcDecoder(chars, allowed=PLATE_CHARSET | {MILITARY_PREFIX})
        text, _ = decoder.decode(logits_from([1, 2, 3], n_classes=len(chars)))
        assert text == "軍A1"
        text, _ = decoder.decode(logits_from([4], n_classes=len(chars)))
        assert "國" not in text

    def test_real_charset_has_34_plate_characters(self):
        """台灣車牌不使用 I 與 O，所以是 34 不是 36。"""
        assert len(PLATE_CHARSET) == 34
        assert "I" not in PLATE_CHARSET and "O" not in PLATE_CHARSET


class TestPreprocessPlate:
    """前處理。PaddleOCR recognition 的輸入高度固定 48。"""

    def test_output_height_is_48(self):
        img = np.zeros((30, 100, 3), dtype=np.uint8)
        out = preprocess_plate(img)
        assert out.shape[2] == 48

    def test_chw_with_batch(self):
        out = preprocess_plate(np.zeros((30, 100, 3), dtype=np.uint8))
        assert out.ndim == 4 and out.shape[0] == 1 and out.shape[1] == 3

    def test_width_is_fixed_regardless_of_input_ratio(self):
        """**輸出寬度固定，不保持原長寬比。**

        固定輸出寬度可減輕斜角造成的橫向壓縮，並避免 CTC 時間步不足。
        """
        expected = int(round(48 * TARGET_RATIO))
        for shape in ((30, 120, 3), (30, 40, 3), (60, 300, 3), (40, 4, 3)):
            out = preprocess_plate(np.zeros(shape, dtype=np.uint8))
            assert out.shape[3] == expected, f"輸入 {shape} 的輸出寬度應固定"

    def test_normalised_to_minus_one_to_one(self):
        white = np.full((30, 100, 3), 255, dtype=np.uint8)
        black = np.zeros((30, 100, 3), dtype=np.uint8)
        assert preprocess_plate(white).max() == pytest.approx(1.0, abs=0.01)
        assert preprocess_plate(black).min() == pytest.approx(-1.0, abs=0.01)

    def test_ctc_has_enough_steps_for_seven_chars(self):
        """時間步要夠輸出 7 碼車牌。

        模型沿寬度降採樣 8 倍，而 CTC 的字元之間要留 blank ——
        N 個字元至少需要 2N+1 步。**這是回歸測試**：把寬度改小回去，
        症狀不是錯誤而是安靜地少讀字元，只有這個斷言擋得住。
        """
        out = preprocess_plate(np.zeros((30, 100, 3), dtype=np.uint8))
        steps = out.shape[3] // 8
        assert steps >= 2 * 7 + 1

    def test_extreme_input_does_not_blow_up_tensor(self):
        """異常寬的誤檢不該產生巨大張量拖垮推論。輸出固定尺寸即可保證。"""
        out = preprocess_plate(np.zeros((10, 5000, 3), dtype=np.uint8))
        assert out.shape[3] == int(round(48 * TARGET_RATIO))

    def test_dtype_is_float32(self):
        out = preprocess_plate(np.zeros((30, 100, 3), dtype=np.uint8))
        assert out.dtype == np.float32

    def test_empty_image_returns_none(self):
        assert preprocess_plate(np.zeros((0, 0, 3), dtype=np.uint8)) is None
