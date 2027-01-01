"""可讀性訊號：CtcDecoder.decode_detailed 的內部訊號與 alpr/readability 的分數。

這裡釘的是**訊號的定義**，不是權重的數值 —— 權重會隨現場資料重擬合，但
decode_detailed 回傳的每個鍵代表什麼、第二選擇怎麼組出來，改了就跟離線擬合
時量的東西對不上，分數會安靜地失效。
"""
import numpy as np
import pytest

from alpr.base import PLATE_CHARSET
from alpr.ocr import CtcDecoder, build_charset
from alpr.readability import (
    FEATURES, MODEL_VERSION, WEIGHTS, readability, unreadable_probability,
)

# blank 在索引 0；A B C 1 2 3；末尾 space
CHARS = build_charset(["A", "B", "C", "1", "2", "3"])


def probs_from(rows):
    """rows：每個時間步一個 {索引: 機率} 字典，其餘類別均分剩餘機率。"""
    n = len(CHARS)
    out = np.zeros((len(rows), n), dtype=np.float32)
    for t, spec in enumerate(rows):
        rest = 1.0 - sum(spec.values())
        others = [i for i in range(n) if i not in spec]
        for i in others:
            out[t, i] = rest / len(others)
        for i, p in spec.items():
            out[t, i] = p
    return out


class TestDecodeDetailed:
    def test_text_and_mean_conf_match_decode(self):
        dec = CtcDecoder(CHARS)
        probs = probs_from([{1: 0.9}, {0: 0.9}, {4: 0.8}])   # A, blank, 1
        text, conf = dec.decode(probs)
        text2, conf2, detail = dec.decode_detailed(probs)
        assert text == text2 == "A1"
        # decode 用 float64 平均、decode_detailed 用 float32 陣列，只保證近似相等
        assert conf == pytest.approx(0.85, abs=1e-6)
        assert conf2 == pytest.approx(conf, abs=1e-6)
        assert detail["nchar"] == 2

    def test_min_conf_exposes_the_weak_character(self):
        # 平均 0.85 看起來還好，但有一個字只有 0.7 —— 這就是信心值蓋掉的訊號
        dec = CtcDecoder(CHARS)
        _, _, d = dec.decode_detailed(probs_from([{1: 1.0}, {0: 0.9}, {4: 0.7}]))
        assert d["min_conf"] == pytest.approx(0.7)
        assert d["mean_conf"] == pytest.approx(0.85)

    def test_min_margin_is_top1_minus_top2_at_emitted_steps(self):
        dec = CtcDecoder(CHARS)
        # 第三步 A 0.5、B 0.45：差 0.05；第一步 A 0.9 對其餘均分 → 差很大
        _, _, d = dec.decode_detailed(probs_from([{1: 0.9}, {0: 0.9}, {1: 0.5, 2: 0.45}]))
        assert d["min_margin"] == pytest.approx(0.05, abs=1e-6)

    def test_blank_ratio_counts_all_steps(self):
        dec = CtcDecoder(CHARS)
        _, _, d = dec.decode_detailed(probs_from([{1: 0.9}, {0: 0.9}, {0: 0.9}, {4: 0.9}]))
        assert d["blank_ratio"] == pytest.approx(0.5)

    def test_max_pblank_at_emitted_steps(self):
        dec = CtcDecoder(CHARS)
        # 第三步輸出 1 但 blank 也有 0.4 —— 「該不該有這個字」的猶豫
        _, _, d = dec.decode_detailed(probs_from([{1: 0.9}, {0: 0.9}, {4: 0.55, 0: 0.4}]))
        assert d["max_pblank"] == pytest.approx(0.4)

    def test_alternatives_substitute_second_choice(self):
        dec = CtcDecoder(CHARS)
        # A(0.6)/B(0.35) 然後 1 → 第二選擇 "B1"
        _, _, d = dec.decode_detailed(probs_from([{1: 0.6, 2: 0.35}, {0: 0.9}, {4: 0.9}]))
        assert "B1" in d["alternatives"]

    def test_alternatives_delete_when_second_choice_is_blank(self):
        dec = CtcDecoder(CHARS)
        # 最後一個字 1(0.55) 對 blank(0.4)：第二選擇是「少一個字」→ "A"
        _, _, d = dec.decode_detailed(probs_from([{1: 0.9}, {0: 0.9}, {4: 0.55, 0: 0.4}]))
        assert "A" in d["alternatives"]

    def test_alternatives_exclude_the_text_itself_and_dedupe(self):
        dec = CtcDecoder(CHARS)
        _, _, d = dec.decode_detailed(probs_from([{1: 0.9}, {0: 0.9}, {4: 0.9}]))
        assert "A1" not in d["alternatives"]
        assert len(d["alternatives"]) == len(set(d["alternatives"]))

    def test_mask_restricts_second_choice_to_allowed(self):
        # 允許集只有 A、1：第二選擇不能挑到 B
        dec = CtcDecoder(CHARS, allowed={"A", "1"})
        _, _, d = dec.decode_detailed(probs_from([{1: 0.6, 2: 0.35}, {0: 0.9}, {4: 0.9}]))
        assert all("B" not in alt for alt in d["alternatives"])

    def test_empty_when_only_blank(self):
        dec = CtcDecoder(CHARS)
        assert dec.decode_detailed(probs_from([{0: 0.9}, {0: 0.9}])) == ("", 0.0, None)

    def test_detail_keys_cover_readability_features(self):
        dec = CtcDecoder(CHARS)
        _, _, d = dec.decode_detailed(probs_from([{1: 0.9}, {0: 0.9}, {4: 0.9}]))
        missing = [k for k in FEATURES if k not in ("h", "w") and k not in d]
        assert missing == []


class TestReadability:
    def clean(self):
        # 一張典型讀對的牌：字元機率高、分布尖、沒有 blank 猶豫、尺寸大
        return dict(nchar=7, mean_conf=0.995, min_conf=0.98, min_margin=0.95,
                    max_ent=0.05, mean_ent=0.02, max_pblank=0.01, blank_ratio=0.7)

    def test_clean_large_plate_is_readable(self):
        assert readability(self.clean(), 60, 100) > 0.9

    def test_smaller_plate_is_less_readable_all_else_equal(self):
        big = readability(self.clean(), 60, 100)
        small = readability(self.clean(), 30, 50)
        assert small < big

    def test_uncertain_decoding_is_less_readable(self):
        f = self.clean()
        f.update(mean_conf=0.90, min_conf=0.6, min_margin=0.2, max_ent=1.2, mean_ent=0.6)
        assert readability(f, 60, 100) < readability(self.clean(), 60, 100)

    def test_probability_is_bounded_and_complementary(self):
        f = self.clean()
        p = unreadable_probability({**f, "h": 60, "w": 100})
        assert 0.0 <= p <= 1.0
        assert readability(f, 60, 100) == pytest.approx(1.0 - p)

    def test_missing_keys_do_not_raise(self):
        assert 0.0 <= readability({}, 40, 80) <= 1.0

    def test_extreme_input_does_not_overflow(self):
        f = {k: 1e6 for k in FEATURES}
        assert 0.0 <= readability(f, 1e6, 1e6) <= 1.0

    def test_hopeless_plate_scores_exactly_zero(self):
        # 極度不可讀的圖 1 - p 會下溢成 0.0，而 0.0 是**合法分數**——「有沒有算」
        # 由 proto optional 欄位的有無表達（見 test_pipeline_readability），不拿分數當
        # sentinel。上線首日曾把 0.0 當「未提供」放行，最糊的圖反而通過閘門
        f = dict(nchar=7, mean_conf=0.3, min_conf=0.1, min_margin=0.01,
                 max_ent=4.0, mean_ent=3.5, max_pblank=0.5, blank_ratio=0.2)
        assert readability(f, 12, 20) == 0.0

    def test_model_version_is_set(self):
        # 權重換過就要改版本，業務層靠它切資料重擬合
        assert MODEL_VERSION and MODEL_VERSION[:4].isdigit()

    def test_weights_cover_every_feature(self):
        assert set(WEIGHTS) == set(FEATURES)
