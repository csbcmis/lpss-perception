"""按 track 累積多幀讀牌結果，投票決定最終車牌。

累積同一軌跡的多幀結果，降低單幀漏檢的影響。

它同時解決另一個真實問題：同一台車不同幀可能讀出不同結果（某幀把 8 讀成 B）。
逐字元多數投票能修掉這種隨機錯誤 —— 前提是錯誤在幀之間不相關，若是系統性
錯誤（同一個字元每幀都讀錯），投票救不了，這點在測試裡明確記錄。
"""

import pytest

from alpr.aggregate import PlateVote, TrackAggregator


def read(plate, conf=0.9, char_h=25.0, seq=0):
    """造一筆讀牌結果。"""
    return PlateVote(plate=plate, confidence=conf, char_height_px=char_h, seq=seq)


class TestEvidenceCrops:
    """圖跟著票走：兩張裁切圖都必須取自同一筆 best，不可分開挑。"""

    def test_vehicle_crop_from_same_best_sample(self):
        """best_crop 與 best_vehicle_crop 來自同一筆樣本（字元最大那筆）。

        分開取會重演「數字與證據講不同故事」—— ReID 收集的車輛圖
        若不是投票採用的那一幀，車牌標籤與圖就對不上。
        """
        agg = TrackAggregator()
        agg.add(1, PlateVote(plate="ABC1234", confidence=0.9,
                             char_height_px=18.0, seq=0,
                             crop="plate0", vehicle_crop="vehicle0"))
        agg.add(1, PlateVote(plate="ABC1234", confidence=0.9,
                             char_height_px=30.0, seq=1,
                             crop="plate1", vehicle_crop="vehicle1"))
        r = agg.result(1)
        assert r.best_crop == "plate1"
        assert r.best_vehicle_crop == "vehicle1"

    def test_frame_and_boxes_from_same_best_sample(self):
        """全景幀與兩組框也必須跟著同一筆 best 走（佐證圖同源不變式）。

        全景取「發布當下」而裁切取「最佳幀」時，警衛看到的大圖與小圖
        是同一台車的不同時刻 —— 錯了沒有任何錯誤訊息，只有人看圖才會發現。
        """
        agg = TrackAggregator()
        agg.add(1, PlateVote(plate="ABC1234", confidence=0.9,
                             char_height_px=18.0, seq=0,
                             crop="plate0", vehicle_crop="vehicle0",
                             frame="frame0", vehicle_box=(1, 2, 3, 4),
                             plate_box=(5, 6, 7, 8), timestamp_ms=1000))
        agg.add(1, PlateVote(plate="ABC1234", confidence=0.9,
                             char_height_px=30.0, seq=1,
                             crop="plate1", vehicle_crop="vehicle1",
                             frame="frame1", vehicle_box=(11, 12, 13, 14),
                             plate_box=(15, 16, 17, 18), timestamp_ms=2000))
        r = agg.result(1)
        assert r.best_frame == "frame1"
        assert r.best_vehicle_box == (11, 12, 13, 14)
        assert r.best_plate_box == (15, 16, 17, 18)
        assert r.best_timestamp_ms == 2000

    def test_evidence_from_vote_matching_winning_plate(self):
        """佐證只能來自與勝出字串一致的票，即使異類票字元更大。

        實際案例（2026-08-28，車牌為示意）：track 混到兩台車的票 ——
        1 票 XYZ0002（41px，最清楚）＋ 7 票 ABC0001。字串由多數決勝出
        ABC0001，佐證卻整套取了字高最高的異類票：警衛看到 XYZ0002 的
        機車掛著「車牌 ABC0001」。錯了沒有任何錯誤訊息，只有人看圖
        才會發現。
        """
        agg = TrackAggregator()
        # 異類票：字高最高（41px），但不是勝出字串
        agg.add(1, PlateVote(plate="XYZ0002", confidence=0.9,
                             char_height_px=41.0, seq=0,
                             crop="crop_wrong", vehicle_crop="veh_wrong",
                             frame="frame_wrong", timestamp_ms=1000))
        for i in range(1, 8):
            agg.add(1, PlateVote(plate="ABC0001", confidence=0.9,
                                 char_height_px=30.0, seq=i,
                                 crop=f"crop{i}", vehicle_crop=f"veh{i}",
                                 frame=f"frame{i}", timestamp_ms=1000 + i))
        r = agg.result(1)
        assert r.plate == "ABC0001"
        # 佐證整套（裁切、車輛圖、全景、字高）都必須來自 ABC0001 的票
        assert r.best_crop != "crop_wrong"
        assert r.best_vehicle_crop != "veh_wrong"
        assert r.best_frame != "frame_wrong"
        assert r.best_char_height_px == 30.0

    def test_no_exact_vote_falls_back_to_all(self):
        """逐字元投票拼出沒有任何一票完全等於的字串時，退回全部候選票。

        兩票各錯一位（ABC1234 / ABD1235）可能拼出 ABC1235 —— 沒有一致票
        可挑，此時仍要附上佐證（挑字高最高的），不可回 None 丟掉證據。
        """
        agg = TrackAggregator()
        agg.add(1, PlateVote(plate="ABC1234", confidence=0.9,
                             char_height_px=20.0, seq=0, crop="crop_a"))
        agg.add(1, PlateVote(plate="ABD1235", confidence=0.8,
                             char_height_px=30.0, seq=1, crop="crop_b"))
        r = agg.result(1)
        if not any(v.plate == r.plate for v in r.votes):
            assert r.best_crop == "crop_b"   # 沒有一致票 → 字高最高者
        assert r.best_crop is not None


class TestSingleTrack:
    """單一車輛的累積行為。"""

    def test_single_read_returns_it(self):
        agg = TrackAggregator()
        agg.add(1, read("ABC1234"))
        assert agg.result(1).plate == "ABC1234"

    def test_unknown_track_returns_none(self):
        assert TrackAggregator().result(99) is None

    def test_unanimous_reads(self):
        agg = TrackAggregator()
        for _ in range(3):
            agg.add(1, read("ABC1234"))
        r = agg.result(1)
        assert r.plate == "ABC1234"
        assert r.sample_count == 3

    def test_majority_wins_over_single_outlier(self):
        """兩幀讀對、一幀讀錯，結果應為多數。"""
        agg = TrackAggregator()
        agg.add(1, read("ABC1234", seq=0))
        agg.add(1, read("ABC1234", seq=1))
        agg.add(1, read("ABC1284", seq=2))
        assert agg.result(1).plate == "ABC1234"

    def test_per_character_voting_beats_whole_string_voting(self):
        """三筆結果各錯一個不同位置，逐字元投票能還原正解。

        整串投票在此會失敗 —— 三個字串各出現一次，沒有多數。
        這正是逐字元投票的價值。
        """
        agg = TrackAggregator()
        agg.add(1, read("ABC1234", seq=0))
        agg.add(1, read("A8C1234", seq=1))   # 位置 1 錯
        agg.add(1, read("ABC1B34", seq=2))   # 位置 4 錯
        assert agg.result(1).plate == "ABC1234"

    def test_systematic_error_is_not_fixable(self):
        """同一位置每幀都讀錯時投票無效 —— 這是已知限制，不是 bug。

        系統性錯誤（字元被遮擋、髒污、解析度不足）只能靠改善影像品質解決。
        """
        agg = TrackAggregator()
        for i in range(3):
            agg.add(1, read("A8C1234", seq=i))
        assert agg.result(1).plate == "A8C1234"

    def test_confidence_breaks_ties(self):
        """票數相同時採信心值較高者。"""
        agg = TrackAggregator()
        agg.add(1, read("ABC1234", conf=0.95, seq=0))
        agg.add(1, read("ABC1284", conf=0.60, seq=1))
        assert agg.result(1).plate == "ABC1234"

    def test_char_height_breaks_ties_when_confidence_equal(self):
        """信心值也相同時，字元較大的那幀更可信 —— 解析度是硬指標。"""
        agg = TrackAggregator()
        agg.add(1, read("ABC1234", conf=0.8, char_h=30.0, seq=0))
        agg.add(1, read("ABC1284", conf=0.8, char_h=12.0, seq=1))
        assert agg.result(1).plate == "ABC1234"


class TestLengthHandling:
    """長度不一致是最常見的失敗模式，不可讓短的污染長的。"""

    def test_majority_length_wins(self):
        """兩筆 7 字元、一筆 6 字元 → 採 7 字元，逐字元投票只用同長度的樣本。"""
        agg = TrackAggregator()
        agg.add(1, read("ABC1234", seq=0))
        agg.add(1, read("ABC1234", seq=1))
        agg.add(1, read("ABC123", seq=2))
        r = agg.result(1)
        assert r.plate == "ABC1234"
        assert len(r.plate) == 7

    def test_minority_length_discarded_not_padded(self):
        """短樣本不可補位對齊 —— 那會把錯誤字元投進正解。"""
        agg = TrackAggregator()
        agg.add(1, read("ABC1234", seq=0))
        agg.add(1, read("ABC1234", seq=1))
        agg.add(1, read("BC1234", seq=2))     # 首字元遺失
        assert agg.result(1).plate == "ABC1234"

    def test_打平時取較長的(self):
        """權重相當時選長的 —— 少讀是單向偏誤。"""
        agg = TrackAggregator()
        agg.add(1, read("ABC1234", conf=0.9, seq=0))
        agg.add(1, read("ABC123", conf=0.5, seq=1))
        assert agg.result(1).plate == "ABC1234"

    def test_字元大的少數幀勝過字元小的多數幀(self):
        """**這是 2026-08-20 修掉的主要錯誤來源。**

        車在遠處時被拍到很多幀、容易漏字；靠近後讀對的幀反而少。
        只按幀數投票可能排除完整的讀值。
        """
        agg = TrackAggregator()
        # 遠處三幀漏了一個字，字元小
        for i in range(3):
            agg.add(1, read("KLM012", char_h=14.0, seq=i))
        # 靠近後兩幀讀出完整車牌，字元大
        for i in range(2):
            agg.add(1, read("KLM0012", char_h=40.0, seq=3 + i))
        assert agg.result(1).plate == "KLM0012"

    def test_多數且字元也大時仍由多數勝出(self):
        """加權不是無條件偏袒長的：短的那組若又多又清楚，它就該贏。"""
        agg = TrackAggregator()
        for i in range(4):
            agg.add(1, read("ABC123", char_h=40.0, seq=i))
        agg.add(1, read("ABC1234", char_h=22.0, seq=4))
        assert agg.result(1).plate == "ABC123"

    def test_字元高度全為零也不崩潰(self):
        """高度資訊缺失時退回「較長者勝」，不可讓 max() 挑到任意一個。"""
        agg = TrackAggregator()
        agg.add(1, read("ABC1234", char_h=0.0, seq=0))
        agg.add(1, read("ABC123", char_h=0.0, seq=1))
        assert agg.result(1).plate == "ABC1234"


class TestFiltering:
    """低品質樣本不該進入投票。"""

    def test_low_confidence_rejected(self):
        agg = TrackAggregator(min_confidence=0.5)
        agg.add(1, read("ABC1234", conf=0.3))
        assert agg.result(1) is None

    def test_empty_plate_rejected(self):
        agg = TrackAggregator()
        agg.add(1, read(""))
        assert agg.result(1) is None

    def test_implausible_plate_rejected(self):
        """全英文不可能是車牌，通常是車身文字。"""
        agg = TrackAggregator()
        agg.add(1, read("ABCDEF"))
        assert agg.result(1) is None

    def test_below_char_height_still_counted_but_flagged(self):
        """低於高度門檻仍累積樣本，並標記供上層判斷。"""
        agg = TrackAggregator(char_height_threshold=20.0)
        agg.add(1, read("ABC1234", char_h=11.0))
        r = agg.result(1)
        assert r is not None
        assert r.below_threshold is True

    def test_above_threshold_not_flagged(self):
        agg = TrackAggregator(char_height_threshold=20.0)
        agg.add(1, read("ABC1234", char_h=34.0))
        assert agg.result(1).below_threshold is False


class TestMultipleTracks:
    """多台車同時在畫面內，累積必須完全隔離。"""

    def test_tracks_are_independent(self):
        agg = TrackAggregator()
        agg.add(1, read("ABC1234"))
        agg.add(2, read("XY5678"))
        assert agg.result(1).plate == "ABC1234"
        assert agg.result(2).plate == "XY5678"

    def test_drop_removes_only_that_track(self):
        """車輛離開視野後要能釋放記憶體，長時間執行不可無限累積。"""
        agg = TrackAggregator()
        agg.add(1, read("ABC1234"))
        agg.add(2, read("XY5678"))
        agg.drop(1)
        assert agg.result(1) is None
        assert agg.result(2).plate == "XY5678"

    def test_active_tracks_listed(self):
        agg = TrackAggregator()
        agg.add(1, read("ABC1234"))
        agg.add(2, read("XY5678"))
        assert set(agg.active_tracks()) == {1, 2}


class TestSampleCap:
    """單一 track 的樣本數要有上限，否則塞車時記憶體會漲。"""

    def test_keeps_best_samples_when_capped(self):
        """超過上限時保留信心值最高的，不是最早或最晚的。"""
        agg = TrackAggregator(max_samples=3)
        agg.add(1, read("WRNG123", conf=0.51, seq=0))
        agg.add(1, read("WRNG123", conf=0.52, seq=1))
        agg.add(1, read("ABC1234", conf=0.98, seq=2))
        agg.add(1, read("ABC1234", conf=0.97, seq=3))
        agg.add(1, read("ABC1234", conf=0.96, seq=4))
        r = agg.result(1)
        assert r.sample_count == 3
        assert r.plate == "ABC1234"

    def test_cap_respected(self):
        agg = TrackAggregator(max_samples=2)
        for i in range(10):
            agg.add(1, read("ABC1234", conf=0.9, seq=i))
        assert agg.result(1).sample_count == 2


class TestResultDetail:
    """結果要能解釋自己 —— 警衛看到警報時需要判斷可信度。"""

    def test_reports_agreement_ratio(self):
        """一致率是給人看的可信度指標。"""
        agg = TrackAggregator()
        agg.add(1, read("ABC1234", seq=0))
        agg.add(1, read("ABC1234", seq=1))
        agg.add(1, read("ABC1284", seq=2))
        r = agg.result(1)
        assert r.agreement == pytest.approx(2 / 3)

    def test_reports_best_char_height(self):
        agg = TrackAggregator()
        agg.add(1, read("ABC1234", char_h=11.0, seq=0))
        agg.add(1, read("ABC1234", char_h=28.0, seq=1))
        assert agg.result(1).best_char_height_px == pytest.approx(28.0)

    def test_reports_mean_confidence(self):
        agg = TrackAggregator()
        agg.add(1, read("ABC1234", conf=0.8, seq=0))
        agg.add(1, read("ABC1234", conf=1.0, seq=1))
        assert agg.result(1).confidence == pytest.approx(0.9)

    def test_unanimous_gives_full_agreement(self):
        agg = TrackAggregator()
        for i in range(4):
            agg.add(1, read("ABC1234", seq=i))
        assert agg.result(1).agreement == 1.0


class TestStability:
    """結果要穩定 —— 同一組樣本不論加入順序都應得到同一答案。"""

    def test_order_independent(self):
        reads = [read("ABC1234", conf=0.9, seq=0),
                 read("A8C1234", conf=0.7, seq=1),
                 read("ABC1284", conf=0.8, seq=2)]
        a, b = TrackAggregator(), TrackAggregator()
        for r in reads:
            a.add(1, r)
        for r in reversed(reads):
            b.add(1, r)
        assert a.result(1).plate == b.result(1).plate
