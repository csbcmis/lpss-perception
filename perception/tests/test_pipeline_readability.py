"""可讀性與第二選擇沿著投票 → 觀測 → gRPC 的傳遞。

釘住的不變式：**兩者都取自最佳樣本**，與送出去的裁切圖同一幀。若改成平均或
取最新一幀，標記者看到的圖與分數對不上，門檻怎麼調都調不準。
"""
from alpr.aggregate import PlateVote, TrackAggregator
from edge.worker import VehicleObservation
from rpc.service import to_plate_read


def vote(plate, conf=0.9, char_h=25.0, seq=0, readability=None, alternatives=()):
    return PlateVote(plate=plate, confidence=conf, char_height_px=char_h, seq=seq,
                     readability=readability, alternatives=alternatives)


class TestAggregatorCarriesReadability:
    def test_taken_from_best_sample_not_averaged(self):
        agg = TrackAggregator(char_height_threshold=20)
        agg.add(1, vote("ABC1234", char_h=22, readability=0.2, alternatives=("ABC1284",)))
        agg.add(1, vote("ABC1234", char_h=40, readability=0.9, alternatives=("A8C1234",)))
        agg.add(1, vote("ABC1234", char_h=30, readability=0.5))
        r = agg.result(1)
        assert r.readability == 0.9
        assert r.alternatives == ("A8C1234",)

    def test_best_is_among_votes_matching_the_result(self):
        # 最高的那幀讀成別的字，不是投票結果 —— 可讀性要跟著「有貢獻」的最佳幀
        agg = TrackAggregator(char_height_threshold=20)
        agg.add(1, vote("ABC1234", char_h=30, readability=0.6))
        agg.add(1, vote("ABC1234", char_h=35, readability=0.7))
        agg.add(1, vote("ABC1284", char_h=50, readability=0.1))
        r = agg.result(1)
        assert r.plate == "ABC1234"
        assert r.readability == 0.7

    def test_defaults_are_none_and_empty(self):
        # None＝沒算；0.0 是合法分數，不可拿來當預設
        agg = TrackAggregator(char_height_threshold=20)
        agg.add(1, vote("ABC1234", char_h=30))
        r = agg.result(1)
        assert r.readability is None
        assert r.alternatives == ()

    def test_zero_score_survives_aggregation(self):
        agg = TrackAggregator(char_height_threshold=20)
        agg.add(1, vote("ABC1234", char_h=30, readability=0.0))
        assert agg.result(1).readability == 0.0


class TestPlateReadCarriesReadability:
    def observation(self, **kw):
        o = VehicleObservation(camera_id="A1", local_track_id=3, vehicle_class=2,
                               box=(10, 20, 110, 70), timestamp_ms=1500)
        o.plate = "ABC1234"
        o.plate_confidence = 0.88
        o.char_height_px = 25.2
        o.plate_box = (40, 50, 90, 68)
        for k, v in kw.items():
            setattr(o, k, v)
        return o

    def test_fields_are_forwarded(self):
        m = to_plate_read(self.observation(readability=0.37, plate_alternatives=("A8C1234", "ABC7234")))
        assert m.readability == 0.37
        assert list(m.plate_alternatives) == ["A8C1234", "ABC7234"]

    def test_absent_means_unset_not_zero(self):
        # 沒算（None）→ optional 欄位**不設定**，業務層以 has 判斷放行；
        # 不是送 0，0.0 是合法分數
        m = to_plate_read(self.observation(readability=None))
        assert not m.HasField("readability")
        assert m.readability_model == ""
        assert list(m.plate_alternatives) == []

    def test_zero_score_is_forwarded_as_present(self):
        m = to_plate_read(self.observation(readability=0.0))
        assert m.HasField("readability")
        assert m.readability == 0.0

    def test_model_version_travels_with_score(self):
        from alpr.readability import MODEL_VERSION
        m = to_plate_read(self.observation(readability=0.5))
        assert m.readability_model == MODEL_VERSION

    def test_legacy_observation_without_fields(self):
        o = self.observation()
        del o.readability
        del o.plate_alternatives
        m = to_plate_read(o)
        assert not m.HasField("readability")
        assert list(m.plate_alternatives) == []
