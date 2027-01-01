"""發布去重的鍵。

去重是必要的（每幀都送等於同一台車送出上百筆重複的 PlateRead），但**鍵只用
車牌會讓「讀得越穩、越發不出去」**：投票結果第一幀就定案的車只發布一次，
那一次的 sample_count 是 1，而業務層要求 >= 3 —— 讀得最好的車被判
TooFewSamples 永遠壓掉。這個故障沒有任何錯誤訊息。
"""

from dataclasses import dataclass

from main import _pct, publish_key


@dataclass
class Obs:
    """只需要 publish_key 會用到的兩個欄位。"""

    plate: str
    sample_count: int


class TestPublishKey:
    def test_same_plate_more_samples_is_a_new_key(self):
        """**這是本檔的重點。** 車牌沒變但證據變強了，必須重新發布。

        少了這條，讀得又清楚又穩定的車牌會停在 sample_count=1，
        業務層永遠判 TooFewSamples。
        """
        assert publish_key(Obs("ABC1234", 1)) != publish_key(Obs("ABC1234", 3))

    def test_identical_observation_is_the_same_key(self):
        """完全沒變就不重複發布 —— 去重本身仍要有效。"""
        assert publish_key(Obs("ABC1234", 4)) == publish_key(Obs("ABC1234", 4))

    def test_plate_change_is_a_new_key(self):
        """投票結果改變當然要發布。"""
        assert publish_key(Obs("ABC1234", 4)) != publish_key(Obs("ABC1235", 4))

    def test_percentile_of_empty_is_zero_not_an_error(self):
        """**指標行本身不可以變成故障點。**

        每分鐘印一次的管線指標若因為某個分鐘沒有樣本就拋例外，
        會把整條擷取迴圈打斷 —— 為了看數字而弄壞服務。
        """
        assert _pct([], 95) == 0.0

    def test_percentile_keeps_the_outlier(self):
        """p95 與最大值必須保留離群值。

        一次 30 秒的讀取逾時在平均值裡幾乎看不見，但它正是畫面凍結的成因。
        """
        samples = [10.0] * 99 + [30000.0]
        assert _pct(samples, 50) == 10.0
        assert _pct(samples, 100) == 30000.0

    def test_publish_count_per_track_is_bounded(self):
        """發布量有上限：sample_count 由 MAX_SAMPLES 封頂，不是每幀都發。

        沒有這個上限，改動就會退回「每幀送一筆」的老問題。
        """
        from alpr.aggregate import MAX_SAMPLES

        keys = {publish_key(Obs("ABC1234", n)) for n in range(1, MAX_SAMPLES + 1)}
        assert len(keys) == MAX_SAMPLES <= 8
