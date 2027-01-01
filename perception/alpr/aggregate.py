"""按 track 累積多幀讀牌結果，投票決定最終車牌。

同一軌跡可累積多次讀值，降低單幀漏檢的影響。

投票是**逐字元**而非整串：三筆結果各錯一個不同位置時，整串投票沒有多數
（三個字串各一票），逐字元投票卻能還原正解。

能修的與不能修的：
  可修 —— 隨機錯誤（某幀把 8 讀成 B，其他幀正常）
  不可修 —— 系統性錯誤（同一字元每幀都讀錯：遮擋、髒污、解析度不足）
  後者只能靠改善影像品質，投票救不了。這是設計上的已知限制。

假設輸入的 plate 已經正規化（大寫、去分隔符、I→1、O→0）—— 那是 PlateReader
的責任。本模組不重做正規化，否則同一規則會有兩份實作。
"""

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from statistics import mean

from .base import is_plausible

log = logging.getLogger(__name__)

# 字元高度低於門檻仍參與累積，並標記供上層判斷。
CHAR_HEIGHT_THRESHOLD = 20.0

MIN_CONFIDENCE = 0.5

# 單一 track 保留的樣本上限。塞車時同一台車可能停留很久，
# 不設上限記憶體會持續成長。超限時保留信心值最高的。
MAX_SAMPLES = 8

# 長度投票時，權重達到最高者這個比例的長度都算「打平」，打平則取較長的。
#
# **少讀是單向偏誤**：離線重跑單幀 OCR，少讀遠多於
# 多讀。所以兩個長度勢均力敵時，較長的那個
# 幾乎不可能是「多讀出來的」，而較短的很可能是漏字。
#
# 0.9 是判斷不是量測 —— 沒有逐幀的投票紀錄可以擬合它。要調整的話，
# 症狀是「本來讀對的變成多一個字」（調太低）或「還是在漏字」（調太高）。
LENGTH_TIE_RATIO = 0.9


@dataclass(frozen=True)
class PlateVote:
    """單次讀牌結果。plate 須為已正規化的牌號。"""

    plate: str
    confidence: float
    char_height_px: float
    seq: int = 0

    # 這一幀的車牌裁切（BGR ndarray）。**發布時要送出最清楚那一幀的圖，
    # 不是觸發發布那一幀的圖** —— 兩者不同時，人看到的證據會比數字說的糊
    # 得多，而標記者只能照圖判斷。
    #
    # compare=False：ndarray 的 == 回傳陣列，會讓 dataclass 的 __eq__ 爆掉。
    crop: object = field(default=None, compare=False)

    # 同一幀的車輛全身裁切（BGR ndarray）。ReID 資料收集用 ——
    # 與 crop 必須同一幀，兩者分開取會重演「數字與證據講不同故事」。
    vehicle_crop: object = field(default=None, compare=False)

    # 同一幀的**完整原始畫面**（BGR ndarray copy）與兩組原始影像座標的框。
    # 佐證圖的全景、車輛框、車牌框都要與 crop 同一幀 —— 先前全景取
    # 「發布當下」那一幀，警衛看到小圖（最佳幀）與大圖（當下幀）是同一台車
    # 的不同時刻，對不上。錯了沒有任何錯誤訊息，只有人看圖才會發現。
    #
    # 記憶體：每票一張 1080p 約 6 MB，票數上限 MAX_SAMPLES=8、同時在讀牌的
    # 軌跡是個位數，最壞數百 MB。**必須是 copy**：
    # 存 view 的話 main 的監看疊圖會直接畫在證據上。
    frame: object = field(default=None, compare=False)
    vehicle_box: object = field(default=None, compare=False)
    plate_box: object = field(default=None, compare=False)
    timestamp_ms: int = field(default=0, compare=False)
    # 可讀性 0~1（alpr/readability.py），None 表示未算（0.0 是合法分數）。
    # 與 confidence 分開：信心值是平均，對「自信地猜錯」沒有鑑別力
    readability: object = field(default=None, compare=False)
    # OCR 第二選擇牌號（已正規化），業務層拿去比對
    alternatives: tuple = field(default=(), compare=False)


@dataclass
class AggregatedPlate:
    """投票結果。欄位要能解釋自己 —— 警衛看到警報時需要判斷可信度。"""

    plate: str
    confidence: float                # 參與投票樣本的平均信心值
    sample_count: int                # 累積的樣本總數
    agreement: float                 # 完整符合最終結果的樣本比例
    best_char_height_px: float
    below_threshold: bool            # 最佳字元高度仍低於門檻
    votes: list = field(default_factory=list)   # 原始樣本，供事後追查

    # 最佳幀的車牌裁切，與 best_char_height_px 來自同一筆樣本。
    # 沒有任何樣本帶圖時是 None。
    best_crop: object = field(default=None, compare=False)

    # 最佳幀的車輛全身裁切，同樣取自那一筆樣本（ReID 資料收集用）。
    best_vehicle_crop: object = field(default=None, compare=False)

    # 最佳幀的完整畫面與框（佐證圖用），與 best_crop 同一筆樣本。
    best_frame: object = field(default=None, compare=False)
    best_vehicle_box: object = field(default=None, compare=False)
    best_plate_box: object = field(default=None, compare=False)
    best_timestamp_ms: int = field(default=0, compare=False)
    # 取自最佳樣本 —— 與存下來給人看的裁切圖同一幀，人看到的圖與分數才對得上。
    # None 表示未算
    readability: object = field(default=None, compare=False)
    alternatives: tuple = field(default=(), compare=False)


class TrackAggregator:
    """依 track_id 分別累積讀牌結果。

    車輛離開視野後呼叫 drop() 釋放 —— 長時間執行不可無限累積。
    """

    def __init__(self, min_confidence=MIN_CONFIDENCE,
                 char_height_threshold=CHAR_HEIGHT_THRESHOLD,
                 max_samples=MAX_SAMPLES):
        self._min_confidence = min_confidence
        self._threshold = char_height_threshold
        self._max_samples = max_samples
        self._tracks = {}

    def add(self, track_id, vote):
        """收下一筆讀牌結果。不合格者靜默忽略並記 debug log。"""
        if not vote.plate:
            log.debug("track %s：空車牌，忽略", track_id)
            return
        if vote.confidence < self._min_confidence:
            log.debug("track %s：信心值 %.2f 低於 %.2f，忽略",
                      track_id, vote.confidence, self._min_confidence)
            return
        if not is_plausible(vote.plate):
            log.debug("track %s：'%s' 不像車牌，忽略", track_id, vote.plate)
            return

        samples = self._tracks.setdefault(track_id, [])
        samples.append(vote)
        if len(samples) > self._max_samples:
            # 保留信心值最高的，不是最早或最晚的
            samples.sort(key=lambda v: -v.confidence)
            del samples[self._max_samples:]

    def result(self, track_id):
        """回傳投票結果，沒有可用樣本時回 None。"""
        samples = self._tracks.get(track_id)
        if not samples:
            return None

        used = [v for v in samples if len(v.plate) == self._winning_length(samples)]
        if not used:
            return None

        plate = "".join(self._vote_char(used, i) for i in range(len(used[0].plate)))
        exact = sum(1 for v in samples if v.plate == plate)
        # **取整筆樣本不是只取高度** —— 圖與數字必須來自同一幀，
        # 分開取正是先前「記錄 32px、附圖只有 22px」的成因。
        #
        # **只從與勝出字串完全一致的票挑佐證**（2026-08-28 修）：track 混到
        # 兩台車的票時（ID switch 或鄰車牌入框），異類票若字高最高，佐證圖
        # 整套會是被投票否決的那台車 —— 實際發生過：7 票 ABC0001 勝出，
        # 佐證卻是 1 票異類 XYZ0002 的機車（41px 最清楚），警衛看到掛著
        # 別人車牌字串的車（車牌為示意）。逐字元投票可能拼出沒有任何一票
        # 完全等於的字串，那時才退回全部候選票。
        exact_votes = [v for v in used if v.plate == plate]
        best = max(exact_votes or used, key=lambda v: v.char_height_px)

        return AggregatedPlate(
            plate=plate,
            confidence=mean(v.confidence for v in used),
            sample_count=len(samples),
            agreement=exact / len(samples),
            best_char_height_px=best.char_height_px,
            below_threshold=best.char_height_px < self._threshold,
            votes=list(samples),
            best_crop=best.crop,
            best_vehicle_crop=best.vehicle_crop,
            best_frame=best.frame,
            best_vehicle_box=best.vehicle_box,
            best_plate_box=best.plate_box,
            best_timestamp_ms=best.timestamp_ms,
            readability=best.readability,
            alternatives=best.alternatives,
        )

    @staticmethod
    def _winning_length(samples):
        """決定目標長度：**依字元高度加權**，權重打平時取較長的。

        長度不同的樣本**不可補位對齊** —— 首字元遺失的樣本若補位，
        會把整串錯位的字元投進正解。少數長度直接排除。

        ── 為什麼不是數票 ──────────────────────
        原本是「票數最多的長度勝出」，那讓**投票本身變成主要的錯誤來源**。

        機制是：車還在遠處時會被拍到很多幀，那些幀容易漏字；車靠近後讀對
        的幀反而少。數票的話「漏字的長度」票數贏，**讀對的幀被整批丟棄**。
        實例（車牌為示意）：`KLM0012` 線上讀成 `KLM012`，
        而同一張圖單幀讀出完整的 `KLM0012`。

        改用字元高度加權，因為字元越高越容易讀對 ——
        「車近的那幾幀」正是被丟掉的那些，它們本來就該算數多一點。
        """
        weight = defaultdict(float)
        for vote in samples:
            # 加上 1.0 讓字元高度為 0 的樣本仍有最低權重，
            # 否則整組高度都是 0 時 max() 會挑到任意一個
            weight[len(vote.plate)] += vote.char_height_px + 1.0

        best = max(weight.values())
        return max(n for n, w in weight.items() if w >= best * LENGTH_TIE_RATIO)

    @staticmethod
    def _vote_char(used, index):
        """單一位置的投票。依序比較票數、信心值總和、最大字元高度。

        字元高度作為最後的平手決勝 —— 解析度是硬指標，同樣信心值下
        字元較大的那幀更可信。
        """
        tally = defaultdict(lambda: [0, 0.0, 0.0])
        for v in used:
            slot = tally[v.plate[index]]
            slot[0] += 1
            slot[1] += v.confidence
            slot[2] = max(slot[2], v.char_height_px)
        return max(tally, key=lambda c: tuple(tally[c]))

    def drop(self, track_id):
        """車輛離開視野後釋放其樣本。"""
        self._tracks.pop(track_id, None)

    def active_tracks(self):
        """目前有累積樣本的 track_id。"""
        return list(self._tracks)
