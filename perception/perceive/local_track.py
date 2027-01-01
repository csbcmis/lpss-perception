"""LocalTrack —— 感知層對外的唯一結構。

融合層只認這個。它**刻意不含任何追蹤器特有的欄位**（沒有追蹤器的
kalman 狀態、沒有 ultralytics 的 Results），這樣換追蹤器時融合層不必動。

## 時間欄位一律是場景時間

三個時間欄位（`scene_time_ms`、`first_scene_time_ms`、`last_scene_time_ms`）
**全部來自 `Frame.stream_time_ms`，也就是串流 PTS**，不是讀取時的系統時間。

舊系統用 `time.time()`，於是各攝影機的串流延遲差在資料裡完全不可見，
跨機時間閘門形同虛設。這裡從型別註解到建構路徑都只接受場景時間。

`None` 是合法值 —— 表示那一幀沒有 PTS。**不要用 0 代替**，0 是一個合法的
時間點，用它表示「沒有時間」會讓後續的存活時間計算得到荒謬的值。
"""

import enum
from dataclasses import dataclass

# COCO 車輛類別的中文名。**全系統唯一一份**（已移除的 `fusion/tracker.py` 那份重複的
# 已隨地面座標一起移除，2026-08-20），`main.py` 也從這裡取用。
#
# **每一行 log 都要印車種**：問題常常是某一類車特有的，
# 不分車種只給得出平均值。
VEHICLE_CLASS_NAMES = {2: "汽車", 3: "機車", 5: "巴士", 7: "貨車"}


def vehicle_class_name(class_id):
    return VEHICLE_CLASS_NAMES.get(class_id, f"類別{class_id}")


class TrackState(enum.Enum):
    """軌跡在本機追蹤器裡的狀態。

    刻意只有三個。舊系統把「剛建立」與「持續追蹤」混為一談，於是
    「新車」與「斷軌後重新建立」在 log 裡看起來一樣 —— 而那兩者的意義完全不同。
    """

    NEW = "new"            # 這一幀第一次出現
    TRACKED = "tracked"    # 持續被追蹤
    LOST = "lost"          # 追蹤器已判定消失


@dataclass(frozen=True)
class BBox:
    """影像座標的邊界框，左上到右下。"""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self):
        return self.x2 - self.x1

    @property
    def height(self):
        return self.y2 - self.y1

    def foot_point(self):
        """底邊中點 —— 車輛與地面的接觸處。

        **這是全系統唯一的錨點**：地面投影、跨視角映射、關注區域判定都用它。
        用中心點或頂邊會讓同一台車在不同尺度下對應到不同的地面位置。
        """
        return Point((self.x1 + self.x2) / 2.0, self.y2)


@dataclass(frozen=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True)
class LocalTrack:
    """一支攝影機在某一幀對某一台車的觀測。

    `local_track_id` 只在該支攝影機內唯一 —— 跨機的身分是後面 Phase 的事，
    這一層**刻意不知道 global_id 的存在**。
    """

    camera_id: str
    local_track_id: int

    scene_time_ms: int          # 來自 Frame.stream_time_ms，可能是 None

    bbox: BBox
    foot_point: Point

    confidence: float
    class_id: int

    state: TrackState

    first_scene_time_ms: int
    last_scene_time_ms: int

    # **`local_track_id` 不足以唯一識別一台車。** 實測追蹤器會重複使用 id：
    # 同一個 id 在 4.1~15.1 秒出現過一次，16.2~58.2 秒又出現一次，是兩台不同的車。
    # 用 (攝影機, local_track_id) 當 join 鍵的分析會把它們混在一起 ——
    # 已經在人工標註的資料裡踩到（同一個 id 出現在兩個不同的候選裡）。
    #
    # `instance_id` 由 adapter 單調遞增，同一支攝影機內永不重複。
    # 對外顯示仍用 local_track_id（那是追蹤器的說法，log 要對得起來），
    # **但關聯與統計一律用 instance_id**。
    #
    # 放在最後並給預設值，是因為 dataclass 不允許有預設值的欄位排在
    # 沒有預設值的前面。
    instance_id: int = 0

    def age_ms(self):
        """這條軌跡活了多久（場景時間）。

        時間缺漏時回傳 None 而不是 0 —— 「不知道活多久」與「剛出現」
        是兩件事，混在一起會讓斷軌統計失真。
        """
        if self.first_scene_time_ms is None or self.last_scene_time_ms is None:
            return None
        return self.last_scene_time_ms - self.first_scene_time_ms
