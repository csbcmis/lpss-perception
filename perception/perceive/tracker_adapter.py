"""把偵測結果正規化成 LocalTrack —— **這是整個重寫最重要的一條接縫**。

融合層以後只認 `LocalTrack`。要換追蹤器（boxmot 的各套之間切換）時，
只需要換 `detector.py` 與這個檔案，融合層與 OCR 完全不動。

刻意**不匯入 ultralytics**：輸入是中性的 `Detection`，所以這個檔案可以用純資料
測試，不必載入模型。

## 兩個時鐘各有各的用途

`update()` 同時收場景時間與單調時間，這不是重複：

    scene_time_ms    寫進 LocalTrack。可能是 None（那一幀沒有 PTS）。
    monotonic_ms     決定「多久沒出現算消失」。**永遠有值。**

用場景時間做過期判斷會在 PTS 缺漏時整套失效（`None` 沒辦法相減），而那正是
最需要它正常工作的時候 —— 串流不穩時 PTS 就容易缺。分開之後，PTS 缺漏只影響
記錄下來的時間，不影響生命週期。
"""

from .local_track import LocalTrack, TrackState

# 追蹤器連續多久沒回報這個 id 就判定消失。
#
# **這不是融合層的 max_age。** 這裡只回答「本機追蹤器還看得到它嗎」，
# 而追蹤器自己有 track_buffer 會先做一輪保留。跨機交接該等多久是
# Phase 5 的問題，且必須由 Phase 4 量到的實際通行時間決定，不在這裡猜。
DEFAULT_LOST_AFTER_MS = 1000


class _Entry:
    """一條本機軌跡的存續紀錄。"""

    __slots__ = ("first_scene_ms", "last_scene_ms", "last_monotonic_ms",
                 "emitted", "instance_id")

    def __init__(self, scene_ms, monotonic_ms, instance_id):
        self.first_scene_ms = scene_ms
        self.last_scene_ms = scene_ms
        self.last_monotonic_ms = monotonic_ms
        self.emitted = False        # 是否已經以 NEW 發出過
        self.instance_id = instance_id


class LocalTrackAdapter:
    """單一攝影機的 LocalTrack 產生器。一支攝影機一個實例。"""

    def __init__(self, camera_id, lost_after_ms=DEFAULT_LOST_AFTER_MS):
        self._camera_id = camera_id
        self._lost_after_ms = lost_after_ms
        self._entries = {}
        # 單調遞增的實例編號 —— 追蹤器的 local_track_id 會被重複使用，
        # 拿它當 join 鍵會把不同時間的不同車混成一台。見 LocalTrack.instance_id。
        self._next_instance = 0
        # 統計給 metrics 用
        self.created_count = 0
        self.lost_count = 0

    def update(self, detections, scene_time_ms, monotonic_ms):
        """吃進這一幀的偵測，回傳這一幀的 LocalTrack 清單。

        清單包含**這一幀剛判定消失**的軌跡（state=LOST），讓下游能清掉顯示與
        暫存。它們只會出現一次，之後就從內部狀態移除。
        """
        tracks = []
        seen = set()

        for detection in detections:
            if detection.track_id is None:
                # 追蹤器還沒確認這條軌跡。**不建立 LocalTrack** ——
                # 把未確認的觀測當軌跡就是舊系統「一天用掉一萬個 ID」的來源。
                continue
            seen.add(detection.track_id)
            entry = self._entries.get(detection.track_id)
            if entry is None:
                self._next_instance += 1
                entry = _Entry(scene_time_ms, monotonic_ms,
                               self._next_instance)
                self._entries[detection.track_id] = entry
                self.created_count += 1
                state = TrackState.NEW
                entry.emitted = True
            else:
                if scene_time_ms is not None:
                    if entry.first_scene_ms is None:
                        # 第一次拿到 PTS 才補上起點：先前那幾幀沒有時間，
                        # 用當下的值當起點會謊報成「剛出現」。
                        entry.first_scene_ms = scene_time_ms
                    entry.last_scene_ms = scene_time_ms
                entry.last_monotonic_ms = monotonic_ms
                state = TrackState.TRACKED

            tracks.append(self._build(detection, entry, scene_time_ms, state))

        tracks.extend(self._reap(seen, scene_time_ms, monotonic_ms))
        return tracks

    def _build(self, detection, entry, scene_time_ms, state):
        return LocalTrack(
            camera_id=self._camera_id,
            local_track_id=detection.track_id,
            scene_time_ms=scene_time_ms,
            bbox=detection.bbox,
            foot_point=detection.bbox.foot_point(),
            confidence=detection.confidence,
            class_id=detection.class_id,
            state=state,
            first_scene_time_ms=entry.first_scene_ms,
            last_scene_time_ms=entry.last_scene_ms,
            instance_id=entry.instance_id,
        )

    def _reap(self, seen, scene_time_ms, monotonic_ms):
        """回收太久沒出現的軌跡，各發一筆 LOST。

        **一定要回收。** 實測本機 id 是持續遞增的（38 分鐘 9492 個），
        不清就是慢性記憶體洩漏。
        """
        lost = []
        for track_id in [t for t in self._entries if t not in seen]:
            entry = self._entries[track_id]
            if monotonic_ms - entry.last_monotonic_ms < self._lost_after_ms:
                continue                      # 還在寬限期，可能只是漏偵測一兩幀
            del self._entries[track_id]
            self.lost_count += 1
            # LOST 沒有新的 bbox 可用 —— 用最後一次的時間，位置留給下游自己
            # 從先前的觀測取。這裡不編造位置。
            lost.append(LocalTrack(
                camera_id=self._camera_id,
                local_track_id=track_id,
                scene_time_ms=scene_time_ms,
                bbox=None,
                foot_point=None,
                confidence=0.0,
                class_id=-1,
                state=TrackState.LOST,
                first_scene_time_ms=entry.first_scene_ms,
                last_scene_time_ms=entry.last_scene_ms,
                instance_id=entry.instance_id,
            ))
        return lost

    @property
    def active_count(self):
        return len(self._entries)
