"""用 boxmot 的追蹤器取代 ultralytics 內建的那一套。

## 為什麼要能換

boxmot 把 ByteTrack、OC-SORT、BoT-SORT、DeepOCSORT、StrongSORT 等放在同一個
介面後面，換一個字串就換一套。**目的是量測而不是期待它比較好。**
短命軌跡可能來自偵測器沒看到、斷 id 或車種改變，只有斷 id 是追蹤器的責任。要判斷「換掉有沒有用」只能在同一段畫面上跑兩套比數字，
而不是靠印象。

## 授權

boxmot 是 AGPL-3.0，與本 repo 相同（本 repo 因 ultralytics 已是 AGPL）。
C# 側走 gRPC 獨立 process，不受影響 —— 見 CLAUDE.md 的授權邊界第 1 條。

## 權重

`bytetrack` / `ocsort` / `sfsort` **不需要 ReID 權重**，直接可用。
其餘（botsort、deepocsort、strongsort…）需要，而執行環境不一定連得到
GitHub releases，所以那些必須先把權重準備好再指定路徑。
"""

import logging

import numpy as np

log = logging.getLogger("perceive.boxmot")

# 不需要 ReID 權重的追蹤器 —— 只有這些能在沒有額外檔案的情況下直接跑
NO_REID = ("bytetrack", "ocsort", "sfsort")


def _registry():
    """取出 boxmot 的 `create_tracker` 與 `get_tracker_config`。

    **版本不對時要講得出是版本不對。** boxmot 22.0.0 的 wheel 裡
    `boxmot/__init__.py` 仍寫著 `__version__ = "19.0.0"`（上游忘了改），
    照著它釘版本就會裝到 19.0.0 —— 一個 API 完全不同的版本，症狀是
    `No module named 'boxmot.trackers.registry'`，而那句話完全看不出
    「你裝錯版本了」。實際踩過（2026-08-18）。

    **這不是備援。** 照樣拋、照樣讓服務起不來，只是把錯誤講清楚。
    """
    try:
        from boxmot.trackers.registry import create_tracker, get_tracker_config
    except ImportError as exc:
        try:
            from importlib.metadata import version
            installed = version("boxmot")
        except Exception:                       # noqa: BLE001 - 查不到就照實說
            installed = "查不到"
        raise ImportError(
            f"boxmot 的 API 對不上：裝的是 {installed}，需要 22.0.0。"
            "（19.0.0 沒有 trackers.registry，create_tracker 與 "
            "get_tracker_config 都在那個模組裡。）"
            "注意 boxmot.__version__ 不可信 —— 22.0.0 的 wheel 裡寫的是 "
            "19.0.0，要查版本請用 importlib.metadata.version('boxmot')。"
        ) from exc
    return create_tracker, get_tracker_config


# boxmot 22.0.0 的 bytetrack 把每一條結束的軌跡 `extend` 進 `removed_stracks` 且
# 永不清空（botsort 版本是 deque(maxlen=100)），每小時約 300 條軌跡就是一條
# 永遠長大的 list，而且每幀 sub_stracks 都會掃它一遍。照 botsort 的做法留最近 100 條
# —— 它的用途只是「剛移除的軌跡不要被 lost 再撿回來」，更舊的沒有意義。
REMOVED_TRACKS_KEEP = 100


class BoxmotTracker:
    """把偵測結果餵給 boxmot，回傳「加上 track id 的偵測」。

    輸入輸出刻意與 ultralytics 的 `model.track()` 對齊，讓上層只需要換一個
    分支就能切回去 —— 換不回去的整合不叫可比較。
    """

    def __init__(self, name="bytetrack", device="cpu", reid_weights=None,
                 half=False):
        """**沒有 frame_rate 參數，那是刻意的。**

        `create_tracker()` 收不了它（去看 boxmot/trackers/registry.py 的簽名），
        參數會被安靜吃掉。原本這裡收了一個 `frame_rate=15` 並印進 log ——
        而 boxmot 自己那行印的是 `frame_rate=30`。兩個數字擺在一起才看得出
        我印的是假的，而 `max_age` 正是從它算出來的
        （`frame_rate/30 × track_buffer`），差一倍。

        要真的改成 15 得走 `evolve_param_dict` 整份覆寫參數。目前不改 ——
        30 對應到實際 15 fps 等於軌跡多滑行 2 秒，對「少斷軌」有利。
        **但 log 必須印實際生效的值，不是我希望的值。**
        """
        create_tracker, get_tracker_config = _registry()

        self.name = name
        if name not in NO_REID and reid_weights is None:
            raise ValueError(
                f"{name} 需要 ReID 權重，但沒有提供路徑。"
                f"不需要權重的有：{'、'.join(NO_REID)}。"
                "執行環境不一定連得到 GitHub releases，權重要先準備好。")

        kwargs = {}
        if reid_weights is not None:
            from pathlib import Path
            kwargs["reid_weights"] = Path(reid_weights)
        self._tracker = create_tracker(
            name, tracker_config=get_tracker_config(name),
            device=device, half=half, **kwargs)
        # **印實際生效的值。** 從建好的追蹤器身上取，不是從參數取 ——
        # 從參數取就會重演「印 15、實際跑 30」那件事。
        # **只印與 boxmot 自己那行一致的欄位。** boxmot 在建構時會先印一整份
        # 設定，而它印的 `det_thresh=0.3` 與物件上的 `det_thresh=0.6` 對不起來
        # （它印的是另一個東西）。跟著印只會製造第二個看不懂的矛盾。
        log.info("boxmot 追蹤器：%s（device=%s，max_age=%s 幀，min_hits=%s）",
                 name, device,
                 getattr(self._tracker, "max_age", "?"),
                 getattr(self._tracker, "min_hits", "?"))

    def _trim_removed(self):
        """見 REMOVED_TRACKS_KEEP。只處理 list（bytetrack）；deque 的後端自己有上限。"""
        removed = getattr(self._tracker, "removed_stracks", None)
        if isinstance(removed, list) and len(removed) > REMOVED_TRACKS_KEEP:
            del removed[:-REMOVED_TRACKS_KEEP]

    def update(self, boxes, scores, class_ids, frame):
        """回傳 `[(box, score, class_id, track_id)]`.。

        `boxes` 是 Nx4 的 xyxy。**沒有配到 id 的偵測不會回傳** ——
        那是 boxmot 的語意（軌跡要確認才給 id），與 ultralytics 一致。
        """
        if len(boxes) == 0:
            # 空的一幀也要餵進去，追蹤器才會推進它的年齡與預測
            self._tracker.update(np.empty((0, 6), dtype=float), frame)
            self._trim_removed()
            return []

        dets = np.column_stack([
            np.asarray(boxes, dtype=float).reshape(-1, 4),
            np.asarray(scores, dtype=float).reshape(-1),
            np.asarray(class_ids, dtype=float).reshape(-1),
        ])
        tracks = np.asarray(self._tracker.update(dets, frame))
        self._trim_removed()
        if tracks.size == 0:
            return []

        out = []
        for row in tracks:
            # 欄位：x1, y1, x2, y2, id, conf, cls, det_ind
            out.append((
                (float(row[0]), float(row[1]), float(row[2]), float(row[3])),
                float(row[5]),
                int(row[6]),
                int(row[4]),
            ))
        return out
