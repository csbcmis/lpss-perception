"""每支攝影機各自的感知層：偵測 → 追蹤 → 正規化的 LocalTrack。

Phase 2。承接 `capture/` 的畫面，往下只吐 `LocalTrack`，**不做融合、不做 OCR、
不做地面投影**。

    capture/           perceive/                      （後面的 Phase）
    LatestFrame  →  Detector → Adapter → LocalTrack  →  Fusion / OCR

## 這一層存在的理由：一條可以換掉追蹤器的接縫

追蹤器對小而快的目標（例如機車）可能較差，需要能換不同的實作來比較。舊架構把偵測、追蹤、融合、發布
全綁在一個 `CameraThread` 裡，要換追蹤器等於動整條鏈。

所以這裡把界線畫在 `LocalTrack`：**融合層只認這個結構，不知道底下是 boxmot 的哪一套、
ByteTrack 還是別的**。將來要換，只換 `tracker_adapter.py`。

## 每支攝影機必須獨立

`camera_worker.py` 一支攝影機一個實例，各自持有獨立的 capture、追蹤器、
畫面狀態。**不共用追蹤器實例** —— ultralytics 的追蹤狀態掛在模型實例上，
兩支攝影機交錯餵進同一個實例會把兩邊的軌跡混在一起。

舊系統的 global_id 每 0.2 秒跳一號就是共用狀態造成的，這裡從結構上避免。
"""
