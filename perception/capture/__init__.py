"""新的擷取層。

重寫的第一塊。與舊的 `edge/` 並存且互不影響 —— 舊的還在跑，這裡不動它。

三個構成要素，各自只做一件事：

    frame.py        Frame 的資料結構與**時鐘語意**
    store.py        LatestFrameStore（capacity=1）
    pyav_source.py  Capture Worker

設計上的硬規則寫在各檔案的 docstring 裡，其中最重要的兩條：

1. Capture Worker 唯一的工作是 read → replace，**不得**出現偵測、追蹤、
   編碼、發布、資料庫等任何其他工作。
2. **不使用 FIFO Queue。** 這是即時系統，不是離線影片處理 —— Consumer 慢的時候
   要丟掉舊畫面，不是排隊等著處理幾秒前的東西。
"""
