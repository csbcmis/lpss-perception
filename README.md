# LPSS Perception

多攝影機車輛追蹤與車牌辨識的感知層。偵測、追蹤、車牌辨識、地面座標融合，
結果透過 gRPC 對外提供。

台灣車牌情境設計 —— 包含台灣車牌格式校驗，以及「不使用字母 I 與 O」這條規則
（車牌以 1 與 0 取代，避免混淆）。

## 這個 repo 的範圍

```
攝影機 ──→ [ 本 repo：感知層 ] ──gRPC──→ [ 業務層：另一個專案 ]
             偵測 / 追蹤                    白名單比對 / 判定 / 警報
             車牌辨識 / 地面座標融合          資料庫 / 使用者介面
```

感知層只回答**看到什麼**，不決定**該怎麼辦**。判定規則、白名單、警報邏輯都在
另一側，透過 `proto/lpss.proto` 定義的介面通訊。

## 授權

**AGPL-3.0**（見 `LICENSE`）。本專案使用 Ultralytics YOLO，該套件為 AGPL-3.0
授權，因此整個 Python process 的程式碼與訓練出的權重都在 AGPL 範圍內。

透過 gRPC 與本服務通訊的獨立程式不構成衍生作品 —— 那是 arm's length 的 process
間通訊，與同一 process 內 linking 不同。若你要把 Ultralytics 嵌進自己的閉源產品，
需要向 Ultralytics 取得 Enterprise License。

第三方資料集為 **CC BY 4.0**，署名見 `datasets/ATTRIBUTION.md`。**該署名義務會
延續到用這些資料訓練出的權重**，散布權重時須一併附上。

## 安裝

```bash
pip install -r perception/requirements.txt
```

需要 `ffmpeg` 與 `ffprobe` 在 PATH 中（錄影工具使用，且以 `-c copy` 無損複製
原始位元流 —— 重編碼會破壞小字元細節，而車牌字元在遠距離只有十幾個像素）。

## 模型

模型不在版控內，路徑由環境變數指定：

| 環境變數 | 內容 | 取得方式 |
|---|---|---|
| `VEHICLE_MODEL` | 車輛偵測（PP-YOLOE+，COCO） | 以 PaddleDetection 公開的權重匯出成 ONNX |
| `PLATE_MODEL` | 車牌偵測 `plate-tlprr-v7.onnx` | [lpss-mobile 的 Releases](https://github.com/csbcmis/lpss-mobile/releases) |
| `OCR_MODEL` | 車牌讀字 `ocr-recognition-mil20261111.onnx` | 同上 |
| `OCR_CHARSET` | 讀字字典 `ppocr_keys_v1.txt` | [lpss-mobile](https://github.com/csbcmis/lpss-mobile) 的 `app/src/main/assets/models/` |
| `READABILITY_MODEL` | 可讀性模型（選用） | 未提供；不設定時改用內建的邏輯回歸 |

## 工具

```bash
# 錄製 RTSP 存檔，供之後反覆驗證（現場車流每次不同，固定素材才能比較參數改動）
python perception/tools/record.py --url rtsp://... --camera-id CAM1 --minutes 20

# 量測車牌辨識引擎的字元準確率 vs 字元像素高度
# 輸出「字元要多少 px 才讀得準」的曲線，是攝影機調整的量化依據
python perception/tools/alpr_bench.py --dir <清晰車牌圖目錄>
```

## 測試

```bash
cd perception
python -m pytest
```

I/O 與邏輯刻意分離：multipart 解析、時戳單調性、重連退避、幾何過濾都是純函式，
不需要真實攝影機即可驗證。

## 設定

連線資訊**沒有預設值**，必須由 `--url` 參數或環境變數提供。範例設定見
`perception/calib/site.example.yaml`；實際的校正參數檔已被 `.gitignore` 排除，
因為 homography 對應點會洩漏場地布局。
