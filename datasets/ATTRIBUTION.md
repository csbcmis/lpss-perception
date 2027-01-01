# 第三方資料集署名

本專案使用的外部資料集皆為 **CC BY 4.0** 授權 —— 允許商業使用與修改，
**但要求標示原作者**。以下署名為授權條件，不可移除。

## taiwan-license-plate-recognition-research-tlprr

- 作者：JackResearch0
- 授權：CC BY 4.0
- 來源：https://universe.roboflow.com/jackresearch0/taiwan-license-plate-recognition-research-tlprr
- 使用版本：v7（`extreme-detection-v1`）
- 內容：車牌框偵測，單一類別 `plate`
- 規模：3360 張原圖，展開 augmentation 後 19488 張（train 18816 / valid 497 / test 175）
- 原作者回報指標：mAP@50 99.05% / precision 98.58% / recall 98.37%
- 用途：訓練車牌框偵測模型

## 尚未使用（評估中）

以下兩個資料集在評估清單內，若日後採用需一併在此署名：

- **taiwan-license-plate-char-recognition-research**（JackResearch0，CC BY 4.0，36 類、782 張）
- **high-precision-taiwan-license-plate-number-recognition**（jackresearch3，CC BY 4.0，34 類、419 張，mAP@50 85.0%）

`high-precision` 的 34 類正好是 36 減去 I 與 O，與台灣車牌不使用這兩個字母的規則一致。

## 授權注意事項

- CC BY 4.0 的署名義務會延續到**用這些資料訓練出的模型權重**，以及散布權重的任何情況。
- Roboflow **免費 Public 方案要求上傳的資料集與模型必須公開**。因此現場影像
  **絕不可上傳到 Roboflow 免費方案**做標註 —— 那會使敏感影像成為公開資料集。
  自有資料一律用本地工具標註（CVAT、labelImg）。
