"""車牌裁切的可讀性分數：OCR 這張是不是在猜。

為什麼不用信心值：信心值是逐字元機率的**平均**，對「模型自信地猜錯」沒有
鑑別力 —— 反光、色偏、部分遮擋的牌，模型照樣給出 0.97~0.99。多幀一致率
也擋不到：同一個模型看同一台車的連續幀會一起錯，八幀一致率照樣 1.0。

有鑑別力的是解碼內部的分布形狀（逐字元**最低**機率、top1-top2 差、熵、blank
機率）加上裁切尺寸。以人工標記資料離線擬合邏輯回歸。

* 負樣本：人工標「看不清」、且另一個獨立 VLM 盲讀也讀不出或讀不一致；正樣本：人工核對讀對。
* 業務層以 `readability < 門檻` 擋（可讀性 = 1 - 不可讀機率）。

門檻由業務層設定。更換模型或攝影機後需重新擬合，訓練影像不隨程式碼散布。
"""
import math

# 與 CtcDecoder.decode_detailed 回傳的鍵一一對應；h、w 是裁切影像的像素高寬
FEATURES = ("nchar", "mean_conf", "min_conf", "min_margin", "max_ent",
            "mean_ent", "max_pblank", "blank_ratio", "h", "w")

# 邏輯回歸權重（原始特徵尺度，已把標準化折進去）。正值 → 越大越不可讀。
WEIGHTS = {
    "nchar": 0.258950,
    "mean_conf": -15.214266,
    "min_conf": -0.439140,
    "min_margin": 1.570533,
    "max_ent": 3.752813,
    "mean_ent": 12.758279,
    "max_pblank": -5.675039,
    "blank_ratio": -0.925241,
    "h": -0.068718,
    "w": -0.098944,
}
BIAS = 20.368910

# 權重版本，隨 readability 一起送出（proto readability_model）。**改權重就要改版本**——
# 業務層存下來，重擬合時才分得出哪些歷史分數是哪一版算的。格式：擬合日期＋序號。
MODEL_VERSION = "2026-09-07a"


def unreadable_probability(features):
    """回傳不可讀機率 0.0~1.0。features 缺鍵時視為 0。"""
    z = BIAS + sum(WEIGHTS[k] * float(features.get(k, 0.0)) for k in FEATURES)
    # 防溢位：z 超出 ±40 時 exp 會 overflow，直接夾到端點
    if z > 40:
        return 1.0
    if z < -40:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def readability(features, height, width):
    """回傳可讀性 0.0~1.0，越高越可信。

    height／width 為送進 OCR 的裁切影像像素尺寸（不是重採樣後的模型輸入）。
    """
    merged = dict(features)
    merged["h"] = float(height)
    merged["w"] = float(width)
    # 0.0 是合法分數（極度不可讀，1 - p 下溢）。「有沒有算」由 proto 的 optional
    # 欄位有無設定表達，不拿分數當 sentinel —— 上線首日曾把 0.0 當成「未提供」
    # 放行，13 px 的牌實際印出 0.00 才發現。
    return 1.0 - unreadable_probability(merged)
