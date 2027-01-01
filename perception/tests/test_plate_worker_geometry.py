"""讀牌 worker 的幾何過濾座標系測試。

**這是因為辨識數歸零才寫的。** 第一次部署時，讀牌 60 秒的統計是
「辨識 0／幾何過濾 166」——車牌偵測明明找到了候選，卻全部被幾何過濾擋掉。

兩個獨立的錯，任一個都足以讓辨識歸零，而**症狀完全一樣**（log 只顯示
幾何過濾很多），從結果分不出是哪一個：

1. 座標系不一致：車牌偵測跑在**裁切**上，回傳的是裁切內座標；
   卻拿**原圖**座標的車輛框去比中心點，必定落在框外。
2. `is_plausible_plate` 的第三個位置參數是 `min_aspect` 不是 `frame_height`。
   傳 1080 進去，等於要求長寬比落在 1080～2.8 之間。

這幾條測試釘住「裁切座標配裁切範圍」這件事。
"""

from alpr.gating import is_plausible_plate


def test_裁切座標的車牌框配裁切範圍會通過():
    """典型情形：200x150 的車輛裁切，車牌在下半部，長寬比約 2.3。"""
    crop_w, crop_h = 200, 150
    plate_box = (70, 110, 140, 140)          # 70x30，長寬比 2.33
    verdict = is_plausible_plate(plate_box, (0, 0, crop_w, crop_h))
    assert verdict.ok, verdict.reason


def test_拿原圖座標的車輛框會被誤擋():
    """**這就是實際發生的 bug。** 同一個車牌框，換成原圖座標的車輛框就掛掉。"""
    plate_box = (70, 110, 140, 140)          # 裁切內座標
    vehicle_box_in_frame = (800, 500, 1000, 650)   # 原圖座標
    verdict = is_plausible_plate(plate_box, vehicle_box_in_frame)
    assert not verdict.ok
    assert "落在車輛框外" in verdict.reason


def test_第三個位置參數是min_aspect不是frame_height():
    """傳 frame_height 進去等於要求長寬比 >= 1080，全部擋掉。"""
    crop_bounds = (0, 0, 200, 150)
    plate_box = (70, 110, 140, 140)

    assert is_plausible_plate(plate_box, crop_bounds).ok
    # 把 1080 當第三個參數傳（就是原本的寫法）
    wrong = is_plausible_plate(plate_box, crop_bounds, 1080)
    assert not wrong.ok
    assert "長寬比" in wrong.reason


def test_車身文字仍然要被擋掉():
    """幾何過濾存在的理由 —— 實測模型會把車門的多行電話號碼框成車牌。"""
    crop_bounds = (0, 0, 200, 150)
    door_text = (40, 60, 80, 117)            # 40x57，長寬比 0.70
    verdict = is_plausible_plate(door_text, crop_bounds)
    assert not verdict.ok
