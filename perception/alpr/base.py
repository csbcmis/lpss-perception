"""車牌字串的正規化與格式判定。

**這裡只有純函式，沒有引擎抽象。** 曾經有一組 `PlateReader` / `PlateResult`
定義「可替換的 OCR 介面」，但實際路徑從來沒有走過它 ——
`alpr/ocr.py` 的 `PaddleOcrRecognizer` 直接回 `(文字, 信心值)`，
由 `edge/worker.py` 自己呼叫 `normalize_plate`。留著兩套概念會讓下一個換
OCR 的人以為實作那個介面就會生效，而 runtime 根本不吃。2026-08-20 移除。

正規化與格式判定放在這裡，是因為不論哪個引擎都需要，且必須一致。
"""

import re

# 台灣車牌不使用字母 I 與 O，正是為了避免與數字 1、0 混淆。
# 因此 OCR 讀到 I/O 一律視為誤判並轉回數字，這個轉換是安全的。
# 只列大寫 —— normalize_plate 會先 upper() 再套用此表。
_CONFUSION = str.maketrans({"I": "1", "O": "0"})

# 車牌可能出現的全部字元：0-9 與 A-Z 扣掉 I、O，共 34 種。
# 第三方的台灣車牌**字元**資料集用的正是 34 類，獨立驗證了這條規則。
#
# 用途是把 OCR 的輸出空間限制在這裡 —— 現行模型的字典有 6625 類（通用中文），
# 解碼時 argmax 會在那 6625 個候選裡挑，等於讓模型有機會選到不可能的答案。
PLATE_CHARSET = frozenset("0123456789ABCDEFGHJKLMNPQRSTUVWXYZ")

# 軍用牌的牌面前綴（`軍A99999`）。解碼允許集合是 PLATE_CHARSET 加這一個字，
# normalize_plate 只保留**開頭**的它 —— 2026-11 OCR 微調後認得「軍」，
# 不認得時「軍」會被讀成多一碼英數（例如 軍A12345 讀成 BA12345）。
MILITARY_PREFIX = "軍"

_NON_ALNUM = re.compile(r"[^A-Za-z0-9]")

# 已知的台灣車牌格式。用於標記 format_ok，不用於過濾 —— 不符合格式的仍然回傳，
# 由上層決定要不要採用。
#
# ── 這份表是**量出來的，不是查資料查來的** ──────────────────────────
#
# 前一版是照網路資料手寫的七條，拿人工確認的正解去驗，有一部分真車牌被判成
# 格式錯誤。格式表少一種，那一類車的讀值就會被下游當成格式不符，
# 而症狀看起來像「OCR 讀錯」，不會有人想到是格式表的問題。
#
# 新增車牌型式時，需重新驗證格式表。
#
# 只收錄樣本數足夠的 15 種。零星型式刻意不收：其中 `9999`、`999`、`AAA` 這類
# 幾乎確定是輸入雜訊，收進來會讓格式檢查失效 —— OCR 讀出的任何殘缺
# 字串都會被判成「格式正確」，那比漏掉幾台車糟得多。漏掉的方向是少抓不是誤報。
#
# **不要「簡化」成分段通則。** 看起來像「一段英文＋一段數字」，實際不是：
# `A9A999` 是英數交錯的真實型式。照分段通則寫會把這一類全部判錯。
#
# 軍用牌（`軍A99999`）樣本數不到門檻，但 OCR 讀得出「軍」而另外收：
# 不收的話讀出「軍A99999」會被判格式不符。
_PATTERNS = [
    re.compile(r"^軍[A-Z]\d{5}$"),         # 軍用牌（見上）
    re.compile(r"^[A-Z]{3}\d{4}$"),        # 汽車 2012 年起 AAA-1234
    re.compile(r"^\d{3}[A-Z]{3}$"),        # 機車 123-AAA
    re.compile(r"^[A-Z]{3}\d{3}$"),        # 機車 AAA-123
    re.compile(r"^[A-Z]{2}\d{4}$"),        # 汽車舊制 AA-1234
    re.compile(r"^\d{4}[A-Z]{2}$"),        # 汽車舊制 1234-AA
    re.compile(r"^[A-Z]\d[A-Z]\d{3}$"),    # 英數交錯，見上方警告
    re.compile(r"^\d{4}[A-Z]\d$"),         # 短碼段英數混合
    re.compile(r"^[A-Z]\d{5}$"),
    re.compile(r"^\d[A-Z]{2}\d{3}$"),
    re.compile(r"^\d[A-Z]\d{4}$"),
    re.compile(r"^\d{3}[A-Z]{2}$"),
    re.compile(r"^\d{3}[A-Z]\d$"),
    re.compile(r"^[A-Z]{2}\d{3}$"),        # 機車舊制 AA-123
    re.compile(r"^[A-Z]\d{4}$"),
    re.compile(r"^[A-Z]{2}\d{5}$"),
]

MIN_LEN = 5
MAX_LEN = 8


def normalize_plate(text):
    """把 OCR 原始輸出轉成可比對的標準形式。

    去除分隔符與空白、轉大寫、修正 I/O 混淆。回傳空字串表示無可用內容。
    開頭的「軍」保留（見 MILITARY_PREFIX），其他位置的中文照樣去掉。
    """
    if not text:
        return ""
    cleaned = _NON_ALNUM.sub("", text).upper()
    if not cleaned:
        return ""
    prefix = MILITARY_PREFIX if text.lstrip().startswith(MILITARY_PREFIX) else ""
    return prefix + cleaned.translate(_CONFUSION)


def is_known_format(plate):
    """判斷正規化後的牌號是否符合已知台灣車牌格式。"""
    if not plate or not (MIN_LEN <= len(plate) <= MAX_LEN):
        return False
    return any(p.match(plate) for p in _PATTERNS)


def is_plausible(plate):
    """寬鬆可用性判定：長度合理、僅含英數、至少有一個數字。

    格式表之外的車牌（外交、軍用、新制）仍應通過這一關進入後續比對。
    """
    if not plate or not (MIN_LEN <= len(plate) <= MAX_LEN):
        return False
    if not plate.isalnum():
        return False
    return any(c.isdigit() for c in plate)
