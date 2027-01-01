"""車牌字元辨識（PaddleOCR ONNX）。

用 ONNX 而非 paddlepaddle：省下 100 MB+ 的安裝，
onnxruntime 是 MIT，模型本身為 Apache 2.0。

CTC 解碼有兩條容易搞混的規則，錯了不會拋例外、只會安靜地讀錯字元：

  連續相同索引要合併（模型會在多個時間步輸出同一字元）
  但被 blank 隔開的相同索引是兩個字元（車牌 "AA1234" 的兩個 A）

搞反其中一條，所有含重複字元的車牌都會讀錯，而症狀看起來只是「OCR 不準」。
"""

import logging
import os

import cv2
import numpy as np

from .base import MILITARY_PREFIX, PLATE_CHARSET

log = logging.getLogger(__name__)

# PaddleOCR recognition 的輸入高度固定 48
TARGET_HEIGHT = 48

# 斜角拍攝可能使字元橫向壓縮。固定寬高比可減輕變形，並為 CTC 提供足夠的時間步。
# 更換鏡頭後可用 tools/alpr_bench.py 重新驗證。
TARGET_RATIO = 3.0


def build_charset(characters):
    """組出解碼用字元表：blank 在索引 0，末尾補 space。

    這是 PaddleOCR 的慣例。索引錯一格會讓整串字元系統性偏移，
    輸出看起來像亂碼但不會有任何錯誤訊息。
    """
    return [""] + list(characters) + [" "]


def load_charset(path):
    """讀取 PaddleOCR 字典檔並組成字元表。

    ppocr_keys_v1.txt 有 6623 行，加上 blank 與 space 正好對應模型的
    6625 維輸出。維度不符時應立即停止 —— 那表示字典與模型版本不匹配。
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到字典檔：{path}")
    with open(path, "r", encoding="utf-8") as fp:
        chars = [line.rstrip("\n") for line in fp]
    return build_charset(chars)


def preprocess_plate(bgr, height=TARGET_HEIGHT):
    """把車牌裁切轉成模型輸入 (1, 3, H, W)。

    **輸出尺寸固定** height × round(height × TARGET_RATIO)，與輸入的長寬比
    無關，原因見 TARGET_RATIO 的說明。
    輸出尺寸固定也順帶讓寬度的上下界失去意義：極窄的裁切不會小於感受野，
    異常寬的誤檢也不會產生巨大張量。

    回傳 None 表示影像無效。
    """
    if bgr is None or bgr.size == 0:
        return None
    h, w = bgr.shape[:2]
    if h <= 0 or w <= 0:
        return None

    new_w = max(1, int(round(height * TARGET_RATIO)))
    resized = cv2.resize(bgr, (new_w, height), interpolation=cv2.INTER_LINEAR)

    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    # PaddleOCR 的正規化：先到 [0,1] 再映到 [-1,1]
    normalised = (rgb / 255.0 - 0.5) / 0.5
    return np.transpose(normalised, (2, 0, 1))[None]


class CtcDecoder:
    """把模型的逐時間步機率解成字串。

    模型輸出已經過 softmax（ONNX 的輸出節點是 softmax_11.tmp_0），
    因此可直接取 max 當信心值，不需要再做一次 softmax。

    `allowed` 給定時，只有那些字元參與 argmax。用途見 base.PLATE_CHARSET ——
    模型字典有 6625 類（通用中文），車牌只可能是其中 34 種，
    讓 argmax 在 6625 個候選裡挑等於容許它選到不可能的答案。
    """

    def __init__(self, charset, allowed=None):
        self._charset = charset
        self._mask = None
        if allowed is not None:
            mask = np.zeros(len(charset), dtype=bool)
            # **blank（索引 0）一定要留。** 它是 CTC 分隔重複字元的機制，
            # 拿掉會讓 "AA1234" 的兩個 A 合併成一個 —— 而且不會有任何錯誤。
            mask[0] = True
            for i, ch in enumerate(charset):
                if ch in allowed:
                    mask[i] = True
            self._mask = mask

    def decode(self, probs):
        """回傳 (文字, 平均信心值)。

        probs 可為 (T, C) 或 (1, T, C)。信心值只計入實際輸出的字元 ——
        把 blank 也算進去會讓長串 blank 稀釋掉數值，使門檻失去意義。
        """
        arr = np.asarray(probs)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.size == 0 or arr.shape[0] == 0:
            return "", 0.0

        if self._mask is not None and arr.shape[1] == self._mask.size:
            # 不可能的類別壓成 0 再取 max。信心值也隨之變成「在允許範圍內的
            # 最大機率」—— 那才是這個決策實際的把握程度。
            arr = np.where(self._mask, arr, 0.0)

        indices = arr.argmax(axis=1)
        confidences = arr.max(axis=1)

        chars, scores = [], []
        previous = -1
        for index, score in zip(indices, confidences):
            # index != previous：合併連續重複
            # index != 0：跳過 blank（同時讓 blank 成為重複字元的分隔）
            if index != previous and index != 0:
                if index < len(self._charset):
                    chars.append(self._charset[index])
                    scores.append(float(score))
                else:
                    log.warning("索引 %d 超出字元表（%d）—— 字典與模型可能不匹配",
                                index, len(self._charset))
            previous = index

        if not chars:
            return "", 0.0
        return "".join(chars), float(np.mean(scores))

    def decode_detailed(self, probs):
        """與 decode 相同的解碼，另外回傳可讀性用的內部訊號與第二選擇。

        回傳 (文字, 平均信心值, 詳情 dict)。詳情鍵值：
          nchar        輸出字元數
          mean_conf    輸出字元的平均機率（＝decode 的信心值）
          min_conf     輸出字元中最低的機率 —— 「有一個字在猜」平均值看不出來
          min_margin   輸出字元中最小的 top1-top2 差
          max_ent      輸出字元時間步的最大熵（在允許字元內重新歸一）
          mean_ent     同上取平均
          max_pblank   輸出字元時間步中 blank 的最大機率（該不該多／少一個字）
          blank_ratio  全部時間步中 argmax 為 blank 的比例
          alternatives 把某一位換成次高字元（次高是 blank 則刪掉那一位）後的
                       牌號清單，未正規化 —— 業務層拿去比對
        文字為空時詳情為 None。這些訊號怎麼變成分數見 alpr/readability.py。
        """
        arr = np.asarray(probs, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.size == 0 or arr.shape[0] == 0:
            return "", 0.0, None

        if self._mask is not None and arr.shape[1] == self._mask.size:
            arr = np.where(self._mask, arr, 0.0)

        indices = arr.argmax(axis=1)
        top1 = arr.max(axis=1)
        # 次高：把 top1 壓成 0 再取 max
        second = arr.copy()
        second[np.arange(len(indices)), indices] = 0.0
        indices2 = second.argmax(axis=1)
        top2 = second.max(axis=1)
        # 熵在允許字元內重新歸一 —— 遮罩後每列總和不再是 1
        norm = arr / np.maximum(arr.sum(axis=1, keepdims=True), 1e-9)
        entropy = -(norm * np.log(norm + 1e-12)).sum(axis=1)

        emitted = []
        previous = -1
        for t, index in enumerate(indices):
            if index != previous and index != 0 and index < len(self._charset):
                emitted.append(t)
            previous = index
        if not emitted:
            return "", 0.0, None

        chars = [self._charset[indices[t]] for t in emitted]
        text = "".join(chars)
        steps = np.array(emitted)
        alternatives = []
        for k, t in enumerate(steps):
            alt_index = indices2[t]
            alt_char = "" if alt_index == 0 else (
                self._charset[alt_index] if alt_index < len(self._charset) else None)
            if alt_char is None:
                continue
            alt = text[:k] + alt_char + text[k + 1:]
            if alt and alt != text and alt not in alternatives:
                alternatives.append(alt)

        detail = {
            "nchar": len(emitted),
            "mean_conf": float(top1[steps].mean()),
            "min_conf": float(top1[steps].min()),
            "min_margin": float((top1[steps] - top2[steps]).min()),
            "max_ent": float(entropy[steps].max()),
            "mean_ent": float(entropy[steps].mean()),
            "max_pblank": float(arr[steps, 0].max()),
            "blank_ratio": float((indices == 0).mean()),
            "alternatives": alternatives,
        }
        return text, detail["mean_conf"], detail


class PaddleOcrRecognizer:
    """PaddleOCR ONNX 字元辨識。輸入車牌裁切，輸出文字。"""

    def __init__(self, model_path, charset_path):
        import onnxruntime as ort

        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"找不到模型：{model_path}")
        self._charset = load_charset(charset_path)
        self._session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        # 輸出限制在車牌可能出現的 34 個字元加軍牌前綴 —— 見 base.PLATE_CHARSET、
        # MILITARY_PREFIX。切換權重時使用 OCR_MODEL。
        self._decoder = CtcDecoder(self._charset, allowed=PLATE_CHARSET | {MILITARY_PREFIX})

        n_classes = self._session.get_outputs()[0].shape[-1]
        if isinstance(n_classes, int) and n_classes != len(self._charset):
            raise ValueError(
                f"字典大小 {len(self._charset)} 與模型輸出 {n_classes} 不符，"
                f"版本不匹配會讓字元系統性偏移")
        log.info("OCR 就緒：%s（字元表 %d）",
                 os.path.basename(model_path), len(self._charset))

    def read_text(self, plate_bgr):
        """辨識單張車牌裁切，回傳 (文字, 信心值)。失敗時回 ("", 0.0)。"""
        tensor = preprocess_plate(plate_bgr)
        if tensor is None:
            return "", 0.0
        try:
            out = self._session.run(None, {self._input: tensor})[0]
        except Exception as exc:
            log.warning("OCR 推論失敗：%s", exc)
            return "", 0.0
        return self._decoder.decode(out)

    def read_text_detailed(self, plate_bgr):
        """辨識單張車牌裁切，回傳 (文字, 信心值, 詳情)。

        詳情見 CtcDecoder.decode_detailed；失敗時回 ("", 0.0, None)。
        read_text 保留給工具與既有呼叫端，線上路徑用這個。
        """
        tensor = preprocess_plate(plate_bgr)
        if tensor is None:
            return "", 0.0, None
        try:
            out = self._session.run(None, {self._input: tensor})[0]
        except Exception as exc:
            log.warning("OCR 推論失敗：%s", exc)
            return "", 0.0, None
        return self._decoder.decode_detailed(out)
