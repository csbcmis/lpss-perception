"""單支攝影機的處理流程。

一支攝影機一個 worker：偵測 → 追蹤 → 讀牌閘門 → 車牌偵測 → 幾何過濾 →
字元辨識 → 多幀投票，輸出可供 gRPC 發布的觀測。

**偵測器以函式注入，worker 不直接依賴 ultralytics。** 這讓整條決策鏈能用
假偵測器完整驗證，不必載入模型也不必連攝影機；真正需要實跑的只有模型
準確率本身。

兩個短路條件是效能與正確性的關鍵，錯了不會有錯誤訊息：
  閘門擋下 → 不做車牌偵測（那是整條鏈最貴的一步）
  幾何過濾沒過 → 不送 OCR（否則車身文字會被當成車牌讀出來）

任何單一環節拋例外都只影響該台車的該一幀 —— 模型偶發失敗不該讓整支
worker 掉線，那會讓一支攝影機的問題擴散成全線中斷。
"""

import logging
import threading
from dataclasses import dataclass
from typing import Optional

from alpr.aggregate import PlateVote, TrackAggregator
from alpr.base import is_known_format, normalize_plate
from alpr.readability import MODEL_VERSION as LR_READABILITY_VERSION, readability
from alpr.gating import ReadGate, is_plausible_plate
from region import bbox_ground_anchor

log = logging.getLogger(__name__)

# 車牌高度中約 60% 為字元高度（台灣車牌的字元佔比）
CHAR_HEIGHT_RATIO = 0.6

# 裁切車輛時的邊界外擴比例，避免車牌剛好貼在框邊被切掉
CROP_PADDING_RATIO = 0.05

# 車牌框與車輛裁切邊界的最小距離（px），貼到邊視為被截斷、該幀不投票。
# 裁切已外擴 5%，完整可見的車牌不會貼到邊 —— 貼邊幾乎確定是車牌超出
# 車輛偵測框、被裁切邊界截住。
TRUNCATION_MARGIN_PX = 2


@dataclass
class VehicleObservation:
    """單一車輛在某一幀的觀測結果，供 gRPC 發布與監看疊圖使用。"""

    camera_id: str
    local_track_id: int
    vehicle_class: int
    box: tuple                      # 原始影像座標 (x1, y1, x2, y2)
    timestamp_ms: int

    gated: bool = False             # 被讀牌閘門擋下（車輛過小或過近）
    gate_reason: str = ""

    plate: str = ""                 # 多幀投票後的結果 —— 這才是系統採用的答案
    plate_confidence: float = 0.0
    sample_count: int = 0
    agreement: float = 0.0

    # 字元高度。有投票結果時，**必定與 plate_crop 是同一筆樣本** ——
    # 這一條是硬要求，見 _fill_vote。
    char_height_px: float = 0.0
    below_threshold: bool = False   # 字元高度低於可辨識門檻
    format_ok: bool = False         # 投票結果是否符合已知台灣車牌格式

    # 這一幀 OCR 的原始輸出，僅供監看與診斷 —— 它會逐幀跳動，
    # 不可拿來當結果。分開存是為了讓現場能看出投票修掉了什麼。
    frame_plate: str = ""
    frame_confidence: float = 0.0
    frame_raw_text: str = ""        # 未正規化，供事後分析誤判來源
    readability: Optional[float] = None  # 最佳樣本的可讀性 0~1，None＝未算
    readability_model: Optional[str] = None  # 算出上面分數的模型版本（CNN 檔名版本或 LR 常數），業務層存下來
    plate_alternatives: tuple = ()  # 最佳樣本的 OCR 第二選擇牌號，業務層比對用

    # 車牌裁切影像（BGR）。警衛核對用的證據，發布時才編成 JPEG。
    plate_crop: Optional[object] = None

    # 車輛全身裁切影像（BGR），與 plate_crop 同一筆最佳樣本。
    # ReID 資料收集用（車牌是免費的跨鏡身分標籤）。只由 _fill_vote 填 ——
    # 沒有投票結果時保持 None，業務層收到空 bytes 就知道這筆沒有。
    vehicle_crop: Optional[object] = None

    # 車牌框，**原始影像座標**（x1, y1, x2, y2），與 box 同一個座標系。
    # 偵測是在車輛裁切內做的，所以存進來之前要加回裁切原點 ——
    # 漏加的症狀是框全部擠在畫面左上角，log 上完全看不出來。
    # 沒讀到車牌時是 None。業務層用它在全景圖上標出牌面。
    plate_box: Optional[tuple] = None

    # 佐證用的最佳樣本幀與框，**與 plate_crop／vehicle_crop 同一筆樣本**。
    # 只由 _fill_vote 填。box／plate_box 是「這一幀」的（監看疊圖用，逐幀動），
    # evidence_* 是「最佳樣本那一幀」的（發布與佐證圖用）—— 兩組不可混用：
    # 拿 evidence 框畫 HUD 會讓框凍在原地，拿當下框畫佐證圖會回到
    # 「小圖與大圖不同時刻」的老問題。
    evidence_frame: Optional[object] = None
    evidence_vehicle_box: Optional[tuple] = None
    evidence_plate_box: Optional[tuple] = None
    evidence_timestamp_ms: int = 0


# 「這一幀沒看到」不等於離場：boxmot 的 max_age 允許同一 ID 在漏檢後接回
# （bytetrack 預設 30 幀），立刻丟棄會把該車的 OCR 票數、最佳裁切全部歸零，
# 車輛反覆從樣本 1 重新累積、到不了業務層的最低樣本門檻 —— 安靜漏報
# （外部審查 #4，2026-08-27）。
#
# 寬限必須**大於 max_age 換算成時間的最壞情況**：30 幀 ÷ 最低實際幀率。
# 以約 7.6 fps 計是 3.9 秒 ——
# 原本的 3 秒在 3~3.9 秒的漏檢窗口仍會先清票、tracker 再用同 ID 接回，
# 原 bug 重演（外部審查複查 P1）。5 秒涵蓋到 6 fps。
# 換算方向是「幀數 ÷ 最低幀率」不是「秒 × 幀率」—— 幀率越低同一個
# max_age 撐得越久，第一版註解把方向搞反了。
DEPART_GRACE_MS = 5000


class CameraWorker:
    """單支攝影機的處理器。

    detect_vehicles(frame) -> [{track_id, box, class_id, confidence}, ...]
    detect_plates(crop)    -> [{box, confidence}, ...]（座標相對於 crop）
    ocr.read_text(image)   -> (文字, 信心值)
    """

    def __init__(self, camera_id, detect_vehicles, detect_plates=None,
                 ocr=None, gate=None, aggregator=None, region=None,
                 readability_scorer=None):
        self.camera_id = camera_id
        self._detect_vehicles = detect_vehicles
        self._detect_plates = detect_plates
        self._ocr = ocr
        # 可讀性：有影像模型（alpr/readability_cnn.CnnReadability）就用它看牌面，
        # 沒有就退回 OCR 內部訊號的邏輯回歸。版本字串隨分數送出，業務層靠它切資料。
        self._readability_scorer = readability_scorer
        self.readability_model = (readability_scorer.model_version if readability_scorer
                                  else LR_READABILITY_VERSION)
        # 保留原始參考：關閉讀牌後還要能再開回來，重新載入模型太慢
        self._plate_detector = detect_plates
        self._ocr_engine = ocr
        # 關注區域：這支該不該管畫面上的這個位置（業務意圖，不是幾何能力）。
        # None 表示不過濾 —— **沒設定時全部保留，不是全部丟棄**，
        # 否則設定漏掉會讓整支攝影機安靜地什麼都不回報。
        self._region = region
        # 設定由 gRPC 執行緒改、由攝影機執行緒讀。只換整個物件參考
        # （不就地改多邊形），因此讀取端永遠拿到一個一致的區域，
        # 不會讀到改到一半的頂點清單。
        self._settings_lock = threading.Lock()
        self._gate = gate or ReadGate()
        self._aggregator = aggregator or TrackAggregator()
        # track_id -> 最後一次在畫面上看到的 timestamp_ms（離場寬限期用）
        self._last_seen = {}
        self.stats = {"frames": 0, "vehicles": 0, "gated": 0,
                      "plates": 0, "filtered": 0, "ocr_reads": 0,
                      # 落在關注區域外而被丟棄的次數（例如道路旁停放的車）。
                      # 必須看得到：畫面上沒有框時，這個數字是分辨
                      #「路上沒車」與「區域畫錯了」的唯一依據。
                      "outside_roi": 0,
                      # 車牌貼到裁切邊界而不投票的幀數（截斷閘門）
                      "truncated": 0}

    @property
    def active_track_count(self):
        """目前仍累積樣本的車輛數。"""
        return len(self._aggregator.active_tracks())

    def process(self, frame, timestamp_ms):
        """處理單一影格，回傳所有車輛的觀測。"""
        self.stats["frames"] += 1
        try:
            vehicles = self._detect_vehicles(frame) or []
        except Exception as exc:
            log.warning("[%s] 車輛偵測失敗：%s", self.camera_id, exc)
            return []

        height = frame.shape[0]
        vehicles = self._within_region(vehicles, frame.shape)
        observations = [self._observe(frame, v, height, timestamp_ms)
                        for v in vehicles]
        self.stats["vehicles"] += len(observations)
        self._release_departed(vehicles, timestamp_ms)
        return observations

    def apply_settings(self, reads_plates=None, region=None):
        """在執行期更換操作性設定。由 gRPC 執行緒呼叫。

        管理者在管理端改完就該立刻生效，不必重啟服務 —— 重啟會中斷所有攝影機
        的追蹤狀態，為了改一個區域付這個代價不合理。

        region 傳 None 表示不變更；要清除區域請傳 False。**兩者必須分得開** ——
        混在一起會讓「沒有指定」被當成「清除」，而清除的症狀（全部保留）
        與正常狀態相同，發現不了。
        """
        with self._settings_lock:
            if reads_plates is not None:
                # 關閉讀牌就把偵測器與 OCR 一起拿掉，不是只跳過呼叫 ——
                # 保留參考會讓「已關閉」在程式其他地方看起來仍是啟用
                if reads_plates:
                    self._detect_plates = self._plate_detector
                    self._ocr = self._ocr_engine
                else:
                    self._detect_plates = None
                    self._ocr = None
            if region is not None:
                self._region = None if region is False else region

    def in_region(self, anchor, resolution=None):
        """著地點是否在關注區域內。沒有設定區域時一律 True。

        **不累計 outside_roi**：這個方法給疊圖用，同一台車每幀都會問一次，
        計進統計會讓數字變成「幀數」而不是「被排除的觀測數」。
        """
        with self._settings_lock:
            region = self._region
        return region is None or region.contains(anchor, resolution)

    @property
    def region(self):
        """目前套用的關注區域，未設定回 None。供監看疊圖畫出邊界。"""
        with self._settings_lock:
            return self._region

    @property
    def reads_plates(self):
        return self._detect_plates is not None

    def _within_region(self, vehicles, shape):
        """濾掉著地點落在關注區域外的車輛。

        在這裡濾而不是在後面的環節：區域外的車不該佔用 track、不該吃 OCR
        算力。愈早濾掉，後面每一層的負擔愈少。
        """
        with self._settings_lock:
            region = self._region
        if region is None:
            return vehicles
        resolution = (shape[1], shape[0])
        kept = []
        for vehicle in vehicles:
            anchor = bbox_ground_anchor(tuple(float(v) for v in vehicle["box"]))
            if region.contains(anchor, resolution):
                kept.append(vehicle)
            else:
                self.stats["outside_roi"] += 1
        return kept

    def _observe(self, frame, vehicle, frame_height, timestamp_ms):
        """處理單一車輛。"""
        box = tuple(int(v) for v in vehicle["box"])
        track_id = int(vehicle.get("track_id", -1))
        obs = VehicleObservation(
            camera_id=self.camera_id,
            local_track_id=track_id,
            vehicle_class=int(vehicle.get("class_id", 0)),
            box=box,
            timestamp_ms=timestamp_ms,
        )

        decision = self._gate.evaluate(box, frame_height)
        if not decision.ok:
            self.stats["gated"] += 1
            obs.gated = True
            obs.gate_reason = decision.reason
            return obs

        best = self._find_plate(frame, box)
        if best is not None:
            self._read_and_vote(best, track_id, obs, frame)

        self._fill_vote(track_id, obs)
        return obs

    def _find_plate(self, frame, box):
        """在車輛裁切內找車牌，回傳最佳且通過幾何過濾的候選。

        回傳 (裁切影像, 車牌框, 信心值, 裁切原點) 或 None。
        車牌框是**裁切內**的座標；裁切原點讓呼叫端換算回原始影像座標。
        """
        if self._detect_plates is None:
            return None

        x1, y1, x2, y2 = box
        pad = int((y2 - y1) * CROP_PADDING_RATIO)
        h, w = frame.shape[:2]
        origin_x, origin_y = max(0, x1 - pad), max(0, y1 - pad)
        crop = frame[origin_y:min(h, y2 + pad),
                     origin_x:min(w, x2 + pad)]
        if crop.size == 0:
            return None

        try:
            candidates = self._detect_plates(crop) or []
        except Exception as exc:
            log.warning("[%s] 車牌偵測失敗：%s", self.camera_id, exc)
            return None

        ch, cw = crop.shape[:2]
        plausible = []
        for cand in candidates:
            pbox = tuple(int(v) for v in cand["box"])
            verdict = is_plausible_plate(pbox, (0, 0, cw, ch))
            if verdict.ok:
                plausible.append((pbox, float(cand.get("confidence", 0.0))))
            else:
                self.stats["filtered"] += 1
                log.debug("[%s] 車牌候選被過濾：%s", self.camera_id, verdict.reason)

        if not plausible:
            return None

        self.stats["plates"] += 1
        # 只對最佳候選做 OCR —— 對所有候選都做是浪費，且會引入雜訊
        pbox, conf = max(plausible, key=lambda p: p[1])
        return crop, pbox, conf, (origin_x, origin_y)

    def _read_and_vote(self, best, track_id, obs, frame):
        """對車牌做字元辨識並投入該 track 的投票。"""
        crop, (px1, py1, px2, py2), _, (origin_x, origin_y) = best
        obs.char_height_px = (py2 - py1) * CHAR_HEIGHT_RATIO

        # 換回原始影像座標。**在這裡設而不是等 OCR 成功之後** ——
        # 框已經找到了，OCR 讀不出字不代表框錯了，那張圖仍然值得標出來。
        obs.plate_box = (origin_x + max(0, px1), origin_y + max(0, py1),
                         origin_x + px2, origin_y + py2)

        plate_img = crop[max(0, py1):py2, max(0, px1):px2]
        if plate_img.size == 0:
            return
        # 存 copy 不存 view —— view 會讓整張 1080p 畫面無法回收，
        # 而觀測會在融合佇列裡停留到下一輪
        obs.plate_crop = plate_img.copy()

        # 截斷閘門：車牌框貼到車輛裁切邊界就不送 OCR、不投票（框與裁切圖
        # 照常保留供顯示）。常見的截斷型態是切掉第一個字元，
        # 截剩的字串常剛好符合另一種合法格式（?AB1234 -> AB1234 像舊制
        # AA9999），格式檢查攔不到，而一致率反而很高 —— 每幀都穩定地少同
        # 一個字。四邊都檢查：視角不同時，右緣同樣可能發生。
        # 只丟這一幀不丟軌跡 —— 車再往前開、整面牌進到框內的幀照常投票；
        # 全部幀都貼邊時沒有投票結果、不發布。
        ch, cw = crop.shape[:2]
        if (px1 <= TRUNCATION_MARGIN_PX or py1 <= TRUNCATION_MARGIN_PX
                or px2 >= cw - TRUNCATION_MARGIN_PX
                or py2 >= ch - TRUNCATION_MARGIN_PX):
            self.stats["truncated"] += 1
            log.debug("[%s] 車牌貼到裁切邊界，該幀不投票 plate_box=%s",
                      self.camera_id, obs.plate_box)
            return

        if self._ocr is None:
            return
        try:
            # 沒有 read_text_detailed 的辨識器（測試替身、第三方）退回舊介面：
            # 沒有可讀性就送 0，業務層視為「未提供」放行，不會整批壓下
            if hasattr(self._ocr, "read_text_detailed"):
                text, confidence, detail = self._ocr.read_text_detailed(plate_img)
            else:
                text, confidence = self._ocr.read_text(plate_img)
                detail = None
        except Exception as exc:
            log.warning("[%s] 字元辨識失敗：%s", self.camera_id, exc)
            return
        if not text:
            return

        self.stats["ocr_reads"] += 1
        normalised = normalize_plate(text)
        obs.frame_plate = normalised
        obs.frame_confidence = confidence
        obs.frame_raw_text = text
        score = self._score_readability(detail, plate_img)   # None＝沒算；0.0 是合法分數
        alternatives = tuple(
            alt for alt in (normalize_plate(a) for a in (detail or {}).get("alternatives", ()))
            if alt and alt != normalised)
        self._aggregator.add(track_id, PlateVote(
            plate=normalised,
            confidence=confidence,
            char_height_px=obs.char_height_px,
            seq=self.stats["frames"],
            readability=score,
            alternatives=alternatives,
            # 圖跟著票走 —— 發布時要送最清楚那一幀的圖
            crop=obs.plate_crop,
            # 車輛全身裁切也跟著同一票走（copy 不存 view，
            # 否則整張 1080p 畫面會被票釘住無法回收）
            vehicle_crop=crop.copy(),
            # 全景與框也跟著同一票走 —— 佐證圖的所有元素必須同一幀。
            # frame 要 copy：main 的監看疊圖會直接畫在原陣列上，
            # 存 view 等於把 HUD 畫進證據，而且錯了完全看不出來。
            frame=frame.copy(),
            vehicle_box=obs.box,
            plate_box=obs.plate_box,
            timestamp_ms=obs.timestamp_ms,
        ))

    def _score_readability(self, detail, plate_img):
        """這一幀的可讀性 0~1。CNN 看牌面影像；沒有 CNN 時 LR 看 OCR 內部訊號。

        LR 用送進 OCR 的裁切像素尺寸（不是重採樣後的模型輸入）—— 尺寸是它的
        主訊號之一，離線擬合量的就是這個。CNN 自己縮圖，尺寸訊號在影像裡。
        """
        if self._readability_scorer is not None:
            return self._readability_scorer.readability(plate_img)
        if not detail:
            return None
        return readability(detail, plate_img.shape[0], plate_img.shape[1])

    def _fill_vote(self, track_id, obs):
        """把該 track 的投票結果寫進觀測。"""
        voted = self._aggregator.result(track_id)
        if voted is None:
            return
        obs.plate = voted.plate
        obs.plate_confidence = voted.confidence
        obs.sample_count = voted.sample_count
        obs.agreement = voted.agreement
        obs.below_threshold = voted.below_threshold
        obs.format_ok = is_known_format(voted.plate)
        # 可讀性與第二選擇跟著最佳樣本走（與下面的裁切圖同一幀）
        obs.readability = voted.readability
        obs.readability_model = self.readability_model if voted.readability is not None else None
        obs.plate_alternatives = voted.alternatives

        # **字元高度與車牌裁切圖必須來自同一筆樣本，而且是投票真的用到的
        # 那些樣本裡最清楚的一筆。** 兩者都由 aggregator 從同一個 best 取出。
        #
        # 高度與圖片必須來自同一幀，否則標記者看到的圖片可能與量測值不符。
        #
        # 順帶兩個效果：這一幀沒偵測到牌但投票有結果時不再送空圖（先前會
        # 造成「無照片」的候選），以及沒進投票的那些幀（OCR 讀不出字）
        # 不再把高度灌上去 —— 投票沒用到的幀本來就不該替閘門背書。
        obs.char_height_px = voted.best_char_height_px
        if voted.best_crop is not None:
            obs.plate_crop = voted.best_crop
        # 車輛裁切與車牌裁切取自同一筆 best —— 同源不變式對它同樣成立
        if voted.best_vehicle_crop is not None:
            obs.vehicle_crop = voted.best_vehicle_crop
        # 全景與框同樣跟著 best 走：佐證圖（大圖）先前取「發布當下」那一幀，
        # 與小圖（最佳幀）是同一台車的不同時刻，警衛看到兩張對不上的圖。
        obs.evidence_frame = voted.best_frame
        obs.evidence_vehicle_box = voted.best_vehicle_box
        obs.evidence_plate_box = voted.best_plate_box
        obs.evidence_timestamp_ms = voted.best_timestamp_ms

    def _release_departed(self, vehicles, timestamp_ms):
        """車輛離場超過寬限期才釋放累積樣本，長時間執行不可無限成長。

        單幀漏檢不算離場（見 DEPART_GRACE_MS）—— 立刻丟會把投票歸零，
        而 boxmot 下一幀就可能用同一個 ID 接回來。
        """
        alive = {int(v.get("track_id", -1)) for v in vehicles}
        for track_id in alive:
            self._last_seen[track_id] = timestamp_ms
        # 防禦：aggregator 有票但 _last_seen 沒記到的，從現在起算
        for track_id in self._aggregator.active_tracks():
            self._last_seen.setdefault(track_id, timestamp_ms)

        for track_id in list(self._last_seen):
            if timestamp_ms - self._last_seen[track_id] <= DEPART_GRACE_MS:
                continue
            self._aggregator.drop(track_id)
            del self._last_seen[track_id]
