"""感知服務主程式。

把所有元件串成一個可執行的服務：

    每支攝影機一條執行緒：source → worker（偵測/追蹤/讀牌/投票）
                              ↓ 讀牌事件
    gRPC server（給 C# 業務層）  +  MJPEG 監看（給人看）

**地面座標與融合層已整段移除（2026-08-20）**：業務層只用車牌，而車牌字串
本身就是身分。跨鏡頭關聯在此之前已終止（2026-08-19），地面座標剩下的唯一
用途是「回報位置」，沒有人消費。homography 投影、校正檔、GroundTracker
一併移除，理由見 CLAUDE.md。

**監看是必要的不是附加的**：沒有畫面就無法判斷「沒讀到牌」是車輛沒進來、
偵測不到、閘門擋掉、還是 OCR 失敗 —— 這四種原因的處理方式完全不同。

用法：
    python main.py --config cameras.json
"""

import argparse
import json
import logging
import os
import sys
import threading
import time
from collections import deque
from concurrent import futures
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import supervision as sv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from alpr.gating import ReadGate                      # noqa: E402
from edge.sources import open_source                  # noqa: E402
from edge.worker import CameraWorker                  # noqa: E402
import memtrace                                        # noqa: E402
from region import from_settings                     # noqa: E402
from perceive.local_track import vehicle_class_name as _vclass  # noqa: E402
from rpc import lpss_pb2_grpc                         # noqa: E402
from rpc.auth import JwtAuthInterceptor, load_idp_config  # noqa: E402
from rpc.service import PerceptionService             # noqa: E402
from urls import build_rtsp_url                       # noqa: E402
from version import log_version                       # noqa: E402

# 等級可由環境變數調高，**不必改程式也不必重建映像**：現場出問題時要能立刻
# 把細節打開。預設 INFO —— DEBUG 會把每幀的配對細節都印出來，長期開著會把
# 真正重要的事件沖掉。
logging.basicConfig(
    level=getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper(),
                  logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("perception")

VEHICLE_CLASSES = [2, 3, 5, 7]

GREEN = (80, 220, 100)
ORANGE = (60, 165, 245)
GREY = (150, 150, 150)
RED = (70, 70, 245)
WHITE = (255, 255, 255)
# 關注區域邊界（BGR）。與偵測框、軌跡都不同 —— 它不是一個目標，
# 是「系統只管這一塊」的宣告，混色會讓人以為那是某台車的框。
ROI_COLOUR = (180, 120, 255)

_frames = {}
# 未疊圖的畫面，供管理端標關注區域用。與 _frames 分開：疊圖後的畫面
# 有框與 HUD 擋住地面，而區域是照著地面畫的。
_raw_frames = {}
_frames_lock = threading.Lock()

# 已設定的攝影機編號。與 _frames 分開是因為 _frames 要等第一張圖才有內容 ——
# 拿它判斷攝影機存不存在，會讓正常的攝影機在啟動的頭幾秒被誤判成不存在。
_cameras = []

# 攝影機執行緒（/healthz 的 readiness 判定用）。main() 啟動前是空的 ——
# 空清單視為健康，避免啟動早期 readiness 失敗讓服務一直被判定未就緒
_camera_threads = []

# 疊圖是否顯示診斷細節。**全域而非每個連線各自一份** —— 疊圖在攝影機執行緒
# 產生一份共用的 JPEG，為單一觀看者另外編一份會直接吃掉幀率。
# 由 /stream/<camera>?debug=1 開啟、?debug=0 關閉，不必改程式重新部署。
_debug_overlay = False

# 軌跡與平滑改用 supervision 的元件，不自己實作。
#
# 自製版本失敗的原因值得記下來：我在「該幀沒偵測到」時就整條刪除軌跡，
# 但偵測本來就會偶爾漏一幀，於是重新累積時只有 1 個點而畫不出線 ——
# 車框仍在但軌跡線消失。ID 被重新指派時舊軌跡
# 還在，新車直接續上去，就變成「線連到別台車」。
#
# supervision 的 TraceAnnotator 已處理這些邊界情況，且經過大量實際使用驗證。

# 軌跡長度。16 fps 下約 2.5 秒，夠看出方向又不會塗滿畫面。
TRACE_LENGTH = 40

# DetectionsSmoother 的視窗。ultralytics 的 ByteTrack 回傳匹配後的
# **原始偵測框**，沒有 Kalman 平滑，邊界會逐幀抖動。
SMOOTH_FRAMES = 5

# 未疊圖畫面的更新間隔。標區域不需要即時，每幀多編一次 JPEG 會吃掉幀率。
RAW_SNAPSHOT_INTERVAL_S = 1.0

# **擷取迴圈的幀率上限。**
#
# 沒有這個上限時，迴圈跑多快取決於「裡面剛好哪一段慢」—— 那不是設計，是巧合。
# 實際發生過：某支攝影機改成不跑 YOLO 之後，原本壓著迴圈的那 59 ms 推論消失，迴圈
# 立刻用來源速率全速解碼（11.6 → 26 fps，2.3 倍的解碼與 JPEG 編碼負載），
# RTSP 讀取跟不上而每 5 秒逾時一次，重連又把攝影機的 session 佔滿 ——
# 最後兩支攝影機一起鎖死，連攝影機自己的網頁都沒有回應。
#
# 監看畫面給人看，15 fps 已經很流暢；讀牌靠的是多幀投票而非單支的極限幀率。
# **這個上限要一直存在**，不能因為「現在跑得動」就拿掉：它擋的不是穩態負載，
# 而是「某天有人讓迴圈變快」這件事本身。
MAX_LOOP_FPS = 15.0

# **每支攝影機可以各自降速**（環境變數 `LOOP_FPS`，格式 `A1:15,C5:8`）。
#
# 多支攝影機共用一顆 GPU 時幀率會下降，而 **fps 直接決定讀牌的投票樣本數** ——
# `aggregate.MAX_SAMPLES` 是 8，一台車經過的時間固定，幀率掉一半就少一半的投票機會。
# 所以讓比較重要的攝影機保留較高的幀率。
#
# 不寫死攝影機名稱在程式碼裡 —— 哪一支該降速是現場的事，會隨鏡頭調整而變。
# 給不合法的值就沿用預設並記 WARNING，不要讓一個打錯的設定悄悄改變幀率。


def _loop_fps_overrides(raw):
    """解析 `A1:15,C5:8` 成 {camera_id: fps}。"""
    out = {}
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            continue
        name, _, value = item.partition(":")
        try:
            fps = float(value)
            if not 0 < fps <= 60:
                raise ValueError(fps)
        except ValueError:
            log.warning("LOOP_FPS 的 %r 無法解析或超出範圍，忽略這一項", item)
            continue
        out[name.strip()] = fps
    return out


LOOP_FPS_OVERRIDES = _loop_fps_overrides(os.environ.get("LOOP_FPS"))

# 用 boxmot 的哪一套追蹤器。**ultralytics 內建的 BoT-SORT 已整個移除**，
# 沒有「退回去」的選項 —— 要回去就用 git（或上一個映像 tag）。
# 留一條執行期的退路會讓「以為在比 A 跟 B、實際兩邊都是 A」變成可能，
# 而那比直接壞掉糟：錯誤的結論看起來有數據支撐。
# 用 boxmot 的哪一套。bytetrack / ocsort / sfsort 不需要 ReID 權重；
# botsort / deepocsort / strongsort 需要，另設 BOXMOT_REID_WEIGHTS。
# **沒有「退回 ultralytics」這個選項** —— 要回去就用 git。
TRACKER_BACKEND = os.environ.get("TRACKER_BACKEND", "bytetrack").strip()
BOXMOT_REID_WEIGHTS = os.environ.get("BOXMOT_REID_WEIGHTS") or None


def _cuda_available():
    """有沒有 GPU。**取不到就當成沒有，不要拋例外** —— 追蹤器在 CPU 上
    仍然跑得動，而為了問一個裝置資訊讓服務起不來完全不划算。"""
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:                     # noqa: BLE001
        return False


def put(img, text, org, colour, scale=0.5, thick=1):
    """畫帶黑底的文字，避免在淺色背景上看不清。"""
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - 2, y - h - 4), (x + w + 2, y + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour,
                thick, cv2.LINE_AA)


def load_vehicle_model(path, conf=0.30, imgsz=None, device="gpu"):
    """載入一份車輛模型（PP-YOLOE+）。**每支攝影機都要自己一份，不可共用。**

    共用一個實例會讓兩條攝影機執行緒互相踩到對方的狀態。這一條在
    ultralytics 時代已經踩過：`model.track(persist=True)` 把追蹤器狀態存在
    模型物件上，共用的症狀是 `boxes.id` 一直是 None —— 偵測得到、追蹤不到，
    畫面沒有框也沒有軌跡，而且不會有任何錯誤訊息。單支攝影機時完全正常，
    加第二支才會出現。現在追蹤已經拆給 boxmot，但「一支一份」這條保留 ——
    推論器本身也持有輸入輸出的 handle。

    `path` 是**單一 ONNX 檔**（`ppyoloe_plus_crn_s_80e_coco.onnx`），
    不是 Paddle 的 inference 目錄 —— 執行期走 onnxruntime，不經過 paddle。

    **`imgsz` 對 PP-YOLOE+ 無效，這裡明講而不是安靜吃掉。** 模型匯出時就把
    輸入固定成 640x640，給別的值不會生效。安靜吃掉參數的代價付過一次：
    包裝層收了 `frame_rate=15` 印進 log，而 boxmot 實際用 30，`max_age`
    差一倍，要兩行 log 擺在一起才看得出來。
    """
    from perceive.ppyoloe import INPUT_SIZE, PPYoloeDetector

    if imgsz is not None and int(imgsz) != INPUT_SIZE:
        log.warning(
            "--imgsz %s 對車輛偵測無效，PP-YOLOE+ 的輸入在匯出時固定為 "
            "%dx%d（infer_cfg.yml 的 use_dynamic_shape=false）。"
            "要換解析度必須重新匯出模型。", imgsz, INPUT_SIZE, INPUT_SIZE)
    log.info("載入車輛模型 %s", path)
    return PPYoloeDetector(path, conf=conf, classes=VEHICLE_CLASSES,
                           device=device)


def load_models(vehicle_model, plate_model):
    """載入共用模型。回傳 (車輛模型路徑, 車牌模型或 None)。

    車輛模型不在這裡載入 —— 見 :func:`load_vehicle_model`。
    **注意：兩支攝影機共用這一個實例。** 見 CLAUDE.md「共用車牌模型」那一條。
    """
    from ultralytics import YOLO

    plate = None
    if plate_model and os.path.isfile(plate_model):
        log.info("載入車牌模型 %s", plate_model)
        plate = YOLO(plate_model)
    else:
        log.warning("未提供車牌模型，僅做車輛偵測")
    return plate


def make_plate_detector(plate_model, plate_conf):
    """車牌偵測器。車牌不需要追蹤，各幀獨立。"""

    def detect_plates(crop):
        if plate_model is None:
            return []
        result = plate_model(crop, conf=plate_conf, imgsz=416, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []
        return [{"box": [int(v) for v in b], "confidence": float(s)}
                for b, s in zip(result.boxes.xyxy.cpu().numpy(),
                                result.boxes.conf.cpu().numpy())]

    return detect_plates


def make_readability_scorer(model_path, device):
    """建立可讀性 CNN。沒給路徑就回 None（worker 退回邏輯回歸）；載入失敗也只警告，不讓服務掛掉。"""
    if not model_path:
        log.info("可讀性：未設定 READABILITY_MODEL，使用邏輯回歸（alpr/readability.py）")
        return None
    try:
        from alpr.readability_cnn import CnnReadability
        return CnnReadability(model_path, device=device)
    except Exception as exc:
        log.warning("可讀性 CNN 停用，退回邏輯回歸：%s", exc)
        return None


def make_ocr(model_path, charset_path):
    """建立字元辨識器。缺任何一項就停用 —— 沒有字號仍能運作，不該讓服務掛掉。"""
    if not model_path or not charset_path:
        return None
    try:
        from alpr.ocr import PaddleOcrRecognizer
        return PaddleOcrRecognizer(model_path, charset_path)
    except Exception as exc:
        log.warning("字元辨識停用：%s", exc)
        return None


def draw_region(vis, region):
    """把關注區域的邊界畫在畫面上。

    **這是必要的不是裝飾。** 區域畫錯的症狀是「安靜地漏車」——畫面上少了幾台
    車，跟路上本來就沒車完全一樣。把邊界疊出來，現場才看得到自己圈的是哪一塊，
    也才有辦法在鏡頭調整後立刻發現區域已經對不上了。
    """
    if region is None:
        return
    h, w = vis.shape[:2]
    pts = np.array([[int(x * w / region.width), int(y * h / region.height)]
                    for x, y in region.polygon], np.int32)
    # 半透明填色會讓底下的路面看不清楚，只畫邊界；虛線與偵測框區分得開
    cv2.polylines(vis, [pts], True, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.polylines(vis, [pts], True, ROI_COLOUR, 2, cv2.LINE_AA)
    put(vis, "ROI", (int(pts[:, 0].min()), max(14, int(pts[:, 1].min()) - 6)),
        ROI_COLOUR, scale=0.45)


def draw(frame, observations, camera_id, stats,
         sent_ids=(), annotated=None, debug=False, region=None):
    """把讀牌相關的判斷疊到畫面上。

    框與軌跡由 supervision 的 annotator 畫（annotated 已含那些），
    這裡只加 supervision 不知道的資訊。

    **預設只顯示車牌。** 若同時疊加多種資訊，
    車一多就完全看不清楚 —— 而其他數值（單幀 OCR、字元高度、閘門理由）都能
    從 log 查到，只有「讀到什麼牌」是非得在畫面上對照才有意義的。

    診斷細節改由 ``?debug=1`` 開啟，不必改程式重新部署。
    """
    vis = annotated if annotated is not None else frame.copy()
    draw_region(vis, region)
    h = vis.shape[0]
    for obs in observations:
        x1, y1, x2, y2 = obs.box

        if debug:
            put(vis, f"#{obs.local_track_id}", (x1, max(14, y1 - 8)), GREY)

        # 投票結果：這才是送出去的值。SENT 表示本幀已透過 gRPC 發布。
        if obs.plate:
            sent = " SENT" if obs.local_track_id in sent_ids else ""
            label = (f"[{obs.plate}] n={obs.sample_count} "
                     f"agree={obs.agreement:.0%}{sent}") if debug else                     f"[{obs.plate}]{sent}"
            put(vis, label, (x1, min(h - 4, y2 + 20)),
                RED if obs.below_threshold else GREEN, scale=0.6, thick=2)

        if not debug:
            continue

        # 以下只在 ?debug=1 顯示 —— 這些值 log 裡都有
        put(vis, f"h={y2 - y1}", (x1, max(14, y1 - 26)),
            GREY if obs.gated else GREEN, scale=0.42)
        if obs.gated:
            put(vis, obs.gate_reason.split("）")[0] + "）",
                (x1, min(h - 6, y2 + 38)), GREY, scale=0.42)
            continue
        if obs.char_height_px:
            mark = "OK" if obs.char_height_px >= 20 else "small"
            put(vis, f"char~{obs.char_height_px:.0f}px {mark}",
                (x1, min(h - 22, y2 + 38)),
                ORANGE if obs.char_height_px >= 20 else RED, scale=0.42)
        if obs.frame_plate:
            put(vis, f"frame: {obs.frame_plate} ({obs.frame_confidence:.2f})",
                (x1, min(h - 22, y2 + 56)), GREY, scale=0.45)

    # HUD：預設一行，只放「無法從別處得知」的健康狀態。
    # 車流量、讀牌數那些 log 與 DB 都查得到；FPS、重連、停滯、被擋掉的數量
    # 是畫面凍結或安靜失效時唯一的線索。
    # 只能用 ASCII：cv2.putText 不支援 CJK，中文會畫成 ???
    outside = stats.get("outside_roi", 0)
    head = (f"{camera_id}  FPS {stats['fps']:.1f}  "
            f"reconnect {stats.get('reconnects', 0)}  stall {stats.get('stalls', 0)}"
            f"  outside-roi {outside}")
    lines = [head]
    if debug:
        lines += [
            f"frames {stats['frames']}  vehicles {stats['vehicles']}  "
            f"gated {stats['gated']}  plates {stats['plates']}  "
            f"ocr {stats['ocr_reads']}  no-track {stats.get('no_track', 0)}",
            "grey=frame OCR (jitters)   green=voted result (sent via gRPC)",
        ]
    for i, text in enumerate(lines):
        put(vis, text, (10, 24 + i * 20), WHITE, scale=0.5)
    return vis


def _pct(samples, percentile):
    """樣本的百分位數。空清單回 0，避免指標行本身變成故障點。

    自己算而不用 numpy：這條路徑每分鐘跑一次、樣本數是幀數等級，
    多一個相依不划算。percentile=100 即最大值。
    """
    if not samples:
        return 0.0
    ordered = sorted(samples)
    index = int(round((len(ordered) - 1) * percentile / 100.0))
    return ordered[max(0, min(index, len(ordered) - 1))]


def _capture_suffix(source, window_s):
    """60 秒管線那一行的擷取端欄位（只有 RTSP 來源有讀取執行緒）。

    三個數字回答前面那幾欄答不了的事：
      收到 fps          讀取執行緒實際讀到的幀率 —— 攝影機／網路慢，還是我們慢
      擷取讀取 p50／最大  單次 cap.read() 的耗時。追平時 p50 約等於幀間隔（要等下一張）；
                        **持續遠低於幀間隔＝讀取端落後**（緩衝裡已有幀，只花解碼時間）。
                        最大 ≥ 1 秒就是 8 月那種「讀取凍結」
      交接年齡 p95      處理端取到時，那張已經放多久。只代表交接槽這一段 ——
                        攝影機、網路、FFmpeg 內部的積壓看不到，要看上一欄
    """
    pop = getattr(source, "pop_capture_stats", None)
    if pop is None:
        return ""
    stats = pop()
    return ("／收到 %.1f fps／擷取讀取 p50 %.0f 最大 %.0f ms／交接年齡 p95 %.0f ms"
            % (stats["frames"] / window_s if window_s > 0 else 0.0,
               _pct(stats["read_ms"], 50), _pct(stats["read_ms"], 100),
               _pct(stats["handoff_age_ms"], 95)))


def publish_key(observation):
    """發布去重的鍵：**車牌與樣本數兩者都要**。

    只用車牌會有一個很難查的後果：**讀得越穩，越發不出去**。

    投票結果第一幀就定案、之後每幀都相同的車（也就是讀得最好的那些），
    只會發布一次，而那一次的 ``sample_count`` 是 1。業務層的判定要求
    樣本數 >= 3，於是**讀得又清楚又穩定的車牌被判 TooFewSamples 永遠壓掉**，
    反而是讀得跳來跳去的車因為一直重新發布而累積得到樣本數。

    加上樣本數之後發布量仍然有上限：``aggregate.MAX_SAMPLES`` 是 8，
    所以 ``sample_count`` 最多到 8，一個軌跡最多發布 8 次 ——
    不是每幀都發，原本註解擔心的「16 fps 下上百筆」不會發生。
    """
    return (observation.plate, observation.sample_count)


class CameraThread(threading.Thread):
    """單支攝影機的擷取與處理迴圈。"""

    def __init__(self, camera_id, url, worker_factory, service,
                 vehicle_model=None, jpeg_quality=80,
                 max_loop_fps=MAX_LOOP_FPS):
        super().__init__(daemon=True, name=f"cam-{camera_id}")
        self.camera_id = camera_id
        # 這一支的迴圈週期。見 MAX_LOOP_FPS 與 LOOP_FPS_OVERRIDES 的說明。
        self._loop_period_s = 1.0 / float(max_loop_fps)
        self._raw_at = 0.0
        self._source = open_source(camera_id, url)
        self._service = service
        # 連續「偵測到車卻沒有 track id」的幀數，用於偵測追蹤器沒起來
        self._no_track_frames = 0
        # 外觀特徵取得狀況只各記一次，避免洗版
        # 曾經成功拿到 track id 的幀數。0 代表追蹤器從未運作過 ——
        # 那才是故障；偶爾拿不到只是遠處小目標偵測閃爍，屬正常。
        self._tracked_frames = 0
        # 追蹤器每支攝影機各一份 —— 它持有跨幀狀態，共用會混在一起
        # **追蹤只有 boxmot 這一條路，沒有備援。**
        # 建不起來就讓服務起不來 —— 有備援的話會出現「以為在比較兩套追蹤器、
        # 其實兩邊跑同一套」，而數字會告訴你「沒有差異」。那比直接壞掉糟得多，
        # 因為錯誤的結論看起來有數據支撐。要回上一套就用 git（或上一個映像 tag）。
        from perceive.boxmot_tracker import BoxmotTracker
        self._boxmot = BoxmotTracker(
            TRACKER_BACKEND,
            device="cuda:0" if _cuda_available() else "cpu",
            reid_weights=BOXMOT_REID_WEIGHTS)
        # 累計的閃爍次數，放 HUD 供隨時檢視
        self.no_track_total = 0
        self._model = vehicle_model
        self._no_model_warned = False
        self._quality = jpeg_quality
        self._running = threading.Event()
        self._running.set()
        self.fps = 0.0

        # supervision 的元件必須每支攝影機各一份 —— 它們都持有跨幀狀態，
        # 共用會讓不同攝影機的軌跡混在一起。
        self._smoother = sv.DetectionsSmoother(length=SMOOTH_FRAMES)
        self._trace = sv.TraceAnnotator(
            trace_length=TRACE_LENGTH,
            # 底邊中點 = 車輛與地面的接觸點，與 ROI 判定同一個錨點
            # （預設是 CENTER，會隨車高浮動）
            position=sv.Position.BOTTOM_CENTER,
            color_lookup=sv.ColorLookup.TRACK,   # 依 track 著色，ID 跳動看得出來
            # **smooth 必須是 False**（2026-09-14）。True 會對每幀每台車呼叫
            # scipy.interpolate.splprep，而基底映像的 scipy 1.18.0 每次呼叫洩漏約
            # 6.9 KB（容器內實測 3,000 次 +20 MB；scipy 1.16.3 為 0），
            # 長時間執行會耗盡記憶體。
            # 代價只是監看畫面的軌跡線從樣條變折線。scipy 版本跟著 ultralytics 映像走，
            # 不在這裡釘。
            smooth=False,
            thickness=2,
        )
        self._boxes = sv.BoxAnnotator(color_lookup=sv.ColorLookup.TRACK, thickness=2)
        self._latest_detections = sv.Detections.empty()
        # track_id → 上次發布的 publish_key。每幀都送等於同一台車在 16 fps 下
        # 送出上百筆重複的 PlateRead，徒增網路與 C# 端的去重負擔，所以要去重 ——
        # 但**去重的鍵不能只有車牌**，理由見 publish_key。
        self._published = {}

        # 每分鐘一次的車種普查（見主迴圈）：{本機 track_id: 車種}。
        # **以軌跡為單位，不是以觀測為單位** —— 同一台車每幀都算一次的話，
        # 數字會變成「幀數」而不是「車數」，而那個數字沒有意義。
        self._census = {}
        self._census_at = time.time()
        # 同一個分鐘窗內每幀的讀取／推論耗時，用來算分位數。
        # **要看 p95 與最大值，不能只看平均** —— 一次 30 秒的讀取逾時
        # 在平均值裡幾乎看不見，但它正是畫面凍結的成因。
        self._read_samples = []
        self._proc_samples = []
        self._last_dropped = 0
        self._last_reconnects = 0
        self._last_outside_roi = 0
        self._last_gated = 0
        self._last_filtered = 0
        self._last_truncated = 0

        # worker 需要本執行緒的 _detect_vehicles（它持有上面那份 smoother），
        # 所以由 worker_factory 在這裡才建立 —— 呼叫端無法先取得這個方法。
        self._worker = worker_factory(self._detect_vehicles)

    def stop(self):
        self._running.clear()

    def _detect_vehicles(self, frame):
        """偵測 + 追蹤，回傳 worker 需要的格式（**未平滑**）。

        平滑框只留給疊圖。原本兩者共用平滑框，理由是「畫面標示要對得上判斷依據」，
        但那個取捨在高速下會反過來咬人：平滑的等效延遲在 60 km/h 時是 2~3.5 公尺，
        已經超過融合的 3 公尺配對門檻。見下方 smoother 那段的說明。
        """
        if self._model is None:
            # 沒有載入模型代表接線錯了 —— 回空的比拋例外好（不會讓整支 worker
            # 停擺），但要記一行，否則症狀只是「這支永遠沒有偵測」，
            # 與「路上沒車」分不開。
            if not self._no_model_warned:
                self._no_model_warned = True
                log.warning("[%s] 沒有車輛模型卻被要求偵測，回空", self.camera_id)
            return []
        return self._detect_with_boxmot(frame)
    def _detect_with_boxmot(self, frame):
        """偵測與追蹤分開跑：偵測器只偵測，追蹤交給 boxmot。

        偵測器是 PP-YOLOE+（`perceive/ppyoloe.py`），2026-08-19 換掉
        ultralytics。實測同一批幀，新的抓到較多且幾乎全涵蓋舊的。
        理由見那個模組的註解。

        **類別與信心門檻在偵測器內部套用**，不像 ultralytics 那樣每次呼叫
        都傳一次 —— 那些是建構時就固定的，每幀重傳只是讓人以為它可以改。
        """
        xyxy, confidence, class_id, _ = self._model.detect(frame)
        tracked = self._boxmot.update(xyxy, confidence, class_id, frame)

        # 疊圖用的 Detections 也要換成「有 id 的那些」，否則畫面上會出現
        # 沒有編號的框，而那與「追蹤器沒起來」看起來一樣
        if tracked:
            self._latest_detections = sv.Detections(
                xyxy=np.array([t[0] for t in tracked], dtype=float),
                confidence=np.array([t[1] for t in tracked], dtype=float),
                class_id=np.array([t[2] for t in tracked], dtype=int),
                tracker_id=np.array([t[3] for t in tracked], dtype=int))
        else:
            self._latest_detections = sv.Detections.empty()
            self._latest_detections.tracker_id = np.array([], dtype=int)

        return [{"track_id": t[3], "box": [int(v) for v in t[0]],
                 "class_id": t[2], "confidence": t[1]} for t in tracked]

    def apply_settings(self, reads_plates=None, region=None):
        """把業務層推來的設定交給 worker。由 gRPC 執行緒呼叫。"""
        self._worker.apply_settings(reads_plates=reads_plates, region=region)
        log.info("[%s] 已套用設定：讀牌=%s、區域=%s", self.camera_id,
                 "開" if reads_plates else "關",
                 "無" if region is False else f"{len(region.polygon)} 點")

    def _in_region_only(self, detections, shape):
        """濾掉著地點落在關注區域外的偵測。**疊圖也要濾。**

        區域過濾原本只作用在 observations（追蹤、OCR、發布都吃那個），
        但畫面上的框與軌跡是 supervision 從 _latest_detections 畫的，
        那份沒過濾 —— 現場看到的是「區域外的車照樣有框有軌跡」，
        而實際上它們早就沒進管線了。顯示與實際處理的內容不一致，
        這個功能就無法用眼睛驗收，等於沒有。
        """
        if len(detections) == 0:
            return detections
        resolution = (shape[1], shape[0])
        keep = [self._worker.in_region(
                    ((float(box[0]) + float(box[2])) / 2.0, float(box[3])),
                    resolution)
                for box in detections.xyxy]
        return detections[np.array(keep, dtype=bool)]

    def _store_evidence(self, frame, obs):
        """留下這筆讀牌的證據，回傳 (snapshot_ref, 車牌裁切 JPEG, 車輛裁切 JPEG)。

        車牌裁切直接隨事件送（數 KB，警衛要立刻核對）；全景圖只存快取、
        給 ref，C# 需要看整車時才呼叫 GetSnapshot 拉 —— 全景 JPEG 有數百 KB，
        每筆讀牌都帶會讓串流變成頻寬災難。

        車輛全身裁切也隨事件送（ReID 資料收集，數十 KB）—— 它與車牌裁切
        取自同一筆最佳樣本，等 C# 用 GetSnapshot 自己裁會拿到不同幀。

        只在真正發布時才做。全景編碼約 10 ms，每幀都做會吃掉幀率。
        存的是原始畫面不是標註後的畫面 —— 證據不該有我們畫上去的東西。
        """
        crop_jpeg = b""
        crop = obs.plate_crop
        if crop is not None and crop.size:
            # 品質比監看串流高：這是要給人核對字元的
            ok, buf = cv2.imencode(".jpg", crop,
                                   [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if ok:
                crop_jpeg = buf.tobytes()

        vehicle_jpeg = b""
        vehicle = obs.vehicle_crop
        if vehicle is not None and vehicle.size:
            # 品質 85 就夠：這是給模型抽特徵的，不是給人核對字元的
            ok, buf = cv2.imencode(".jpg", vehicle,
                                   [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                vehicle_jpeg = buf.tobytes()

        # 全景用**最佳樣本那一幀**，不是發布當下這一幀 —— 佐證圖的全景、
        # 車輛框、車牌框、車牌裁切必須同一幀（同源不變式）。先前用當下幀，
        # 警衛看到清單小圖（最佳幀，車近）與大圖（當下幀，車已走遠）
        # 是同一台車的不同時刻。沒有證據幀時退回當下幀（防禦，投票有結果
        # 就一定有；真發生時 log 看得到 ref 的時戳與 captured_ms 相同）。
        image, snap_ms = frame.image, frame.timestamp_ms
        if obs.evidence_frame is not None:
            image, snap_ms = obs.evidence_frame, obs.evidence_timestamp_ms
        ref = f"{self.camera_id}-{snap_ms}-{obs.local_track_id}"
        ok, buf = cv2.imencode(".jpg", image,
                               [int(cv2.IMWRITE_JPEG_QUALITY), self._quality])
        if not ok:
            # 存不進去就不給 ref，免得 C# 拉到空的
            return "", crop_jpeg, vehicle_jpeg
        self._service.store_snapshot(ref, buf.tobytes(), self.camera_id,
                                     snap_ms)
        return ref, crop_jpeg, vehicle_jpeg

    def run(self):
        counter, window_start = 0, time.time()
        while self._running.is_set():
            # 分段計時。fps 掉下來時，只看總數無法分辨是「讀取（解碼／網路）」
            # 還是「推論」慢 —— GPU 使用率很低而 fps 仍然掉下來時，
            # 表示瓶頸不在推論，但沒有這三個數字就只能猜。
            t_loop = t_read = time.perf_counter()
            frame = self._source.read()
            if frame is None:
                time.sleep(0.01)
                continue
            self.ms_read = (time.perf_counter() - t_read) * 1000.0

            t_proc = time.perf_counter()
            observations = self._worker.process(frame.image,
                                                frame.timestamp_ms)
            self.ms_process = (time.perf_counter() - t_proc) * 1000.0
            t_draw = time.perf_counter()

            sent_ids = set()
            alive = {o.local_track_id for o in observations}

            for obs in observations:
                if not obs.plate:
                    continue
                key = publish_key(obs)
                if self._published.get(obs.local_track_id) == key:
                    continue        # 結果與證據都沒變，不重複發布
                self._published[obs.local_track_id] = key
                snapshot_ref, crop_jpeg, vehicle_jpeg = \
                    self._store_evidence(frame, obs)
                self._service.publish_plate(obs, snapshot_ref=snapshot_ref,
                                            crop_jpeg=crop_jpeg,
                                            vehicle_crop_jpeg=vehicle_jpeg)
                sent_ids.add(obs.local_track_id)
                log.info("[%s] 發布車牌 track=%d plate=%s n=%d agree=%.0f%% "
                         "char=%.0fpx%s", self.camera_id, obs.local_track_id,
                         obs.plate, obs.sample_count, obs.agreement * 100,
                         obs.char_height_px,
                         "（低於門檻）" if obs.below_threshold else "")

            # 車輛離開後清掉紀錄，否則長時間執行會無限成長
            for track_id in [t for t in self._published if t not in alive]:
                del self._published[track_id]

            # **每支攝影機各車種看到幾條軌跡，每分鐘記一行。**
            #
            # 交接失敗有兩種完全不同的成因，而它們在其他 log 裡長得一樣：
            # 下游根本沒偵測到那台車（無軌跡可配），或偵測到了但關聯被拒。
            # 前者在下游是「什麼都沒發生」—— 沒有這一行就看不出來。
            # 不同車種的偵測率不同，這一行是量化依據。
            for obs in observations:
                self._census[obs.local_track_id] = obs.vehicle_class
            self._read_samples.append(self.ms_read)
            self._proc_samples.append(self.ms_process)

            if time.time() - self._census_at >= 60.0:
                window_s = time.time() - self._census_at
                tally = {}
                for vehicle_class in self._census.values():
                    tally[vehicle_class] = tally.get(vehicle_class, 0) + 1
                log.info("[%s] 60 秒內軌跡 %d 條：%s",
                         self.camera_id, len(self._census),
                         "／".join(f"{_vclass(c)} {n}"
                                   for c, n in sorted(tally.items())) or "無")
                # 同一份數字推給業務層（SubscribeTrafficStats）——
                # 「偵測到幾台車」先前只存在上面那行 log 裡，報表拿不到。
                # 沒有訂閱者時 broker 直接丟棄，不留佇列不佔記憶體。
                self._service.publish_traffic(
                    self.camera_id,
                    window_start_ms=int(self._census_at * 1000),
                    window_seconds=int(round(window_s)),
                    tally=tally)

                # **管線指標：分辨「RTSP 慢」與「推論慢」的唯一依據。**
                #
                # 「讀取」是處理端等下一張畫面的時間（2026-10-15 起 RTSP 由讀取執行緒
                # 持續讀，正常接近 0）；讀取執行緒自己的耗時、實際收到的幀率在行尾的
                # 擷取欄位（見 _capture_suffix）。丟棄是沒被處理就被新幀蓋掉的張數 ——
                # 處理速度低於到達率時本來就該持續成長。
                dropped = self._source.dropped_frames
                reconnects = self._source.stats.reconnects
                log.info(
                    "[%s] 60 秒管線：%d 幀（%.1f fps）"
                    "／讀取 p50 %.0f p95 %.0f 最大 %.0f ms"
                    "／推論 p50 %.0f p95 %.0f ms"
                    "／丟棄 +%d 幀／重連 +%d 次%s",
                    self.camera_id, len(self._read_samples),
                    len(self._read_samples) / window_s,
                    _pct(self._read_samples, 50), _pct(self._read_samples, 95),
                    _pct(self._read_samples, 100),
                    _pct(self._proc_samples, 50), _pct(self._proc_samples, 95),
                    dropped - self._last_dropped,
                    reconnects - self._last_reconnects,
                    _capture_suffix(self._source, window_s))

                # **各層的丟棄量。**
                #
                # 畫面上沒有框時，這幾個數字是分辨「路上沒車」與「區域畫錯了」
                # 的唯一依據。關注區域的過濾發生在讀牌之前，區域畫錯會讓那一段
                # 永遠讀不到牌 —— 而症狀只是「沒讀到」，看不出是被自己的設定
                # 擋掉的。**改動關注區域後必須看這一行。**
                stats = self._worker.stats
                log.info(
                    "[%s] 60 秒過濾：關注區域外 +%d／閘門擋下 +%d／幾何過濾 +%d"
                    "／截斷不投票 +%d",
                    self.camera_id,
                    stats.get("outside_roi", 0) - self._last_outside_roi,
                    stats.get("gated", 0) - self._last_gated,
                    stats.get("filtered", 0) - self._last_filtered,
                    stats.get("truncated", 0) - self._last_truncated)
                self._last_outside_roi = stats.get("outside_roi", 0)
                self._last_gated = stats.get("gated", 0)
                self._last_filtered = stats.get("filtered", 0)
                self._last_truncated = stats.get("truncated", 0)

                self._census.clear()
                self._read_samples.clear()
                self._proc_samples.clear()
                self._last_dropped = dropped
                self._last_reconnects = reconnects
                self._census_at = time.time()

            counter += 1
            elapsed = time.time() - window_start
            if elapsed >= 2.0:
                self.fps = counter / elapsed
                counter, window_start = 0, time.time()

            # 框與軌跡由 supervision 畫；draw() 只疊上讀牌相關的判斷。
            # TraceAnnotator 自己維護跨幀狀態，偶爾漏檢不會讓軌跡消失 ——
            # 那正是自製版本失敗的地方。
            annotated = frame.image.copy()
            detections = self._in_region_only(
                self._latest_detections, frame.image.shape)
            if len(detections) > 0 and detections.tracker_id is not None:
                try:
                    # 依本機 track id 上色（supervision 的預設）。兩支攝影機
                    # 各自獨立，沒有「同一台車在兩張畫面」這件事要對照。
                    annotated = self._trace.annotate(annotated, detections)
                    annotated = self._boxes.annotate(annotated, detections)
                except Exception as exc:
                    # 標註失敗不該讓整支 worker 停擺
                    log.warning("[%s] 標註失敗：%s", self.camera_id, exc)

            # no_track 是 CameraThread 的統計（追蹤在這一層），與 worker 的合併後
            # 一起顯示 —— HUD 是現場唯一看得到內部狀態的地方
            stats = dict(self._worker.stats, fps=self.fps,
                         no_track=self.no_track_total,
                         # 重連與停滯次數放上 HUD：畫面凍結時現場只看得到
                         # 一張不動的圖，這兩個數字是唯一能分辨
                         #「路上沒車」與「串流掛了」的依據
                         reconnects=self._source.stats.reconnects,
                         stalls=self._source.stats.stalls)
            vis = draw(frame.image, observations, self.camera_id, stats,
                       sent_ids, annotated, debug=_debug_overlay,
                       region=self._worker.region)
            ok, buf = cv2.imencode(".jpg", vis,
                                   [int(cv2.IMWRITE_JPEG_QUALITY), self._quality])
            if ok:
                with _frames_lock:
                    _frames[self.camera_id] = buf.tobytes()

            # 另外留一份**未疊圖**的畫面給 /snapshot：管理端在上面標關注
            # 區域，區域是照著地面畫的，畫面上的框與 HUD 只會擋住地面。
            # 每秒最多編一次 —— 標區域不需要即時，而每幀多編一次會吃幀率。
            now = time.time()
            if now - self._raw_at >= RAW_SNAPSHOT_INTERVAL_S:
                # **存原始陣列，不先編成 JPEG。** 標定頁要放大到像素級別對
                # 地面標線，JPEG 的壓縮痕跡在那個倍率下就是「模糊、標不準」。
                # 編碼延到請求時做，才有辦法依需求給無損 PNG 或高品質 JPEG。
                # 一份 1080p 是 6 MB，兩支共 12 MB，可以接受。
                self._raw_at = now
                with _frames_lock:
                    _raw_frames[self.camera_id] = frame.image.copy()

            self._service.update_health(
                self.camera_id,
                connected=self._source.is_open,
                fps=self.fps,
                last_frame_ms=frame.timestamp_ms,
                # 沒被處理就被新幀蓋掉的幀數（與 60 秒管線 log 同一來源）——
                # 先前誤填 reconnects，健康資訊的丟幀數整個失真（外部審查 #16）
                dropped_frames=self._source.dropped_frames,
                alpr_enabled=self._worker._ocr is not None,
                # proto 的 calibrated 欄位保留（C# 側有副本），地面座標移除後
                # 恆為 False —— 留著空欄位比讓兩邊的 proto 分岔安全。
                calibrated=False,
                last_error=self._source.stats.last_error[:200],
            )

            # **幀率上限：把這一圈剩下的時間睡掉。不可以省。**
            # 見 MAX_LOOP_FPS 的說明 —— 這是攝影機 session 被鎖死的直接成因。
            spare = self._loop_period_s - (time.perf_counter() - t_loop)
            if spare > 0:
                time.sleep(spare)
        self._source.close()


INDEX_HEAD = b"""<!doctype html><meta charset=utf-8><title>LPSS Perception</title>
<style>body{margin:0;background:#111;color:#ddd;font:14px system-ui}
h1{font-size:15px;margin:10px 14px;font-weight:600}
h2{font-size:13px;margin:8px 14px 4px;color:#9ab;font-weight:500}
img{width:100%;height:auto;display:block;margin-bottom:12px}</style>
<h1>LPSS Perception &mdash; detect / gate / plate / OCR / vote</h1>
"""


class MonitorHandler(BaseHTTPRequestHandler):
    """多路 MJPEG 監看。"""

    def log_message(self, *args):
        """關閉逐請求 log，避免淹沒處理訊息。"""

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            # 列已設定的攝影機而非有畫面的 —— 否則拉不到串流的那支
            # 會整格從首頁消失，看起來像沒設定過，查不出是接不上還是漏設定。
            body = INDEX_HEAD + b"".join(
                f'<h2>{c}</h2><img src="/stream/{c}">'.encode()
                for c in sorted(_cameras))
            self._send(body, "text/html; charset=utf-8")
            return
        if self.path == "/healthz":
            # readiness 要反映真實狀態（外部審查 #18）：先前無條件回 200，
            # CameraThread 全死（boxmot 裝錯版那類開機即死）仍顯示
            # 就緒。**看的是執行緒死活，不是串流有沒有畫面** ——
            # RTSP 斷線重連是常態（執行緒活著、退避中），不該判定未就緒。
            dead = [t.camera_id for t in _camera_threads if not t.is_alive()]
            if dead:
                self._send(("dead: " + ",".join(sorted(dead))).encode(),
                           "text/plain", status=503)
            else:
                self._send(b"ok", "text/plain")
            return
        if self.path.startswith("/stream/"):
            target = self.path[len("/stream/"):]
            if "?" in target:
                target, _, query = target.partition("?")
                # 切換是全域的，下一次疊圖就生效
                if "debug=1" in query:
                    globals()["_debug_overlay"] = True
                elif "debug=0" in query:
                    globals()["_debug_overlay"] = False
            self._stream(target)
            return
        if self.path.startswith("/snapshot/"):
            self._snapshot(self.path[len("/snapshot/"):])
            return
        self.send_error(404)

    def _snapshot(self, camera_id):
        """單張未疊圖的畫面。管理端標關注區域時用。

        與 /stream 分開：標定只需要一張圖，用 MJPEG 會讓瀏覽器持續下載
        整條串流，而 canvas 疊圖也不需要動態畫面。

        `?format=png` 給**無損** PNG（約 2~3 MB），要放大到像素級別對地面標線
        時用得上 —— JPEG 的壓縮痕跡在那個倍率下就是「模糊、標不準」。
        預設仍是 JPEG（品質 95），關注區域那種整片地面的標定夠用而且快很多。

        **能提升的上限就到無損為止。** 來源是 H.265，編碼本身已經
        選擇性地犧牲了小尺寸高對比細節（見 CLAUDE.md 的編碼實測）——
        那些細節不在畫面裡，任何編碼參數都變不出來。

        **允許跨來源讀取。** 管理端網頁與本服務不同來源，前端要用 <img> 載入
        這張圖再疊 canvas；不給 CORS 標頭會讓圖載不進來而且錯誤只出現在
        主控台。這裡只送出畫面，不含任何敏感資料。
        """
        query = ""
        if "?" in camera_id:
            camera_id, _, query = camera_id.partition("?")
        if camera_id not in _cameras:
            self.send_error(404, "camera not configured")
            return
        with _frames_lock:
            image = _raw_frames.get(camera_id)
        if image is not None:
            if "format=png" in query:
                ok, buf = cv2.imencode(".png", image)
                mime = "image/png"
            else:
                ok, buf = cv2.imencode(
                    ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                mime = "image/jpeg"
            body = buf.tobytes() if ok else None
        else:
            body = None
        if body is None:
            # 攝影機已設定但還沒有畫面（剛啟動或斷線）。503 而不是 404 ——
            # 兩者的處理方式不同：404 是設定錯，503 是等一下再試
            self.send_error(503, "no frame yet")
            return
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _stream(self, camera_id):
        # 沒設定過的攝影機必須回 404。先前一律回 200 再空等畫面，瀏覽器會
        # 認定「連線成功、內容還在傳」，<img> 的 onerror 不觸發、Network 面板
        # 也是綠的 —— 看起來像在載入，實際上永遠等不到第一張圖，
        # 只能翻 log 才查得出這台根本沒在跑。
        if camera_id not in _cameras:
            self.send_error(404, "camera not configured")
            return

        self.send_response(200)
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                with _frames_lock:
                    jpeg = _frames.get(camera_id)
                if jpeg is None:
                    time.sleep(0.05)
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                 b"Content-Length: " + str(len(jpeg)).encode()
                                 + b"\r\n\r\n" + jpeg + b"\r\n")
                time.sleep(1.0 / 15)
        except (BrokenPipeError, ConnectionResetError):
            pass


def load_cameras(args):
    """讀取攝影機清單。單機時可用 --url 直接指定。

    每筆為 ``{camera_id, url, username, password, plates}``：

    - ``username`` / ``password`` 是**原始未編碼**的值，URL 本身不帶帳密。
      不要在設定檔裡先組好完整 URL —— 那會讓 percent-encode 做兩次而全部 401，
      詳見 :func:`urls.build_rtsp_url` 的說明。
    - ``plates`` 預設 True；設為 False 的攝影機只做偵測與追蹤，不跑車牌偵測
      與 OCR —— 拍不到牌面的攝影機跑那兩段只是跟讀牌的那支搶 GPU。

    **沒有 ``detect`` 欄位，不要加。** 現在每支都偵測。做成設定的結果會是
    「改個設定它又跑出來」，而那個開關沒有任何正當用途。
    """
    if args.config:
        with open(args.config, "r", encoding="utf-8") as fp:
            return json.load(fp)
    if args.url:
        return [{"camera_id": args.camera_id, "url": args.url}]
    raise SystemExit("需要 --config 或 --url")


def main():
    """啟動感知服務。"""
    # 第一件事就印版本 —— 之後任何一行 log 都要能對應到「是哪一份程式碼產生的」。
    # 放在參數解析之前：設定錯誤導致啟動失敗時，版本資訊仍然要留在 log 裡。
    log_version()
    # MEM_TRACE=1 才啟用的 Python 配置快照（找每幀的記憶體洩漏）；沒設就是 None
    memtrace.start_if_enabled()

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.environ.get("CAMERAS_CONFIG"),
                        help="攝影機清單 JSON：[{camera_id, url}, ...]")
    parser.add_argument("--url", default=os.environ.get("SOURCE_URL"),
                        help="單機模式的來源 URL（無預設值，須由參數或環境變數提供）")
    parser.add_argument("--camera-id", default=os.environ.get("CAMERA_ID", "A1"))
    parser.add_argument("--vehicle-model",
                        default=os.environ.get("VEHICLE_MODEL", "yolo26s.pt"))
    parser.add_argument("--plate-model", default=os.environ.get("PLATE_MODEL"))
    parser.add_argument("--ocr-model", default=os.environ.get("OCR_MODEL"))
    parser.add_argument("--ocr-charset", default=os.environ.get("OCR_CHARSET"))
    parser.add_argument("--readability-model", default=os.environ.get("READABILITY_MODEL"),
                        help="可讀性 CNN 的 ONNX 檔（alpr/readability_cnn.py）；不給則用邏輯回歸")
    parser.add_argument("--grpc-port", type=int,
                        default=int(os.environ.get("GRPC_PORT", "50051")))
    parser.add_argument("--monitor-port", type=int,
                        default=int(os.environ.get("MONITOR_PORT", "5000")))
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--plate-conf", type=float, default=0.35)
    parser.add_argument("--imgsz", type=int, default=960,
                        help="960 對小目標（機車）明顯優於 640")
    args = parser.parse_args()

    # gRPC 驗證設定（IDP_AUTHORITY / IDP_REQUIRED_SCOPE）在載入模型**之前**
    # 檢查 —— 缺值就拒絕啟動（rpc/auth.py 的模組說明），不要等模型都載完
    # 才發現設定錯
    idp_config = load_idp_config()

    cameras = load_cameras(args)
    plate_model = load_models(args.vehicle_model, args.plate_model)
    detect_plates = make_plate_detector(plate_model, args.plate_conf)
    ocr = make_ocr(args.ocr_model, args.ocr_charset)
    readability_scorer = make_readability_scorer(args.readability_model,
                                                 "gpu" if _cuda_available() else "cpu")

    service = PerceptionService()
    service.set_engine_names(os.path.basename(args.vehicle_model),
                             ("paddleocr-onnx+readability-" + readability_scorer.model_version
                              if ocr and readability_scorer else "paddleocr-onnx" if ocr else "none"))

    threads = []
    for entry in cameras:
        camera_id = entry["camera_id"]
        # 追蹤用的攝影機不讀牌。CameraWorker 對 None 已有處理
        # （edge/worker.py 的 _read_plates 與 _run_ocr 都會直接跳過）。
        reads_plates = entry.get("plates", True)

        # 追蹤與平滑的狀態必須每支攝影機獨立，所以 detect_vehicles 是
        # CameraThread 的方法（它持有自己的 smoother），不能共用一個 closure。
        # 這造成循環依賴：worker 需要 thread 的方法、thread 又要持有 worker。
        # 用工廠打斷 —— thread 建好自己的狀態後回頭呼叫這個函式。
        def build_worker(detect_vehicles, camera_id=camera_id,
                         reads_plates=reads_plates):
            return CameraWorker(
                camera_id=camera_id,
                detect_vehicles=detect_vehicles,
                detect_plates=detect_plates if reads_plates else None,
                ocr=ocr if reads_plates else None,
                readability_scorer=readability_scorer if reads_plates else None,
                # **開機時沒有區域，這是刻意的。** cameras.json 不含 region
                # 欄位（業務層不輸出），區域的唯一真相是攝影機
                # 主檔，只走 ApplyCameraSettings 推播。開機到推播到達之間是
                # 「沒有區域＝全部保留」—— 多收幾台看得出來，套用一份不知道
                # 多舊的區域才危險。
                gate=ReadGate(),
            )

        # 帳密與 URL 分開存放，在這裡才合成。組出來的是未編碼的原始 URL，
        # 由來源層的 normalize_rtsp_url 統一編碼 —— 全系統只有那一個編碼點。
        url = build_rtsp_url(entry["url"], entry.get("username"),
                             entry.get("password"))

        # **每支攝影機都偵測、都讀牌**（2026-08-19 起）。
        #
        # 先前有「下游一律不偵測」這條規則，理由是「配對就會配錯，下游不偵測
        # 就沒有候選可以配錯」。**那條規則的前提隨著跨視角關聯一起消失了** ——
        # 現在不做任何跨機配對，兩支各自讀牌、各自比對白名單，車牌字串本身
        # 就是身分。不偵測的話就什麼都做不了。
        thread = CameraThread(camera_id, url,
                              worker_factory=build_worker,
                              service=service,
                              # 每支一份 —— 共用會讓追蹤器狀態互相破壞
                              vehicle_model=load_vehicle_model(
                                  args.vehicle_model, conf=args.conf,
                                  imgsz=args.imgsz),
                              max_loop_fps=LOOP_FPS_OVERRIDES.get(
                                  camera_id, MAX_LOOP_FPS))
        threads.append(thread)

        # 讓業務層推來的設定能直接改到這支攝影機。**每支各自註冊** ——
        # 設定套用發生在 gRPC 執行緒，攝影機執行緒同時在讀，
        # 由 worker 內部的鎖保護（見 CameraWorker.apply_settings）。
        service.register_settings_sink(
            camera_id,
            lambda settings, t=thread, cid=camera_id: t.apply_settings(
                reads_plates=settings.reads_plates,
                region=from_settings(cid, settings)))

    log.info("追蹤器：boxmot %s（ReID 權重 %s）",
             TRACKER_BACKEND, BOXMOT_REID_WEIGHTS or "不需要")
    # **印實際生效的迴圈上限，不是預設值。** 幀率直接決定讀牌的投票樣本數，
    # 而「設定沒吃到」與「設定生效但不夠」在 log 裡長得一模一樣。
    limits = "、".join(
        f"{c['camera_id']} "
        f"{LOOP_FPS_OVERRIDES.get(c['camera_id'], MAX_LOOP_FPS):.0f}"
        for c in cameras)
    log.info("迴圈幀率上限：%s", limits)

    # 監看端點靠這份清單判斷攝影機存不存在，必須在 HTTP 服務起來前填好
    _cameras[:] = [c["camera_id"] for c in cameras]
    _camera_threads[:] = threads

    server = grpc_server(service, args.grpc_port,
                         interceptors=[JwtAuthInterceptor(idp_config)])
    for thread in threads:
        thread.start()

    log.info("gRPC :%d（IDP 驗證 scope=%s），監看 http://0.0.0.0:%d，"
             "攝影機 %s，讀牌 %s",
             args.grpc_port, idp_config.required_scope, args.monitor_port,
             _cameras,
             [c["camera_id"] for c in cameras if c.get("plates", True)] or "無")

    try:
        ThreadingHTTPServer(("0.0.0.0", args.monitor_port),
                            MonitorHandler).serve_forever()
    except KeyboardInterrupt:
        log.info("收到中斷，停止服務")
    finally:
        for thread in threads:
            thread.stop()
        server.stop(grace=2)


# 業務層（LPSS.Realtime）每 20 秒送一個 HTTP/2 keepalive ping（它要及早
# 發現死連線）。gRPC server 預設的防濫用規則是「兩次資料之間的 ping 間隔
# 必須 >= 5 分鐘」，違規 2 次就 GOAWAY too_many_pings 砍整條連線 ——
# 讀牌串流閒置時可能斷線，而斷線到重連完成
# 的那幾秒發布的讀牌**沒有訂閱者、直接丟掉**。越閒越容易斷，車流密集
# 反而不斷（資料夾著 ping 就不算違規），與直覺相反。
# 10 秒：容許 client 的 20 秒並留一半餘裕；不設 0 —— 防濫用還是要在。
GRPC_SERVER_OPTIONS = [
    ("grpc.keepalive_permit_without_calls", 1),
    ("grpc.http2.min_ping_interval_without_data_ms", 10_000),
]


def grpc_server(service, port, interceptors=None):
    """啟動 gRPC server。interceptors 掛驗證（rpc/auth.py，外部審查 #3）。"""
    import grpc

    # 串流 RPC（SubscribePlateReads／SubscribeTrafficStats）每條**永久佔用**
    # 一個同步 worker —— 8 條長連線就把 GetHealth、GetSnapshot、
    # ApplyCameraSettings 等 unary 全堵死（外部審查 #5）。正常用量是
    # 業務層 3~4 條，32 給診斷工具與重連過渡留餘裕；執行緒閒置時成本
    # 只有記憶體
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=32),
                         options=GRPC_SERVER_OPTIONS,
                         interceptors=interceptors or ())
    lpss_pb2_grpc.add_PerceptionServiceServicer_to_server(service, server)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    return server


if __name__ == "__main__":
    main()
