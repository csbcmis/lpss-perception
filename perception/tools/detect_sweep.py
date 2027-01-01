"""離線掃描偵測設定：量「召回提升多少、誤報增加多少」的取捨曲線。

## 為什麼要離線

降偵測門檻會提高召回，也一定會讓誤報上升。
要量的是**兩邊的取捨**，不是「調了有沒有變好」。

## 量什麼

拿同一批完整畫面重播，每組設定跑一次，比較：

    偵測數/幀        總量。單看它分不出召回與誤報，要配下面兩項
    軌跡建立數       多出來的軌跡是真車還是雜訊？
    軌跡壽命 p50     **召回改善的直接證據** —— 偵測連續了，軌跡才活得久
    短命軌跡佔比     活不到 400 ms 的比例，這是要壓下去的數字
    B1 佔比          前後無相近偵測。漏檢改善的話它應該下降

**軌跡壽命變長 + 短命佔比下降 = 召回真的改善。**
如果只有偵測數變多但壽命沒變長，那多出來的多半是雜訊。

## 這支不動線上任何設定

只讀畫面、只印報表。要不要改設定是看完曲線之後的另一個決定。

用法：
    python tools/detect_sweep.py --frames ./frames/CAM1 --model yolo26m.pt
"""

import argparse
import glob
import os
import sys
import time

# **只有確認那真的是 perception 目錄才加進 sys.path。**
# 這支工具在容器裡是掛在 /tools 之類的地方，往上兩層會是根目錄「/」——
# 而根目錄下有 /ultralytics，加進去之後 `import ultralytics` 會抓到那個
# 空殼目錄（namespace package），錯誤訊息是「cannot import name YOLO
# from ultralytics (unknown location)」，非常難聯想到路徑問題。
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.isdir(os.path.join(_root, "perceive")):
    sys.path.insert(0, _root)

import numpy as np                                    # noqa: E402

from alpr.aggregate import MAX_SAMPLES                # noqa: E402
from alpr.gating import ReadGate                     # noqa: E402
from perceive.detector import Detector                # noqa: E402
from perceive.tracker_adapter import LocalTrackAdapter  # noqa: E402
from perceive.local_track import TrackState           # noqa: E402

SHORT_LIFE_MS = 400.0


def _inside(box, point):
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def _crop(image, bbox):
    x1 = max(0, int(bbox.x1))
    y1 = max(0, int(bbox.y1))
    x2 = min(image.shape[1], int(bbox.x2))
    y2 = min(image.shape[0], int(bbox.y2))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = image[y1:y2, x1:x2]
    return crop.copy() if crop.size else None


def _read_plate(worker, gate, camera_id, track, image, scene_ms, last_submit):
    """與線上一樣的投遞條件：過閘門、限速 200ms、樣本滿了就停。

    條件不一致的話，離線量到的樣本數與線上不可比。
    """
    from plates.job import OcrJob
    box = (track.bbox.x1, track.bbox.y1, track.bbox.x2, track.bbox.y2)
    if not gate.evaluate(box, image.shape[0]).ok:
        return
    if worker.sample_count(camera_id, track.instance_id) >= MAX_SAMPLES:
        return
    if scene_ms - last_submit.get(track.instance_id, -1e9) < 200:
        return
    last_submit[track.instance_id] = scene_ms
    crop = _crop(image, track.bbox)
    if crop is None:
        return
    worker.process(OcrJob(
        camera_id=camera_id, local_track_id=track.instance_id,
        image=crop, vehicle_box=tuple(int(v) for v in box),
        frame_height=image.shape[0], scene_time_ms=scene_ms,
        created_monotonic_ms=scene_ms))
# 假設的幀間隔。畫面是連續存下來的，重播時沒有真實 PTS，
# 用固定間隔讓不同設定之間的壽命可以互相比較。
FRAME_INTERVAL_MS = 77.0     # 約 13 fps，與實測的推論速率一致


def frame_paths(directory, limit=None):
    """**只回傳路徑，不預先載入。**

    2000 張 1080p 全載進記憶體約 12 GB，會記憶體不足。改成邊讀邊處理，記憶體只需要一張。
    """
    paths = sorted(glob.glob(os.path.join(directory, "*.jpg")))
    return paths[:limit] if limit else paths


def read_frame(path):
    import cv2
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


# 業務層要求的最少樣本數。**投票是以軌跡為單位的** ——
# 一台車被拆成三段、每段兩個樣本，三段全部會被判 TooFewSamples 壓掉，
# 比不拆還糟。所以「拿得到 >= 3 個樣本的軌跡數」才是讀牌真正的產出。
MIN_SAMPLES_FOR_BUSINESS = 3


class _NullMetrics:
    def write(self, *args, **kwargs):
        pass


def make_plate_worker(plate_model, ocr_model, charset, device):
    """建一個**不啟動執行緒**的 PlateWorker，直接同步呼叫它的處理函式。

    這樣離線量到的行為與線上完全一致 —— 自己另寫一份讀牌流程，
    量到的就是另一套程式的表現，那沒有意義。
    """
    if not plate_model:
        return None
    from plates.job import JobQueue
    from plates.worker import PlateWorker
    queue = JobQueue()
    return PlateWorker(queue, _NullMetrics(), plate_model_path=plate_model,
                       ocr_model_path=ocr_model, charset_path=charset,
                       device=device)


def run(paths, camera_id, model, imgsz, conf, device=None, window=None,
        plate_worker=None):
    """跑一組設定，回傳統計。

    `window` 是 `(x1, y1, x2, y2)` 的有效幾何窗口。

    **量的是「穿過窗口時的偵測連續性」，不是「在窗口內誕生」。**
    實測車輛在窗口上方（畫面遠端 y≈105）就被偵測到，然後往下穿過窗口 ——
    「在窗口內誕生」因此永遠是 0，那個指標定義錯了。

    交接只可能發生在窗口內，而那裡的目標最小。所以要看的是：
    車經過那一段時，偵測有沒有連續、軌跡有沒有斷。
    """
    detector = Detector(camera_id, model, imgsz=imgsz, conf=conf,
                        device=device)
    adapter = LocalTrackAdapter(camera_id)
    detections_total = 0
    lifetimes = []
    # instance_id → 在窗口內被觀測到幾次
    window_hits = {}
    window_detections = 0
    gate = ReadGate()
    plate_reads = 0
    last_submit = {}
    started = time.monotonic()
    for index, path in enumerate(paths):
        image = read_frame(path)
        if image is None:
            continue
        scene_ms = int(index * FRAME_INTERVAL_MS)
        detections, _ = detector.infer(image)
        detections_total += len(detections)
        tracks = adapter.update(detections, scene_time_ms=scene_ms,
                                monotonic_ms=scene_ms)
        if window:
            for detection in detections:
                foot = detection.bbox.foot_point()
                if _inside(window, (foot.x, foot.y)):
                    window_detections += 1
        for track in tracks:
            if track.foot_point is not None and window and                     _inside(window, (track.foot_point.x, track.foot_point.y)):
                window_hits[track.instance_id] =                     window_hits.get(track.instance_id, 0) + 1
            if track.state is TrackState.LOST and track.age_ms() is not None:
                lifetimes.append(track.age_ms())
            # ── 讀牌：走與線上完全相同的路徑 ────────────────────────
            if plate_worker is not None and track.bbox is not None and \
                    track.state is not TrackState.LOST:
                _read_plate(plate_worker, gate, camera_id, track, image,
                            scene_ms, last_submit)
    # 收尾：把還活著的也算進來，否則長壽的軌跡會被系統性排除，
    # 而那正好會讓「壽命變長」這個改善看不出來
    scene_ms = int(len(paths) * FRAME_INTERVAL_MS)
    for track in adapter.update([], scene_time_ms=scene_ms,
                                monotonic_ms=scene_ms + 10_000):
        if track.state is TrackState.LOST and track.age_ms() is not None:
            lifetimes.append(track.age_ms())

    elapsed = time.monotonic() - started
    lifetimes.sort()
    short = sum(1 for a in lifetimes if a < SHORT_LIFE_MS)
    hits = sorted(window_hits.values())
    # 讀牌產出：**拿得到 >= 3 個樣本的軌跡數**才是業務層真正要的
    usable = 0
    distinct = set()
    if plate_worker is not None:
        plate_reads = plate_worker.read_count
        for voted in plate_worker.results():
            if voted.sample_count >= MIN_SAMPLES_FOR_BUSINESS:
                usable += 1
                distinct.add(voted.plate)
    return {
        "plate_reads": plate_reads,
        "plate_usable": usable,
        "plate_distinct": len(distinct),
        # 穿過窗口的軌跡數
        "win_tracks": len(hits),
        # **每條軌跡在窗口內被連續觀測到幾次** —— 這是交接可用的觀測量。
        # 次數越多，跨機關聯越有機會成立。
        "win_hits_p50": hits[len(hits) // 2] if hits else 0,
        # 窗口內只被看到一次的軌跡佔比 —— 這是要壓下去的數字
        "win_once_pct": (100.0 * sum(1 for h in hits if h <= 1) / len(hits)
                         if hits else 0.0),
        "win_det_per_frame": window_detections / max(1, len(paths)),
        "imgsz": imgsz,
        "conf": conf,
        "detections_per_frame": detections_total / max(1, len(paths)),
        "tracks": len(lifetimes),
        "lifetime_p50": lifetimes[len(lifetimes) // 2] if lifetimes else 0,
        "lifetime_p90": (lifetimes[int(len(lifetimes) * 0.9)]
                         if lifetimes else 0),
        "short_pct": 100.0 * short / len(lifetimes) if lifetimes else 0.0,
        "fps": len(paths) / elapsed if elapsed else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, help="完整畫面的目錄")
    parser.add_argument("--camera", default="SWEEP")
    parser.add_argument("--model", default=os.environ.get("VEHICLE_MODEL",
                                                          "yolo26m.pt"))
    parser.add_argument("--device", default=os.environ.get("YOLO_DEVICE"))
    parser.add_argument("--limit", type=int, help="只用前 N 張")
    parser.add_argument("--imgsz", default="960,1280",
                        help="要掃的 imgsz，逗號分隔")
    parser.add_argument("--conf", default="0.30,0.25,0.20,0.15",
                        help="要掃的信心門檻，逗號分隔")
    parser.add_argument("--plate-model", default=os.environ.get("PLATE_MODEL"))
    parser.add_argument("--ocr-model", default=os.environ.get("OCR_MODEL"))
    parser.add_argument("--ocr-charset", default=os.environ.get("OCR_CHARSET"))
    parser.add_argument("--window",
                        help="有效幾何窗口 x1,y1,x2,y2 —— 給了就另外報窗口內的")
    args = parser.parse_args()

    paths = frame_paths(args.frames, args.limit)
    if not paths:
        raise SystemExit(f"{args.frames} 裡沒有畫面")
    first = read_frame(paths[0])
    print(f"畫面 {len(paths)} 張（{first.shape[1]}x{first.shape[0]}）"
          f"／模型 {args.model}")
    del first
    print()
    window = None
    if args.window:
        window = tuple(float(v) for v in args.window.split(","))
        print(f"有效幾何窗口 {window}")
        print()
    header = ("imgsz  conf  偵測/幀  軌跡數  壽命p50  短命%  "
              "│ 穿過軌跡  窗口觀測p50  只看一次%  "
              "│ 讀牌  可用車牌  不同車牌  │ fps")
    print(header)
    print("-" * len(header))

    baseline = None
    for imgsz in [int(v) for v in args.imgsz.split(",")]:
        for conf in [float(v) for v in args.conf.split(",")]:
            worker = make_plate_worker(args.plate_model, args.ocr_model,
                                       args.ocr_charset, args.device)
            stats = run(paths, args.camera, args.model, imgsz, conf,
                        args.device, window, worker)
            if baseline is None:
                baseline = stats
            print("%5d  %.2f  %6.2f  %6d  %7.0f  %5.1f  │ %8d  %11d  %9.1f"
                  "  │ %4d  %8d  %8d  │ %4.1f" % (
                      stats["imgsz"], stats["conf"],
                      stats["detections_per_frame"], stats["tracks"],
                      stats["lifetime_p50"], stats["short_pct"],
                      stats["win_tracks"], stats["win_hits_p50"],
                      stats["win_once_pct"],
                      stats["plate_reads"], stats["plate_usable"],
                      stats["plate_distinct"], stats["fps"]))

    print()
    print("怎麼讀這張表：")
    print("  **看窗口那幾欄** —— 交接只可能發生在那裡，而那裡的目標最小。")
    print("  窗口觀測數 p50 變大 + 只看到一次% 下降 → 交接可用的觀測變多")
    print("  整體變好但窗口內沒變 → 對交接沒有幫助")
    print("  壽命 p50 變長 + 短命% 下降  →  召回真的改善了")
    print("  偵測/幀變多但壽命沒變長      →  多出來的多半是雜訊")
    print("  推論 fps 掉太多              →  即使有效也可能吃不消")
    print()
    print("**讀牌那三欄要一起看**，不能只顧交接。")
    print("  可用車牌 = 拿得到 >= 3 個樣本的軌跡數（業務層的門檻）。")
    print("  軌跡碎裂會把樣本拆散，每段都湊不到 3 個 —— 比不拆還糟。")
    print("  **要找的是交接與讀牌同時變好的設定**，不是拿一邊換另一邊。")
    print()
    print("**這支不改任何線上設定。** 精確率優先，")
    print("降門檻換來的召回若伴隨雜訊上升，那是虧的。")


if __name__ == "__main__":
    main()
