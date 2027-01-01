"""錄製 RTSP 串流存檔，供之後反覆驗證使用。

為什麼需要這個工具：現場每次車流不同，改了參數無法判斷是變好還是剛好遇到
不同的車。有了固定素材，改一次參數 30 秒就知道結果，而且是同一批車、可比對，
也不必守在現場等車來。

為什麼用 ffmpeg -c copy 而不是 OpenCV 逐幀重寫：
    重編碼會破壞遠距離車牌的小字元細節。
    -c copy 直接複製原始位元流，畫質完全無損，CPU 幾乎不耗。

為什麼強制 TCP：UDP 掉包會產生破損幀，車牌可能剛好落在破損區。

用法：
    python record.py --url rtsp://... --camera-id CAM1 --minutes 20
    python record.py --config cameras.json --minutes 20      # 多機同步錄
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

# URL 處理與 edge/sources.py 共用 —— 兩份實作會漂移，然後變成
# 「錄影工具連得上、worker 連不上」這種極難追查的問題。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from urls import mask_url, normalize_rtsp_url  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("record")

SEGMENT_SECONDS = 300      # 分段長度，避免單檔過大且中斷時只損失最後一段
PROGRESS_EVERY = 30.0

# ffmpeg 的已知無害訊息。部分攝影機的 HEVC packet 不帶 PTS，segment muxer
# 會就此發出 deprecated 警告，但實測輸出檔的幀數、時長與 moov 均正常。
# 過濾掉它，否則每次錄影都跳警告，真正的問題（掉流、認證失敗）會被淹沒。
# 試過 -fflags +genpts 無效，對 -c copy 的 RTSP 輸入不生效。
BENIGN_FFMPEG_MESSAGES = (
    "Timestamps are unset in a packet for stream",
)


def probe_stream(url):
    """用 ffprobe 取得解析度與幀率，寫進 metadata 供之後換算像素尺寸。

    失敗不中斷錄影 —— metadata 缺欄位比錄不到素材輕微得多。
    """
    exe = shutil.which("ffprobe")
    if not exe:
        return {}
    cmd = [
        exe, "-v", "error", "-rtsp_transport", "tcp",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,codec_name",
        "-of", "json", "-i", url,
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=20, text=True)
        streams = json.loads(out.stdout or "{}").get("streams") or []
        return streams[0] if streams else {}
    except Exception as exc:
        log.warning("ffprobe 失敗（不影響錄影）：%s", exc)
        return {}


def start_ffmpeg(url, out_dir, camera_id, minutes):
    """啟動一個 ffmpeg 分段錄影 process。

    stdin 保持開啟，停止時寫入 'q' 讓 ffmpeg 正常收尾 —— 直接 kill 會導致
    mp4 缺少 moov atom 而完全無法播放，整段素材報廢。
    """
    exe = shutil.which("ffmpeg")
    pattern = os.path.join(out_dir, f"{camera_id}_%Y%m%d_%H%M%S.mp4")
    cmd = [
        exe,
        "-hide_banner", "-loglevel", "warning",
        "-rtsp_transport", "tcp",
        "-i", url,
        "-c", "copy",
        "-an",                          # 不需要音訊
        "-f", "segment",
        "-segment_time", str(SEGMENT_SECONDS),
        "-reset_timestamps", "1",
        "-strftime", "1",
        pattern,
    ]
    if minutes > 0:
        cmd.insert(-1, "-t")
        cmd.insert(-1, str(int(minutes * 60)))

    log_path = os.path.join(out_dir, f"{camera_id}_ffmpeg.log")
    log_fp = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=log_fp, stderr=log_fp,
    )
    return proc, log_fp


def stop_ffmpeg(proc):
    """要求 ffmpeg 正常結束，逾時才強制終止。"""
    if proc.poll() is not None:
        return
    try:
        proc.stdin.write(b"q")
        proc.stdin.flush()
    except Exception:
        pass
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        log.warning("ffmpeg 未在 15 秒內結束，強制終止（該段檔案可能損壞）")
        proc.kill()


def real_ffmpeg_errors(log_path):
    """讀 ffmpeg log，濾掉已知無害訊息後回傳真正需要注意的行。"""
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as fp:
            lines = [ln.strip() for ln in fp if ln.strip()]
    except OSError:
        return []
    return [ln for ln in lines
            if not any(b in ln for b in BENIGN_FFMPEG_MESSAGES)]


def dir_size_mb(path, prefix):
    """統計指定前綴的 mp4 總大小，供進度顯示。"""
    total = 0
    for f in os.listdir(path):
        if f.startswith(prefix) and f.endswith(".mp4"):
            total += os.path.getsize(os.path.join(path, f))
    return total / 1024 / 1024


def load_targets(args):
    """整理出要錄的攝影機清單：[(camera_id, raw_url), ...]"""
    if args.config:
        with open(args.config, "r", encoding="utf-8") as fp:
            cams = json.load(fp)
        return [(c["camera_id"], c["url"]) for c in cams]
    if not args.url:
        raise SystemExit("需要 --url 或 --config")
    return [(args.camera_id, args.url)]


def main():
    """錄製並輸出 metadata。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", help="RTSP URL（原始未編碼）")
    parser.add_argument("--camera-id", default="cam1")
    parser.add_argument("--config", help="多機錄影用的 JSON：[{camera_id, url}, ...]")
    parser.add_argument("--minutes", type=float, default=20, help="0 表示錄到手動中斷")
    parser.add_argument("--out", default=None, help="輸出目錄，預設 recordings/<時間>")
    args = parser.parse_args()

    if not shutil.which("ffmpeg"):
        raise SystemExit("找不到 ffmpeg，請確認已安裝且在 PATH 中")

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out or os.path.join(base, "recordings", stamp)
    os.makedirs(out_dir, exist_ok=True)

    targets = load_targets(args)
    log.info("輸出目錄：%s", out_dir)
    log.info("錄製 %d 支攝影機，時長 %s",
             len(targets), "手動中斷" if args.minutes == 0 else f"{args.minutes} 分鐘")

    procs = []
    meta = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "started_epoch_ms": int(time.time() * 1000),
        "segment_seconds": SEGMENT_SECONDS,
        "cameras": [],
    }

    for camera_id, raw_url in targets:
        url = normalize_rtsp_url(raw_url)
        info = probe_stream(url)
        log.info("[%s] %s  %sx%s %s @ %s",
                 camera_id, mask_url(url), info.get("width", "?"),
                 info.get("height", "?"), info.get("codec_name", "?"),
                 info.get("avg_frame_rate", "?"))
        proc, log_fp = start_ffmpeg(url, out_dir, camera_id, args.minutes)
        procs.append((camera_id, proc, log_fp))
        meta["cameras"].append({
            "camera_id": camera_id,
            "url_masked": mask_url(url),
            "width": info.get("width"),
            "height": info.get("height"),
            "codec": info.get("codec_name"),
            "avg_frame_rate": info.get("avg_frame_rate"),
        })

    meta_path = os.path.join(out_dir, "recording.json")
    with open(meta_path, "w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=2)

    t0 = time.time()
    next_progress = t0 + PROGRESS_EVERY
    try:
        while True:
            alive = [p for _, p, _ in procs if p.poll() is None]
            if not alive:
                log.info("所有 ffmpeg 已結束")
                break
            now = time.time()
            if now >= next_progress:
                parts = [f"{cid} {dir_size_mb(out_dir, cid):.0f}MB" for cid, _, _ in procs]
                log.info("%.0fs：%s", now - t0, "、".join(parts))
                sys.stdout.flush()
                next_progress = now + PROGRESS_EVERY
            time.sleep(1.0)
    except KeyboardInterrupt:
        log.info("收到中斷，要求 ffmpeg 正常收尾…")
    finally:
        for _, proc, _ in procs:
            stop_ffmpeg(proc)
        for _, _, fp in procs:
            fp.close()

        meta["ended_utc"] = datetime.now(timezone.utc).isoformat()
        meta["ended_epoch_ms"] = int(time.time() * 1000)
        meta["duration_sec"] = round(time.time() - t0, 1)
        with open(meta_path, "w", encoding="utf-8") as fp:
            json.dump(meta, fp, ensure_ascii=False, indent=2)

        log.info("結束，共 %.0f 秒", time.time() - t0)
        for cid, _, _ in procs:
            files = sorted(f for f in os.listdir(out_dir)
                           if f.startswith(cid) and f.endswith(".mp4"))
            log.info("[%s] %d 段、%.0f MB", cid, len(files), dir_size_mb(out_dir, cid))
            errs = real_ffmpeg_errors(os.path.join(out_dir, f"{cid}_ffmpeg.log"))
            for line in errs[:5]:
                log.warning("[%s] ffmpeg: %s", cid, line)
            if len(errs) > 5:
                log.warning("[%s] 另有 %d 行，見 %s_ffmpeg.log", cid, len(errs) - 5, cid)
            if not files:
                log.error("[%s] 沒有產出任何檔案，錄影失敗", cid)
        log.info("素材目錄：%s", out_dir)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
