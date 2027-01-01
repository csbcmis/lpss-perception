"""Metrics 寫出 —— JSONL 到檔案，不走 stdout。

## 為什麼不走 stdout

兩個實測理由：

1. **容器 log 會輪替。** 實測感知層只保留最近約 22 分鐘。Phase 1 要跑 15 小時 soak，
   走 stdout 會被吃掉大半 —— 上一輪整夜觀察就是這樣只剩下 22 分鐘可用。
2. **要能被程式讀。** 目前比較數字得用正則從中文 log 裡刮，非常脆
   （曾經因為一個無效的正則得到 0，差點誤判功能沒部署）。JSONL 直接 json.loads 就好。

人看的敘述照舊走 stdout（logging），這裡只寫機器讀的。

## 為什麼是每秒聚合而不是逐幀

逐幀寫 15 小時是 30 × 54000 ≈ 160 萬筆，檔案大且分析慢，而且逐幀的值本身沒有意義 ——
要看的是分佈。所以：

    每秒一筆聚合（含 p50 / p95 / p99 / max）
    異常事件另外逐筆寫（讀取阻塞、重連、PTS 倒退）

**異常一定要逐筆寫且帶時間戳。** 凍結事件要能跟獨立探針的 log 對時，
那是判斷「停送在不在我們程式裡」的唯一辦法 —— 聚合值對不了時。
"""

import hashlib
import json
import os
import sys
import threading
import time


def percentile(ordered, pct):
    """從**已排序**的序列取百分位。空序列回傳 0.0。

    刻意要求呼叫端先排序：一秒內的樣本會被連續取 p50/p95/p99/max，
    在函式內部各排一次是浪費。
    """
    if not ordered:
        return 0.0
    index = int(round((len(ordered) - 1) * pct / 100.0))
    return float(ordered[min(index, len(ordered) - 1)])


def summarize(samples):
    """把一組樣本壓成 schema 規定的統計欄位。"""
    ordered = sorted(samples)
    return {
        "count": len(ordered),
        "p50": percentile(ordered, 50),
        "p95": percentile(ordered, 95),
        "p99": percentile(ordered, 99),
        "max": percentile(ordered, 100),
    }


def source_provenance():
    """量測期間跑的到底是哪一版程式 —— 回傳可驗證的指紋。

    程式可能是掛載進容器而不在映像裡，光看映像版本答不出「這段時間跑的是哪一版」。
    把指紋寫進 metrics 檔案第一行，事後就能精確對回某一個 commit。

    內容正規化成 LF 再雜湊 —— 開發機是 Windows（CRLF）、容器是 Linux，
    不正規化的話同一份程式在兩邊算出來的值不同。這個坑 `version.py` 已經踩過。
    """
    digests = {}
    for entry in sys.path:
        if not entry or not os.path.isdir(entry):
            continue
        for package in ("capture", "perceive", "plates", "handoff"):
            directory = os.path.join(entry, package)
            if not os.path.isdir(directory):
                continue
            for name in sorted(os.listdir(directory)):
                if not name.endswith(".py"):
                    continue
                key = f"{package}/{name}"
                if key in digests:
                    continue
                path = os.path.join(directory, name)
                try:
                    with open(path, "rb") as handle:
                        content = handle.read().replace(b"\r\n", b"\n")
                except OSError:
                    continue
                digests[key] = hashlib.sha256(content).hexdigest()[:12]
    aggregate = hashlib.sha256(
        "".join(f"{k}:{v}" for k, v in sorted(digests.items())).encode()
    ).hexdigest()[:12]
    return {
        "source_fingerprint": aggregate,
        "source_files": digests,
        "git_sha": os.environ.get("GIT_SHA", "(未提供)"),
        "build_id": os.environ.get("CODE_VERSION", "(未提供)"),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


class MetricsWriter:
    """執行緒安全的 JSONL 寫出器。

    每一筆都帶 schema 規定的四個共用欄位：

        ts_stream_ms      串流時間（可能為 None —— 沒有 PTS 時不要偽造成 0）
        ts_monotonic_ns   本機單調時鐘
        camera_id
        metric_type

    **每筆都 flush。** soak test 期間如果程式被強制結束，
    沒 flush 的內容會整段消失 —— 而最想看的偏偏就是崩潰前那幾筆。
    每秒一筆的量級下，flush 的成本可以忽略。
    """

    def __init__(self, path, camera_id, write_provenance=True):
        self._path = path
        self._camera_id = camera_id
        self._lock = threading.Lock()
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._handle = open(path, "a", encoding="utf-8")
        if write_provenance:
            # 每次開檔就寫一筆，重啟後也看得出換版沒有
            self.write("provenance", source_provenance())

    def write(self, metric_type, payload, stream_time_ms=None):
        """寫一筆。`payload` 的欄位直接展開在頂層，方便後續用 jq／pandas 讀。"""
        record = {
            "ts_stream_ms": stream_time_ms,
            "ts_monotonic_ns": time.monotonic_ns(),
            "ts_wallclock": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "camera_id": self._camera_id,
            "metric_type": metric_type,
        }
        record.update(payload)
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            self._handle.write(line + "\n")
            self._handle.flush()

    def close(self):
        with self._lock:
            self._handle.close()
