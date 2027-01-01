"""三個具體影像來源。

它們只實作「怎麼拿到一張 BGR 影像」，時戳單調性、重連退避、fps 統計都由
FrameSource 基底類負責 —— 那些邏輯已在 tests/test_source.py 完整覆蓋，
不會因為多一個來源而重複出錯。

  RtspSource   H.265 RTSP，30 fps。目前的主力，取樣機會多且頻寬適中。
  MjpegSource  HTTP multipart，5 fps。單幀品質最好（每幀約 454 KB vs
               H.265 的 38 KB），需要極致畫質時使用。
  FileSource   錄影檔回放。調參用 —— 現場車流每次不同，固定素材才能比較
               參數改動的效果。

錯誤約定：`_read_raw()` 拋例外表示連線壞掉、需要重連；回傳 None 表示這一刻
沒有新幀但連線仍好。基底類依此決定是否觸發退避重連。
"""

import base64
import logging
import os
import socket
import threading
import time
import urllib.error
import urllib.request

import cv2
import numpy as np

from capture.store import LatestFrameStore
from urls import normalize_rtsp_url, split_http_credentials

from .source import FrameSource, MjpegParser

log = logging.getLogger(__name__)

DEFAULT_OPEN_TIMEOUT = 10.0
DEFAULT_CHUNK = 65536


# RTSP 的開啟／讀取逾時（毫秒）。**預設是 30 秒，停送時畫面就會凍結那麼久。**
#
# 5 秒的取法：來源 30 fps，正常兩幀間隔 33 ms，5 秒是它的 150 倍 ——
# 不會把「這一刻剛好沒有新幀」誤判成斷線，又能把凍結從 30 秒砍到 5 秒。
# 調小到接近幀間隔會開始亂重連，那比凍結更糟（每次重連都要重新握手）。
OPEN_TIMEOUT_MS = 5000
READ_TIMEOUT_MS = 5000

# 處理端等讀取執行緒的上限，一律是「對應的 OpenCV 逾時＋2 秒」：讀取執行緒
# 最多卡在一次 OpenCV 呼叫裡，逾時一到它自己就會回來，2 秒是排程餘裕。
# 這三個值加上基底的退避決定單次 read() 的最壞時間（約 215 秒），而業務層拿
# 60 秒普查當每支攝影機的心跳（超過 5 分鐘沒收到就記 Error）—— 調大之前先算那筆帳。
OPEN_WAIT_S = OPEN_TIMEOUT_MS / 1000.0 + 2.0        # 等讀取執行緒回報開啟結果
FIRST_FRAME_WAIT_S = READ_TIMEOUT_MS / 1000.0 + 2.0  # 新連線等首幀
JOIN_WAIT_S = READ_TIMEOUT_MS / 1000.0 + 2.0         # 關閉時等讀取執行緒結束

# 已拿過首幀之後，處理端等下一張的上限。逾時回 None（「這一刻沒有新幀」），
# 由基底累積到 10 秒才判停滯 —— 有些攝影機在低光時會降幀率。
TAKE_TIMEOUT_S = 1.0


class SourceUnavailable(RuntimeError):
    """來源無法開啟或已中斷，交由基底類重連。"""


class _RtspReader(threading.Thread):
    """一條 RTSP 連線的讀取執行緒：唯一的工作是 `cap.read()` → `store.replace()`。

    **`VideoCapture` 的建立、讀取、釋放全部在這條執行緒裡。** OpenCV 的
    `VideoCapture` 不是執行緒安全的；處理端從不碰它，只碰 store。因此不存在
    「別的執行緒在讀取中途 release」這種情況，關不掉時也不會被誰硬釋放。

    **它自己不重連。** 失敗（含讀取逾時）就把錯誤記下、關掉 store 喚醒處理端、
    結束 —— 重連一律回到 `FrameSource._reconnect`，那裡有退避。8 月的 PyAV 版
    擷取層（`capture/pyav_source.py`）是固定 2 秒重連，寫在退避修正之前，
    直接用會重現「兩支攝影機與其網頁一起鎖死」。
    """

    daemon = True

    def __init__(self, source_id, capture_factory, store):
        super().__init__(name=f"rtsp-{source_id}")
        self.source_id = source_id
        self._factory = capture_factory
        self._store = store
        self._stop_event = threading.Event()
        # 開啟結果出爐（成功或失敗）時設定，處理端的 _open() 等這個
        self.opened = threading.Event()
        # 開啟成功才設 True。**開啟失敗與讀取失敗要分開**：開好後第一張就讀
        # 失敗時 error 可能在 _open() 檢查前就寫入了，只看 error 會把它誤判成
        # 開啟失敗 —— 那條路徑不經過 _read_raw，基底就少記一次重連。
        self.open_ok = False
        # 第一個錯誤。**必須在 store.close() 之前寫入** —— 處理端被 close 喚醒時
        # 要看得到它，否則會把逾時前殘留在槽裡的舊畫面當成新的交出去。
        self.error = None
        self.width = 0
        self.height = 0
        self.declared_fps = 0.0
        self._lock = threading.Lock()
        self._window_frames = 0
        self._window_read_ms = []

    def stop(self):
        """要求結束。卡在 cap.read() 裡時，最多等到 OpenCV 的讀取逾時才會生效。"""
        self._stop_event.set()

    def pop_window(self):
        """取出並清空這一窗的 (讀到幀數, 單次 read 耗時清單)。"""
        with self._lock:
            out = (self._window_frames, self._window_read_ms)
            self._window_frames = 0
            self._window_read_ms = []
        return out

    def _read(self, cap):
        """讀一幀。獨立成方法，實測腳本可以包一層注入停頓。"""
        return cap.read()

    def run(self):
        cap = None
        try:
            cap = self._factory()
            if not cap.isOpened():
                raise SourceUnavailable(f"RTSP 開啟失敗：{self.source_id}")
            self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            # 只供 log 參考 —— 這個值不可信，現在也沒有任何邏輯依賴它
            self.declared_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self.open_ok = True
            self.opened.set()
            while not self._stop_event.is_set():
                started = time.monotonic()
                try:
                    ok, image = self._read(cap)
                finally:
                    # **失敗與例外的耗時也要記。** 5 秒讀取逾時正是「擷取讀取最大」
                    # 要抓的東西；只記成功的話，最該看到的那一筆永遠不會出現。
                    read_ms = (time.monotonic() - started) * 1000.0
                    with self._lock:
                        self._window_read_ms.append(read_ms)
                if not ok or image is None:
                    # 讀不到幀對 RTSP 幾乎都是連線問題（含 5 秒讀取逾時）
                    raise SourceUnavailable(f"[{self.source_id}] 讀取失敗")
                with self._lock:
                    self._window_frames += 1
                self._store.replace((image, time.monotonic()))
        except Exception as exc:                          # noqa: BLE001
            # 攔全部：這條執行緒靜靜死掉等於整支攝影機黑掉，任何例外都要
            # 變成錯誤交回處理端，由基底記錄並退避重連。
            self.error = exc
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception as exc:                  # noqa: BLE001
                    log.debug("[%s] 釋放 VideoCapture 時發生錯誤（忽略）：%s",
                              self.source_id, exc)
            self.opened.set()       # 開啟失敗時喚醒等待中的 _open()
            self._store.close()     # 喚醒等待中的處理端（error 已先寫入）


class RtspSource(FrameSource):
    """RTSP 串流：讀取執行緒持續讀、處理端取最新的一張。強制 TCP ——
    UDP 掉包會產生破損幀，車牌可能剛好落在破損區。

    **為什麼要另開讀取執行緒（2026-10-15）。** 先前是處理端自己讀：每次讀幀前
    用 `elapsed × CAP_PROP_FPS` 估計累積了幾張、`grab()` 丟掉（drain）。那是
    開迴圈估計，而攝影機自報的 30 fps 不可信 —— 實際送幀只要略慢（29.97 就夠），
    就會估多、多出來的 `grab()` 阻塞等未來的幀、這一圈變長、下一圈估更多，
    收斂在每圈丟 15 張讀 1 張，處理 fps 掉到到達率的約 1/16。改用「讀取執行緒
    跟著實際速度讀，處理端拿最新那張」（`LatestFrameStore`，容量 1，8/13 的
    Capture Spike 驗證過的架構），不估計任何東西。

    **交接槽只保證「處理端不會落後於讀取執行緒超過一張」**；攝影機、網路、TCP、
    FFmpeg 內部的積壓它看不到。讀取執行緒是否追得上，看它單次 `read()` 的
    耗時分布：追平時要等下一張（p50 約等於幀間隔），落後時緩衝裡已有幀、
    只花解碼時間 —— 見 `pop_capture_stats`。

    **逾時只有一種方式有效**（2026-08-12 實測，容器內 OpenCV 5.0）：

        環境變數 OPENCV_FFMPEG_CAPTURE_OPTIONS 的 timeout / stimeout   無效
        cap.set(...)                                                  無效
        **VideoCapture 的參數清單建構子                                 有效**

    用不可路由位址量：不帶參數 30.1 秒、`OPEN_TIMEOUT_MSEC=3000` 為 3.0 秒。
    串流停送時 `read()` 會卡滿逾時值才回來，畫面就凍結那麼久。
    調成 5 秒不解決「為什麼停送」，但把凍結時間砍掉 6 倍。

    **任何時刻每支攝影機只能有一條連線。** 攝影機的同時 session 數有限，
    超過時會被拒絕，還可能連累既有連線之後重連失敗。所以上一條讀取
    執行緒沒結束（它還握著 VideoCapture）就不開新的 —— 見 `_open`。
    """

    def __init__(self, source_id, url, **kwargs):
        super().__init__(source_id=source_id, **kwargs)
        self._raw_url = url
        self._reader = None
        self._store = None
        self._got_first = False
        # 已關閉連線的累計。每條連線一個新的 store，它的計數從 0 開始 ——
        # 不累加的話 main.py 用「這次減上次」算每分鐘差值會變成負數。
        self._dropped_closed = 0
        # 換連線時，上一條讀取執行緒還沒被取走的分鐘樣本先併到這裡
        self._pending_frames = 0
        self._pending_read_ms = []
        self._handoff_ages_ms = []      # 只有處理端執行緒會碰，不必加鎖

    @property
    def dropped_frames(self):
        """沒被處理端取走就被新幀覆蓋的張數（跨連線累計）。

        處理速度低於到達率時本來就該持續成長 —— 那是「丟舊畫面、只處理最新」
        的設計，不是錯誤。
        """
        store = self._store
        current = store.snapshot_counters()["replaced_count"] if store else 0
        return self._dropped_closed + current

    def pop_capture_stats(self):
        """取出並清空這一窗的擷取端統計，給 main.py 每 60 秒那一行用。

        回傳 frames（讀取執行緒讀到幾張）、read_ms（它每次 read() 的耗時）、
        handoff_age_ms（處理端取到時，那張已經在槽裡放多久）。
        """
        frames, read_ms = self._pending_frames, self._pending_read_ms
        self._pending_frames, self._pending_read_ms = 0, []
        if self._reader is not None:
            more_frames, more_read_ms = self._reader.pop_window()
            frames += more_frames
            read_ms = read_ms + more_read_ms
        ages, self._handoff_ages_ms = self._handoff_ages_ms, []
        return {"frames": frames, "read_ms": read_ms, "handoff_age_ms": ages}

    def _retire_store(self):
        """把目前這條連線的計數與未取走的樣本併入累計。"""
        if self._store is not None:
            self._dropped_closed += \
                self._store.snapshot_counters()["replaced_count"]
            self._store = None
        if self._reader is not None:
            frames, read_ms = self._reader.pop_window()
            self._pending_frames += frames
            self._pending_read_ms.extend(read_ms)

    def _open(self):
        previous = self._reader
        if previous is not None and previous.is_alive():
            # **上一條沒結束就不開新的。** 基底的 _reconnect() 會吞掉 _close()
            # 的結果照樣呼叫 _open()，所以這個把關必須在這裡，不能只放在 _close()。
            previous.join(JOIN_WAIT_S)
            if previous.is_alive():
                log.error("[%s] 上一條 RTSP 讀取執行緒仍未結束，不開新連線 "
                          "（攝影機 session 數有限，開第二條可能連累既有連線）",
                          self.source_id)
                raise SourceUnavailable(
                    f"[{self.source_id}] 上一條連線尚未釋放")
        self._retire_store()

        # rtsp_transport 只能透過環境變數傳遞 —— 這一項 OpenCV 沒有對應的參數。
        # 在啟動讀取執行緒之前設好，VideoCapture 在那條執行緒裡建立時讀得到。
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        url = normalize_rtsp_url(self._raw_url)

        def capture_factory():
            # **逾時必須用參數清單建構子傳** —— 環境變數與 cap.set() 都無效，
            # 見類別說明。少了這一段，串流停送時 read() 會卡滿 30 秒。
            return cv2.VideoCapture(url, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS,
            ])

        store = LatestFrameStore()
        reader = _RtspReader(self.source_id, capture_factory, store)
        self._reader, self._store, self._got_first = reader, store, False
        reader.start()

        if not reader.opened.wait(OPEN_WAIT_S):
            # 讀取執行緒還卡在開啟裡。保留它的參照，下一次 _open() 會先等它結束。
            reader.stop()
            raise SourceUnavailable(
                f"[{self.source_id}] RTSP 開啟逾時（{OPEN_WAIT_S:.0f} 秒）")
        if not reader.open_ok:
            raise SourceUnavailable(str(reader.error))
        # 開好之後的讀取失敗不在這裡處理，留給 _read_raw（它會拋例外走重連）
        log.info("[%s] RTSP %dx%d（自報 %.1f fps，僅供參考），讀取執行緒已啟動",
                 self.source_id, reader.width, reader.height, reader.declared_fps)

    def _read_raw(self):
        reader, store = self._reader, self._store
        if reader is None or store is None:
            raise SourceUnavailable(f"[{self.source_id}] 尚未開啟")
        if reader.error is not None:
            raise SourceUnavailable(f"[{self.source_id}] 讀取失敗：{reader.error}")

        # **這條連線還沒拿到首幀時不可以回 None。** 回 None 會讓基底拿上一條
        # 連線的最後讀幀時間判停滯，新連線還在等首幀就被立刻關掉。所以這裡
        # 阻塞到首幀或期限，期限到就拋例外走退避。
        wait = TAKE_TIMEOUT_S if self._got_first else FIRST_FRAME_WAIT_S
        item = store.take(timeout=wait)

        # **錯誤優先於畫面。** store.close() 之後 take() 仍會交出槽裡殘留的
        # 最後一張，那張可能是讀取逾時前 5 秒的畫面，不能交給推論。
        if reader.error is not None:
            raise SourceUnavailable(f"[{self.source_id}] 讀取失敗：{reader.error}")
        if item is None:
            if not self._got_first:
                raise SourceUnavailable(
                    f"[{self.source_id}] {FIRST_FRAME_WAIT_S:.0f} 秒內沒有首幀")
            if not reader.is_alive():
                raise SourceUnavailable(f"[{self.source_id}] 讀取執行緒已結束")
            return None         # 這一刻沒有新幀；基底累積 10 秒才判停滯

        image, received_at = item
        self._got_first = True
        self._handoff_ages_ms.append((time.monotonic() - received_at) * 1000.0)
        return image

    def _close(self):
        reader = self._reader
        if reader is not None:
            reader.stop()
            reader.join(JOIN_WAIT_S)
            if reader.is_alive():
                # 不在這裡釋放 VideoCapture（它只屬於讀取執行緒）。保留參照，
                # 下一次 _open() 會先確認它結束才開新連線。
                # **也先不結算 store**：它卡著的那次 read() 回來後還會再覆蓋一次，
                # 現在結算就漏算那一張。_open() 確認它結束後才結算。
                log.warning("[%s] RTSP 讀取執行緒 %.0f 秒內未結束，"
                            "開新連線前會再確認", self.source_id, JOIN_WAIT_S)
                return
        self._retire_store()


class MjpegSource(FrameSource):
    """HTTP multipart MJPEG。

    每幀獨立完整壓縮，沒有幀間預測 —— 因此不會有運動補償偽影塗掉車牌字元
    邊緣，單幀品質明顯優於 H.265。代價是幀率受攝影機限制（實測上限 5 fps）
    且頻寬較高。

    解析交給 MjpegParser（不依賴 boundary 字串，對格式變異免疫）。
    """

    def __init__(self, source_id, url, chunk_size=DEFAULT_CHUNK,
                 open_timeout=DEFAULT_OPEN_TIMEOUT, **kwargs):
        super().__init__(source_id=source_id, **kwargs)
        self._url = url
        self._chunk = chunk_size
        self._timeout = open_timeout
        self._resp = None
        self._parser = None
        self._pending = []

    def _build_opener(self, clean_url, user, password):
        """建立帶 digest／basic 認證的 opener。"""
        handlers = []
        if user is not None:
            mgr = urllib.request.HTTPPasswordMgrWithDefaultRealm()
            mgr.add_password(None, clean_url, user, password)
            handlers.append(urllib.request.HTTPDigestAuthHandler(mgr))
            handlers.append(urllib.request.HTTPBasicAuthHandler(mgr))
        return urllib.request.build_opener(*handlers)

    def _open(self):
        clean, user, password = split_http_credentials(self._url)
        opener = self._build_opener(clean, user, password)
        request = urllib.request.Request(clean)
        if user is not None:
            # 部分裝置在收到未帶認證的請求時直接斷線而不回 401，
            # 預先附上 basic header 可避免那種情況。
            token = base64.b64encode(f"{user}:{password}".encode()).decode()
            request.add_header("Authorization", f"Basic {token}")
        try:
            self._resp = opener.open(request, timeout=self._timeout)
        except (urllib.error.URLError, socket.timeout, OSError) as exc:
            raise SourceUnavailable(
                f"[{self.source_id}] MJPEG 開啟失敗：{exc}") from exc

        ctype = self._resp.headers.get("Content-Type", "")
        if "multipart" not in ctype.lower():
            self._close()
            raise SourceUnavailable(
                f"[{self.source_id}] 回應不是 multipart（Content-Type: {ctype}）")

        self._parser = MjpegParser()
        self._pending = []
        log.info("[%s] MJPEG 已連線（%s）", self.source_id, ctype)

    def _read_raw(self):
        if self._resp is None or self._parser is None:
            raise SourceUnavailable(f"[{self.source_id}] 尚未開啟")

        while not self._pending:
            try:
                chunk = self._resp.read(self._chunk)
            except (socket.timeout, OSError) as exc:
                raise SourceUnavailable(
                    f"[{self.source_id}] MJPEG 讀取失敗：{exc}") from exc
            if not chunk:
                raise SourceUnavailable(f"[{self.source_id}] MJPEG 串流結束")
            self._pending.extend(self._parser.feed(chunk))

        jpeg = self._pending.pop(0)
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            # 單幀解碼失敗不該觸發重連 —— 連線是好的，下一幀通常正常
            log.warning("[%s] JPEG 解碼失敗，跳過該幀（%d bytes）",
                        self.source_id, len(jpeg))
            return None
        return frame

    def _close(self):
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception as exc:
                log.debug("[%s] 關閉連線時發生錯誤（忽略）：%s", self.source_id, exc)
            self._resp = None
        self._parser = None
        self._pending = []


class FileSource(FrameSource):
    """錄影檔回放，用於調參與回歸。

    realtime=True 時依檔案原始幀率節流，模擬即時串流的時序 —— 驗證追蹤與
    多幀累積時需要真實的幀間隔，否則全速播放會讓時序假設失效。
    """

    def __init__(self, source_id, path, realtime=False, loop=False, **kwargs):
        super().__init__(source_id=source_id, **kwargs)
        self._path = path
        self._realtime = realtime
        self._loop = loop
        self._cap = None
        self._interval = 0.0
        self._next_due = 0.0

    def _open(self):
        if not os.path.isfile(self._path):
            raise SourceUnavailable(f"[{self.source_id}] 找不到檔案：{self._path}")
        cap = cv2.VideoCapture(self._path)
        if not cap.isOpened():
            cap.release()
            raise SourceUnavailable(f"[{self.source_id}] 無法開啟：{self._path}")
        self._cap = cap
        fps = cap.get(cv2.CAP_PROP_FPS)
        self._interval = (1.0 / fps) if (self._realtime and fps and fps > 0) else 0.0
        self._next_due = time.monotonic()
        log.info("[%s] 檔案 %s，%d 幀 @ %.1f fps%s",
                 self.source_id, os.path.basename(self._path),
                 int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), fps,
                 "（即時節流）" if self._interval else "")

    def _read_raw(self):
        if self._cap is None:
            raise SourceUnavailable(f"[{self.source_id}] 尚未開啟")

        ok, frame = self._cap.read()
        if not ok or frame is None:
            if not self._loop:
                # 檔案讀完是正常結束，不是錯誤 —— 回 None 讓迭代停止，
                # 不可拋例外，否則基底類會誤判為斷線並無止境重連。
                return None
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return None

        if self._interval:
            now = time.monotonic()
            if self._next_due > now:
                time.sleep(self._next_due - now)
            self._next_due = max(now, self._next_due) + self._interval
        return frame

    def _close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def open_source(source_id, url, **kwargs):
    """依 URL 樣式選擇合適的來源實作。

    worker 只需給一個字串，不必知道三種來源的差異。
    """
    lowered = url.lower()
    if lowered.startswith("rtsp://"):
        return RtspSource(source_id, url, **kwargs)
    if lowered.startswith(("http://", "https://")):
        return MjpegSource(source_id, url, **kwargs)
    return FileSource(source_id, url, **kwargs)
