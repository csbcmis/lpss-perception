"""三個具體來源中可單元測試的部分。

RTSP 與 MJPEG 的連線行為只能端到端實跑驗證（就像 record.py 那樣），
但以下這些是純邏輯，錯了會造成「連不上」或「回放時序錯亂」，必須釘住：

  split_http_credentials  urllib 不吃內嵌帳密的 URL，轉換錯了直接 401
  open_source             選錯來源型別會用錯的協定去連
  FileSource              回放結束與 loop 的行為 —— 讀完必須回 None 而非
                          拋例外，否則基底類會誤判為斷線並無止境重連
"""

import os
import threading
import time

import cv2
import numpy as np
import pytest

from edge.sources import (
    FileSource,
    MjpegSource,
    RtspSource,
    SourceUnavailable,
    RtspSource,
    open_source,
)
from urls import split_http_credentials


class TestSplitHttpCredentials:
    """帳密拆解。轉換錯誤的症狀是 401，且從 log 看不出原因。"""

    def test_with_user_and_password(self):
        clean, user, pw = split_http_credentials(
            "http://admin:s3cr3t@192.0.2.10/cgi-bin/mjpeg?resolution=1920x1080")
        assert clean == "http://192.0.2.10/cgi-bin/mjpeg?resolution=1920x1080"
        assert user == "admin"
        assert pw == "s3cr3t"

    def test_percent_encoded_password_is_decoded(self):
        """URL 裡的 %40 要還原成 '@' —— auth handler 要的是原始密碼，
        傳編碼後的字串會認證失敗。"""
        clean, user, pw = split_http_credentials(
            "http://admin:s3cr3t%40pw@192.0.2.10/x")
        assert pw == "s3cr3t@pw"
        assert clean == "http://192.0.2.10/x"

    def test_user_without_password(self):
        clean, user, pw = split_http_credentials("http://admin@192.0.2.10/x")
        assert (user, pw) == ("admin", "")

    def test_no_credentials(self):
        url = "http://192.0.2.10/cgi-bin/mjpeg"
        assert split_http_credentials(url) == (url, None, None)

    def test_query_and_port_preserved(self):
        clean, _, _ = split_http_credentials(
            "http://u:p@192.0.2.10:8080/a/b?c=1&d=2")
        assert clean == "http://192.0.2.10:8080/a/b?c=1&d=2"

    def test_password_containing_at_sign(self):
        """密碼含 '@' 時必須以最後一個 '@' 為分界。"""
        clean, user, pw = split_http_credentials("http://admin:a@b@192.0.2.10/x")
        assert clean == "http://192.0.2.10/x"
        assert (user, pw) == ("admin", "a@b")


class TestOpenSource:
    """依 URL 樣式分派。選錯型別會用錯的協定連線。"""

    def test_rtsp(self):
        s = open_source("A1", "rtsp://192.0.2.10/stream")
        assert isinstance(s, RtspSource)

    def test_http_gives_mjpeg(self):
        s = open_source("A1", "http://192.0.2.10/cgi-bin/mjpeg")
        assert isinstance(s, MjpegSource)

    def test_https_gives_mjpeg(self):
        s = open_source("A1", "https://192.0.2.10/cgi-bin/mjpeg")
        assert isinstance(s, MjpegSource)

    def test_path_gives_file(self):
        s = open_source("A1", r"D:\recordings\A1_001.mp4")
        assert isinstance(s, FileSource)

    def test_scheme_is_case_insensitive(self):
        assert isinstance(open_source("A1", "RTSP://192.0.2.10/s"), RtspSource)

    def test_source_id_passed_through(self):
        assert open_source("CAM7", "rtsp://192.0.2.10/s").source_id == "CAM7"


@pytest.fixture
def tiny_video(tmp_path):
    """產生一段 6 幀的小影片。測試必須自足，不依賴現場素材。"""
    path = str(tmp_path / "tiny.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    if not writer.isOpened():
        pytest.skip("此環境沒有可用的 MJPG encoder")
    for i in range(6):
        frame = np.full((48, 64, 3), i * 40, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    if not os.path.isfile(path):
        pytest.skip("影片寫入失敗")
    return path


class TestFileSource:
    """回放行為。這裡最容易出錯的是「讀完」與「斷線」的區別。"""

    def test_reads_all_frames(self, tiny_video):
        with FileSource("F", tiny_video) as src:
            frames = [f for f in iter(src.read, None)]
        assert len(frames) == 6

    def test_end_of_file_returns_none_not_exception(self, tiny_video):
        """讀完是正常結束，不是斷線。

        若在此拋例外，基底類會判定為連線中斷並開始退避重連 ——
        回放一個檔案會變成無止境的重試迴圈。
        """
        src = FileSource("F", tiny_video)
        src.open()
        for _ in range(6):
            assert src.read() is not None
        assert src.read() is None
        assert src.stats.reconnects == 0
        assert src.stats.read_errors == 0
        src.close()

    def test_frames_have_increasing_seq_and_timestamps(self, tiny_video):
        with FileSource("F", tiny_video) as src:
            frames = [f for f in iter(src.read, None)]
        assert [f.seq for f in frames] == list(range(6))
        ts = [f.timestamp_ms for f in frames]
        assert ts == sorted(ts)
        assert len(set(ts)) == len(ts)

    def test_loop_wraps_around(self, tiny_video):
        src = FileSource("F", tiny_video, loop=True)
        src.open()
        got = [src.read() for _ in range(9)]
        src.close()
        assert all(f is not None for f in got)
        assert [f.seq for f in got] == list(range(9))

    def test_missing_file_is_reported(self, tmp_path):
        """檔案不存在時 read() 不可拋例外 —— 基底類會記錄並回 None。"""
        src = FileSource("F", str(tmp_path / "nope.mp4"), sleep_fn=lambda _: None)
        assert src.read() is None
        assert src.stats.read_errors >= 1
        assert "找不到檔案" in src.stats.last_error

    def test_iteration_protocol(self, tiny_video):
        with FileSource("F", tiny_video) as src:
            assert len(list(src)) == 6

    def test_frame_shape_preserved(self, tiny_video):
        with FileSource("F", tiny_video) as src:
            frame = src.read()
        assert frame.image.shape == (48, 64, 3)

    def test_source_id_on_frames(self, tiny_video):
        with FileSource("F", tiny_video) as src:
            assert src.read().source_id == "F"


class TestRtspSourceConstruction:
    """RtspSource 的連線需實跑驗證；此處只確認建構期的行為。"""

    def test_not_open_before_first_read(self):
        assert RtspSource("A1", "rtsp://192.0.2.10/s").is_open is False

    def test_unreachable_host_does_not_raise(self, monkeypatch):
        """連不上時 read() 回 None 並累計錯誤，不可拋例外 ——
        單支攝影機故障不該讓整個 worker process 掉線。

        用 monkeypatch 而非真的連線：OpenCV 的 interrupt timeout 是硬編
        30 秒且無法調整（見 RtspSource 的 docstring），真連會讓這個測試
        獨佔半分鐘。這裡要驗證的是錯誤處理路徑，不是網路行為。
        """
        class DeadCapture:
            def isOpened(self):
                return False

            def release(self):
                pass

        monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: DeadCapture())
        s = RtspSource("A1", "rtsp://192.0.2.1/nonexistent",
                       sleep_fn=lambda _: None)
        assert s.read() is None
        assert s.stats.read_errors >= 1
        assert "開啟失敗" in s.stats.last_error

    def test_forces_tcp_transport(self, monkeypatch):
        """必須強制 TCP —— UDP 掉包會產生破損幀，車牌可能剛好落在破損區。"""
        class DeadCapture:
            def isOpened(self):
                return False

            def release(self):
                pass

        monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: DeadCapture())
        RtspSource("A1", "rtsp://192.0.2.1/x", sleep_fn=lambda _: None).read()
        assert "rtsp_transport;tcp" in os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"]

    def test_read_failure_triggers_reconnect(self, monkeypatch):
        """讀取失敗要當成斷線處理，不能只回 None ——
        否則 worker 會空轉在一條已死的連線上。"""
        class FlakyCapture:
            """開得起來但讀不到幀 —— 攝影機斷線最常見的樣態。"""

            def isOpened(self):
                return True

            def get(self, prop):
                # _open 會查解析度與幀率寫進 log
                return 0.0

            def read(self):
                return False, None

            def grab(self):
                return False

            def release(self):
                pass

        monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: FlakyCapture())
        s = RtspSource("A1", "rtsp://192.0.2.1/x", sleep_fn=lambda _: None)
        assert s.read() is None
        assert s.stats.reconnects == 1


class _ScheduledCap:
    """依時間表「到達」幀的假 VideoCapture，模擬 RTSP 的緩衝行為。

    第 n 張在 t0 + (n+1) × interval 到達。read() 時若該到的幀已經到了
    （讀取端落後、幀在緩衝裡）就立刻回傳，否則等到它到達 —— 與真實串流一樣：
    讀取端暫停期間幀會累積，恢復後可以用解碼速度追上。

    每張影像只放一個數字＝第幾張，用來確認處理端拿到的是不是最新那張。
    所有呼叫都記下執行緒名稱：VideoCapture 只能在讀取執行緒裡被碰。
    """

    def __init__(self, interval=0.01, fail_after=None, fail_delay=0.0,
                 open_ok=True, first_frame_delay=0.0, raise_on_read=False,
                 block_s=0.0):
        self.interval = interval
        self.fail_after = fail_after
        self.fail_delay = fail_delay
        self.open_ok = open_ok
        self.first_frame_delay = first_frame_delay
        self.raise_on_read = raise_on_read
        self.block_s = block_s
        self.reads = 0
        self.released = False
        self.thread_names = set()
        self._t0 = None

    def _touch(self):
        self.thread_names.add(threading.current_thread().name)

    def isOpened(self):
        self._touch()
        return self.open_ok

    def get(self, _prop):
        self._touch()
        return 30.0     # 刻意給「自報 30」：新做法不能依賴它

    def read(self):
        self._touch()
        if self.block_s:
            time.sleep(self.block_s)        # 模擬卡在 OpenCV 呼叫裡、不理 stop
        if self.raise_on_read:
            raise RuntimeError("解碼器炸了")
        if self._t0 is None:
            self._t0 = time.monotonic() + self.first_frame_delay
        if self.fail_after is not None and self.reads >= self.fail_after:
            time.sleep(self.fail_delay)     # 模擬逾時才回來
            return False, None
        due = self._t0 + (self.reads + 1) * self.interval
        wait = due - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self.reads += 1
        return True, np.full((2, 2), self.reads, dtype=np.int64)

    def release(self):
        self._touch()
        self.released = True


class _CapFactory:
    """monkeypatch cv2.VideoCapture 用：每次建立都記下來，可依序給不同的假物件。"""

    def __init__(self, *caps):
        self._caps = list(caps)
        self.created = []

    def __call__(self, *args, **kwargs):
        cap = self._caps.pop(0) if self._caps else _ScheduledCap()
        self.created.append(cap)
        return cap


def _rtsp(monkeypatch, *caps, **kwargs):
    factory = _CapFactory(*caps)
    monkeypatch.setattr(cv2, "VideoCapture", factory)
    kwargs.setdefault("sleep_fn", lambda _: None)
    return RtspSource("A1", "rtsp://192.0.2.10/s", **kwargs), factory


def _frame_no(frame):
    return int(frame.image[0, 0])


class TestRtspReaderThread:
    """讀取執行緒＋只留最新一張（2026-10-15）。

    取代先前的 drain：處理端每次讀幀前用 `elapsed × CAP_PROP_FPS` 估計積壓、
    grab() 丟掉。攝影機實際送幀只要略慢於自報的 30 fps，估計就偏多，多出來的
    grab() 阻塞等未來的幀 → 這一圈變長 → 下一圈估更多，收斂在每圈丟 15 讀 1，
    處理 fps 掉到到達率的 1/16。
    """

    def test_處理端拿到的是最新一張(self, monkeypatch):
        source, _ = _rtsp(monkeypatch, _ScheduledCap(interval=0.01))
        source.open()
        try:
            time.sleep(0.4)                 # 處理端忙，讀取執行緒繼續讀
            frame = source.read()
            assert frame is not None
            reads = _frame_no(frame)
            assert reads >= 25, f"拿到第 {reads} 張，應該是最新的（約 40）"
            assert source.dropped_frames >= 20
        finally:
            source.close()

    @pytest.mark.parametrize("interval, loop_s, expected_fps", [
        (0.01, 0.03, 33),   # 到達快於處理：處理 fps＝迴圈上限
        (0.05, 0.01, 20),   # 到達慢於處理：處理 fps＝到達率，不會被除以 16
    ])
    def test_處理速度等於迴圈上限與到達率的較小者(self, monkeypatch, interval,
                                       loop_s, expected_fps):
        source, _ = _rtsp(monkeypatch, _ScheduledCap(interval=interval))
        got = 0
        try:
            end = time.monotonic() + 1.5
            while time.monotonic() < end:
                started = time.monotonic()
                if source.read() is not None:
                    got += 1
                spare = loop_s - (time.monotonic() - started)
                if spare > 0:
                    time.sleep(spare)
        finally:
            source.close()
        fps = got / 1.5
        assert expected_fps * 0.6 <= fps <= expected_fps * 1.3, fps

    def test_處理端停頓不會拖住讀取執行緒(self, monkeypatch):
        source, _ = _rtsp(monkeypatch, _ScheduledCap(interval=0.01))
        source.open()
        try:
            source.pop_capture_stats()
            time.sleep(0.5)                 # 處理端完全不讀
            frames = source.pop_capture_stats()["frames"]
            assert frames >= 35, f"讀取執行緒只讀了 {frames} 張，被處理端拖住了"
        finally:
            source.close()

    def test_讀取端停頓後要追平(self, monkeypatch):
        """讀取執行緒暫停時幀在緩衝裡累積；恢復後要以解碼速度追上，
        之後交出的是當下最新那張、單次讀取耗時回到幀間隔等級。"""
        from edge import sources as src_mod
        paused = {"done": False}
        original = src_mod._RtspReader._read

        def pausing_read(self, cap):
            if not paused["done"] and cap.reads == 5:
                paused["done"] = True
                time.sleep(1.0)             # 約 33 張在緩衝裡累積
            return original(self, cap)

        monkeypatch.setattr(src_mod._RtspReader, "_read", pausing_read)
        # 間隔取 30 ms 而不是 10 ms：Windows 的 sleep 精度約 15 ms，間隔太小時
        # 每次等待都睡過頭、下一張已經到了，p50 會量成 0 而誤判成還在吃積壓
        cap = _ScheduledCap(interval=0.03)
        source, _ = _rtsp(monkeypatch, cap)
        source.open()
        try:
            time.sleep(1.4)                 # 暫停 1 秒，之後有 0.2 秒以上追趕
            source.pop_capture_stats()
            time.sleep(0.6)
            read_ms = source.pop_capture_stats()["read_ms"]
            frame = source.read()
            expected = (time.monotonic() - cap._t0) / cap.interval
            assert _frame_no(frame) >= expected - 3, (
                f"拿到第 {_frame_no(frame)} 張，當下應約第 {expected:.0f} 張：沒追平")
            read_ms.sort()
            assert read_ms[len(read_ms) // 2] >= 10, (
                "追平後讀取要等下一張（約 30 ms）；p50 接近 0 表示還在吃積壓")
        finally:
            source.close()

    def test_讀取失敗後不交出殘留畫面(self, monkeypatch):
        """store.close() 之後 take() 仍會交出最後一張 —— 那張可能是逾時前
        5 秒的畫面，不能交給推論。"""
        source, _ = _rtsp(monkeypatch, _ScheduledCap(interval=0.01, fail_after=1))
        source.open()
        source._reader.join(2.0)            # 第 1 張進槽、接著讀取失敗
        assert source._reader.error is not None
        assert source.read() is None, "失敗連線的殘留畫面被交出去了"
        assert "讀取失敗" in source.stats.last_error
        source.close()

    def test_讀取失敗要走基底的退避重連(self, monkeypatch):
        sleeps = []
        source, factory = _rtsp(
            monkeypatch, _ScheduledCap(interval=0.01, fail_after=0),
            sleep_fn=sleeps.append)
        assert source.read() is None
        assert source.stats.reconnects == 1
        assert sleeps == [1.0], "重連必須經過基底的退避"
        assert len(factory.created) == 2
        source.close()

    def test_讀取失敗只付一次逾時(self, monkeypatch):
        """先前 drain 迴圈忽略 grab() 失敗，30 秒逾時被乘上 15 次。"""
        cap = _ScheduledCap(fail_after=0, fail_delay=0.3)
        source, _ = _rtsp(monkeypatch, cap)
        source.open()
        started = time.monotonic()
        with pytest.raises(SourceUnavailable):
            source._read_raw()
        assert time.monotonic() - started < 1.0
        assert cap.reads == 0
        source.close()

    def test_重連後等首幀不被誤判停滯(self, monkeypatch):
        """基底保留的是上一條連線的最後讀幀時間。新連線若在拿到首幀前就回
        None，基底會判停滯而立刻再重連（外部審查第一輪 #3 重現過）。"""
        clock = {"ms": 1_000_000}
        source, _ = _rtsp(
            monkeypatch,
            # 失敗延後 0.2 秒才回來，確保第 1 張先被正常取走
            _ScheduledCap(interval=0.01, fail_after=1, fail_delay=0.2),
            _ScheduledCap(interval=0.01, first_frame_delay=0.3),
            now_fn=lambda: clock["ms"])
        assert source.read() is not None            # 第一條連線的第 1 張
        source._reader.join(2.0)                    # 第一條連線斷了
        clock["ms"] += 30_000                       # 30 秒後才重連成功
        assert source.read() is None                # 錯誤 → 退避重連
        assert source.stats.reconnects == 1
        frame = source.read()                       # 新連線，首幀 0.3 秒後到
        assert frame is not None
        assert source.stats.stalls == 0, "還在等首幀就被判停滯"
        assert source.stats.reconnects == 1
        source.close()

    def test_首幀逾期要拋例外走退避(self, monkeypatch):
        from edge import sources as src_mod
        monkeypatch.setattr(src_mod, "FIRST_FRAME_WAIT_S", 0.2)
        source, _ = _rtsp(monkeypatch, _ScheduledCap(first_frame_delay=1.0))
        assert source.read() is None
        assert "沒有首幀" in source.stats.last_error
        assert source.stats.reconnects == 1
        source.close()

    def test_上一條讀取執行緒未結束就不開第二條連線(self, monkeypatch):
        """攝影機 session 數有限，多開會連累既有連線。基底的 _reconnect()
        會吞掉 _close() 的結果照樣呼叫 _open()，所以把關必須在 _open()。"""
        from edge import sources as src_mod
        monkeypatch.setattr(src_mod, "JOIN_WAIT_S", 0.1)
        stuck = _ScheduledCap(interval=0.01, block_s=0.8)
        source, factory = _rtsp(monkeypatch, stuck)
        source.open()
        time.sleep(0.05)                    # 讀取執行緒進到卡住的 read()
        source._reconnect()                 # _close 等不到 → _open 必須拒絕
        assert len(factory.created) == 1, "舊連線還沒釋放就建立了第二個 VideoCapture"
        assert source.is_open is False
        assert "尚未釋放" in source.stats.last_error
        source._reader.join(2.0)            # 卡住的那次 read 回來後就會結束
        source._reconnect()                 # 舊的結束了才可以開新的
        assert len(factory.created) == 2
        assert stuck.released
        source.close()

    def test_VideoCapture只在讀取執行緒裡被呼叫(self, monkeypatch):
        cap = _ScheduledCap(interval=0.01)
        source, _ = _rtsp(monkeypatch, cap)
        for _ in range(3):
            source.read()
        source.close()
        assert cap.released
        assert cap.thread_names and all(
            name.startswith("rtsp-") for name in cap.thread_names), cap.thread_names

    def test_讀取執行緒的例外不會逃出(self, monkeypatch):
        """執行緒靜靜死掉等於整支攝影機黑掉 —— 例外要轉成錯誤交回處理端。"""
        source, _ = _rtsp(monkeypatch, _ScheduledCap(raise_on_read=True))
        assert source.read() is None
        assert "解碼器炸了" in source.stats.last_error
        assert source.stats.reconnects == 1
        source.close()

    def test_丟棄計數跨連線累加不倒退(self, monkeypatch):
        """每條連線一個新的 store，計數從 0 開始；main.py 用「這次減上次」算
        每分鐘差值，不累加會變負數。"""
        source, _ = _rtsp(monkeypatch, _ScheduledCap(interval=0.01),
                          _ScheduledCap(interval=0.01))
        source.open()
        time.sleep(0.3)
        source.read()
        before = source.dropped_frames
        assert before > 0
        source._reconnect()
        assert source.dropped_frames >= before
        time.sleep(0.2)
        assert source.dropped_frames >= before
        source.close()

    @pytest.mark.parametrize("cap_kwargs", [
        {"fail_after": 0, "fail_delay": 0.2},           # 逾時後回傳失敗
        {"block_s": 0.2, "raise_on_read": True},        # 卡一陣子後拋例外
    ])
    def test_失敗讀取的耗時也要記(self, monkeypatch, cap_kwargs):
        """5 秒讀取逾時正是「擷取讀取最大」要抓的東西。只記成功的讀取時，
        最該看到的那一筆不會出現（外部審查 2026-10-15 指出）。"""
        source, _ = _rtsp(monkeypatch, _ScheduledCap(**cap_kwargs))
        source.open()
        source._reader.join(2.0)
        read_ms = source.pop_capture_stats()["read_ms"]
        assert read_ms and max(read_ms) >= 150, read_ms
        source.close()

    def test_關閉逾時後最後一次覆蓋也要算進丟棄(self, monkeypatch):
        """_close() 等不到讀取執行緒時，它卡著的那次 read() 回來後還會再覆蓋
        一次。當下就結算舊 store 會漏算那一張（外部審查 2026-10-15 指出）。"""
        from edge import sources as src_mod
        monkeypatch.setattr(src_mod, "JOIN_WAIT_S", 0.05)
        cap = _ScheduledCap(interval=0.001, block_s=0.3)   # 每次 read 卡 0.3 秒
        source, _ = _rtsp(monkeypatch, cap)
        source.open()
        time.sleep(0.4)                 # 第 1 張進槽、沒人取；第 2 次 read 卡住中
        reader = source._reader
        source._close()                 # 等不到讀取執行緒
        reader.join(2.0)                # 第 2 張回來、蓋掉第 1 張，然後結束
        assert source.dropped_frames == 1
        source._reconnect()             # 舊的結束了，結算後開新連線
        assert source.dropped_frames >= 1
        source.close()

    def test_擷取統計換連線不遺失(self, monkeypatch):
        source, _ = _rtsp(monkeypatch, _ScheduledCap(interval=0.01),
                          _ScheduledCap(interval=0.01))
        source.open()
        time.sleep(0.2)
        source._reconnect()
        stats = source.pop_capture_stats()
        assert stats["frames"] >= 15, "上一條連線讀到的張數不見了"
        assert source.pop_capture_stats()["frames"] < stats["frames"]
        source.close()


class TestRtspTimeoutIsNotConfigurable:
    """記錄一個**已實測無效**的做法，避免有人再試一次。

    OpenCV 對 RTSP 的 30 秒逾時硬編在它自己的 interrupt callback
    （cap_ffmpeg_impl.hpp），不是 FFmpeg 選項。timeout / stimeout /
    OPENCV_FFMPEG_OPEN_TIMEOUT_MS / READ_TIMEOUT_MS 全部無效。

    真要縮短，得改用 ffmpeg subprocess 取代 cv2.VideoCapture。
    這個測試只釘住「我們沒有假裝它可調」—— 提供無效的參數比沒有更糟。
    """

    def test_no_timeout_parameter_is_offered(self):
        import inspect
        params = inspect.signature(RtspSource.__init__).parameters
        assert "open_timeout" not in params
        assert "read_timeout" not in params
