"""影像來源抽象層。

先寫測試再寫實作。測試逼出的設計：I/O 與邏輯必須分離，否則
multipart 解析、時戳單調性、重連退避都得靠真攝影機才能驗證。

因此：
  MjpegParser    純位元組進、JPEG 出，完全可測
  MonotonicClock 注入時間函式，不必 sleep
  FrameSource    template method，重連與統計寫一次三個來源共用；
                 子類只實作 _open / _read_raw / _close
"""

import numpy as np
import pytest

from edge.source import (
    Frame,
    FrameSource,
    MjpegParser,
    MonotonicClock,
    SourceStats,
)

# 最小的合法 JPEG：SOI + EOI 之間塞任意內容即可，解析層不解碼
def jpg(payload=b"\x00" * 32):
    return b"\xff\xd8\xff\xe0" + payload + b"\xff\xd9"


def part(data, header=b"Content-Type: image/jpeg"):
    """組出一個 multipart 區段。"""
    return (b"--myboundary\r\n" + header + b"\r\n"
            + b"Content-Length: " + str(len(data)).encode() + b"\r\n\r\n"
            + data + b"\r\n")


class TestMjpegParser:
    """multipart 解析。

    刻意不依賴 boundary 字串 —— 實測有攝影機宣告的是
    `boundary=--myboundary`，實際分隔線與規範的 `--` + boundary 對不上。
    改為定位 Content-Length 後讀取指定長度並驗證 JPEG SOI，格式變異時仍可用。
    """

    def test_single_complete_frame(self):
        p = MjpegParser()
        data = jpg()
        assert p.feed(part(data)) == [data]

    def test_multiple_frames_in_one_chunk(self):
        p = MjpegParser()
        a, b = jpg(b"a" * 16), jpg(b"b" * 24)
        assert p.feed(part(a) + part(b)) == [a, b]

    def test_frame_split_across_chunks(self):
        """網路分塊到達是常態，一幀跨多個 chunk 必須能拼回。"""
        p = MjpegParser()
        data = jpg(b"x" * 64)
        blob = part(data)
        mid = len(blob) // 2
        assert p.feed(blob[:mid]) == []
        assert p.feed(blob[mid:]) == [data]

    def test_header_split_across_chunks(self):
        """切點落在 Content-Length 標頭中間也要能處理。"""
        p = MjpegParser()
        data = jpg()
        blob = part(data)
        cut = blob.index(b"Content-Length") + 8
        assert p.feed(blob[:cut]) == []
        assert p.feed(blob[cut:]) == [data]

    def test_byte_at_a_time(self):
        """逐位元組餵入是最嚴苛的分塊情況。"""
        p = MjpegParser()
        data = jpg(b"z" * 8)
        out = []
        for b in part(data):
            out.extend(p.feed(bytes([b])))
        assert out == [data]

    def test_leading_garbage_ignored(self):
        """串流開頭可能有 HTTP 殘留或雜訊，不能因此永久卡住。"""
        p = MjpegParser()
        data = jpg()
        assert p.feed(b"garbage\r\n\r\nnoise" + part(data)) == [data]

    def test_lowercase_header(self):
        p = MjpegParser()
        data = jpg()
        blob = part(data).replace(b"Content-Length", b"content-length")
        assert p.feed(blob) == [data]

    def test_header_without_carriage_return(self):
        """部分裝置只送 \\n 不送 \\r\\n。"""
        p = MjpegParser()
        data = jpg()
        blob = (b"--myboundary\n"
                + b"Content-Length: " + str(len(data)).encode() + b"\n\n"
                + data + b"\n")
        assert p.feed(blob) == [data]

    def test_non_jpeg_payload_skipped(self):
        """Content-Length 存在但內容不是 JPEG（SOI 不符）時跳過，不可回傳。"""
        p = MjpegParser()
        bad = b"NOTJPEG" + b"\x00" * 20
        good = jpg()
        assert p.feed(part(bad) + part(good)) == [good]
        assert p.stats["skipped"] == 1

    def test_incomplete_tail_retained(self):
        """最後一幀還沒收完就留在 buffer，等下一次 feed。"""
        p = MjpegParser()
        data = jpg(b"y" * 100)
        blob = part(data)
        assert p.feed(blob[:-20]) == []
        assert p.feed(blob[-20:]) == [data]

    def test_buffer_bounded(self):
        """沒有 Content-Length 的垃圾流不可讓 buffer 無限增長。

        每幀約 450 KB，上限必須大於單幀但要有界；超限時丟棄並計數，
        讓問題可觀測而不是安靜地吃光記憶體。
        """
        p = MjpegParser(max_buffer=4096)
        for _ in range(10):
            p.feed(b"\x00" * 1024)
        assert p.buffer_size <= 4096
        assert p.stats["dropped_bytes"] > 0

    def test_recovers_after_buffer_drop(self):
        """丟棄 buffer 後仍要能解析後續正常資料。"""
        p = MjpegParser(max_buffer=2048)
        for _ in range(5):
            p.feed(b"\x00" * 1024)
        data = jpg()
        assert p.feed(part(data)) == [data]

    def test_zero_length_part_skipped(self):
        p = MjpegParser()
        good = jpg()
        assert p.feed(part(b"") + part(good)) == [good]

    def test_stats_counts_frames(self):
        p = MjpegParser()
        p.feed(part(jpg()) + part(jpg()))
        assert p.stats["frames"] == 2


class TestMonotonicClock:
    """時戳必須單調遞增 —— 融合層依賴時序，且曾遇到節點時鐘快 20 秒。"""

    def test_increments_with_real_time(self):
        t = [1000]
        c = MonotonicClock(now_fn=lambda: t[0])
        assert c.next_ms() == 1000
        t[0] = 1050
        assert c.next_ms() == 1050

    def test_same_timestamp_forced_forward(self):
        """同一毫秒內連續取值不可重複，否則融合層無法排序。"""
        c = MonotonicClock(now_fn=lambda: 1000)
        assert c.next_ms() == 1000
        assert c.next_ms() == 1001
        assert c.next_ms() == 1002

    def test_clock_going_backwards_forced_forward(self):
        """NTP 校正可能讓系統時鐘回退，不可產生倒退的時戳。"""
        t = [5000]
        c = MonotonicClock(now_fn=lambda: t[0])
        assert c.next_ms() == 5000
        t[0] = 4000
        assert c.next_ms() == 5001

    def test_large_backward_jump_counted(self):
        """時鐘大幅回退是設定錯誤的徵兆，要能觀測到。"""
        t = [100000]
        c = MonotonicClock(now_fn=lambda: t[0])
        c.next_ms()
        t[0] = 50000
        c.next_ms()
        assert c.backward_jumps == 1


class FakeSource(FrameSource):
    """可編排行為的假來源，用來驗證基底類的重連與統計。

    script 每項：ndarray = 成功、None = 暫時無幀、Exception = 連線壞掉
    """

    def __init__(self, script, **kw):
        super().__init__(source_id="fake", **kw)
        self.script = list(script)
        self.opens = 0
        self.closes = 0

    def _open(self):
        self.opens += 1

    def _close(self):
        self.closes += 1

    def _read_raw(self):
        if not self.script:
            return None
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def img(v=0):
    return np.full((4, 4, 3), v, dtype=np.uint8)


class TestFrameSourceContract:
    """基底類提供的通用行為。"""

    def _clock(self, start=1000):
        t = [start]
        return t, lambda: t[0]

    def test_open_then_read(self):
        t, now = self._clock()
        s = FakeSource([img(1)], now_fn=now, sleep_fn=lambda _: None)
        s.open()
        f = s.read()
        assert isinstance(f, Frame)
        assert f.source_id == "fake"
        assert f.seq == 0
        assert f.timestamp_ms == 1000
        assert f.image.shape == (4, 4, 3)

    def test_read_auto_opens(self):
        """呼叫端不該被迫記得先 open()。"""
        t, now = self._clock()
        s = FakeSource([img(1)], now_fn=now, sleep_fn=lambda _: None)
        assert s.read() is not None
        assert s.opens == 1

    def test_seq_increments_only_on_success(self):
        t, now = self._clock()
        s = FakeSource([img(1), None, img(2)], now_fn=now, sleep_fn=lambda _: None)
        assert s.read().seq == 0
        assert s.read() is None
        assert s.read().seq == 1

    def test_timestamps_strictly_increasing(self):
        t, now = self._clock()
        s = FakeSource([img() for _ in range(5)], now_fn=now, sleep_fn=lambda _: None)
        ts = [s.read().timestamp_ms for _ in range(5)]
        assert ts == sorted(ts)
        assert len(set(ts)) == 5

    def test_context_manager_closes(self):
        t, now = self._clock()
        s = FakeSource([img()], now_fn=now, sleep_fn=lambda _: None)
        with s:
            s.read()
        assert s.closes == 1

    def test_context_manager_closes_on_exception(self):
        t, now = self._clock()
        s = FakeSource([img()], now_fn=now, sleep_fn=lambda _: None)
        with pytest.raises(ValueError):
            with s:
                raise ValueError("boom")
        assert s.closes == 1

    def test_iteration_stops_at_end(self):
        t, now = self._clock()
        s = FakeSource([img(), img()], now_fn=now, sleep_fn=lambda _: None)
        assert len(list(s)) == 2

    def test_stats_shape(self):
        t, now = self._clock()
        s = FakeSource([img()], now_fn=now, sleep_fn=lambda _: None)
        s.read()
        st = s.stats
        assert isinstance(st, SourceStats)
        assert st.frames_read == 1
        assert st.reconnects == 0
        assert st.last_frame_ms == 1000


class TestReconnect:
    """讀取失敗要自動重連，且退避不可讓 worker 卡死。"""

    def test_reconnects_after_error(self):
        slept = []
        s = FakeSource([img(1), RuntimeError("斷線"), img(2)],
                       now_fn=lambda: 1000, sleep_fn=slept.append)
        assert s.read() is not None
        assert s.read() is None              # 這次讀取遇到錯誤
        assert s.read() is not None          # 重連後恢復
        assert s.stats.reconnects == 1
        assert s.closes >= 1
        assert s.opens == 2

    def test_backoff_grows_then_caps(self):
        """退避要遞增，避免瘋狂重試；但要有上限，否則斷線久了永遠醒不來。"""
        slept = []
        s = FakeSource([RuntimeError("x")] * 12,
                       now_fn=lambda: 1000, sleep_fn=slept.append,
                       backoff_start=1.0, backoff_max=8.0)
        for _ in range(12):
            s.read()
        assert slept[0] == pytest.approx(1.0)
        assert slept[1] > slept[0]
        assert max(slept) <= 8.0
        assert slept[-1] == pytest.approx(8.0)

    def test_backoff_resets_after_success(self):
        """恢復後退避要歸零，否則下次斷線會不必要地等很久。"""
        slept = []
        s = FakeSource([RuntimeError("x"), img(1), RuntimeError("y")],
                       now_fn=lambda: 1000, sleep_fn=slept.append,
                       backoff_start=1.0, backoff_max=8.0)
        s.read(); s.read(); s.read()
        assert slept == [pytest.approx(1.0), pytest.approx(1.0)]

    def test_read_errors_counted(self):
        s = FakeSource([RuntimeError("a"), RuntimeError("b")],
                       now_fn=lambda: 1000, sleep_fn=lambda _: None)
        s.read(); s.read()
        assert s.stats.read_errors == 2

    def test_last_error_recorded(self):
        """健康狀態要能回報最後的錯誤訊息給管理端。"""
        s = FakeSource([RuntimeError("認證失敗")],
                       now_fn=lambda: 1000, sleep_fn=lambda _: None)
        s.read()
        assert "認證失敗" in s.stats.last_error


class TestFps:
    """實際處理幀率要能回報 —— gRPC 的 CameraHealth 需要它。"""

    def test_fps_from_timestamps(self):
        t = [0]
        s = FakeSource([img() for _ in range(11)],
                       now_fn=lambda: t[0], sleep_fn=lambda _: None)
        for _ in range(11):
            s.read()
            t[0] += 100          # 每 100 ms 一幀 → 10 fps
        assert s.stats.fps == pytest.approx(10.0, rel=0.15)

    def test_fps_zero_before_enough_frames(self):
        s = FakeSource([img()], now_fn=lambda: 1000, sleep_fn=lambda _: None)
        s.read()
        assert s.stats.fps == 0.0


class TestStalledStream:
    """串流「不報錯但也不給幀」時必須自行重連。

    實際發生過：RTSP 停止供應資料，OpenCV 的 cap.read() 回傳
    False 而**不拋例外**，於是走 `raw is None` 這條路徑直接 return None，
    重連永遠不會觸發。監看畫面凍結在最後一張、服務看起來還活著、
    log 只有 OpenCV 印在 stderr 的逾時警告 —— 從系統內部完全看不出來。

    先前兩次斷線能自癒是因為那兩次拋了例外，走的是另一條路徑。
    """

    def _clock(self, start=1000):
        t = [start]
        return t, lambda: t[0]

    def test_reconnects_after_stall_timeout(self):
        t, now = self._clock()
        # 一直回 None：不報錯，但也沒有畫面
        s = FakeSource([None] * 500, now_fn=now, sleep_fn=lambda _: None,
                       stall_timeout_s=5.0)
        s.open()
        s.read()                       # 建立 last_frame 基準
        opens_before = s.opens

        t[0] += 6000                   # 超過 5 秒沒有新幀
        s.read()

        assert s.opens > opens_before, "停滯超過門檻後應該重連"

    def test_does_not_reconnect_before_timeout(self):
        """短暫沒有新幀是正常的（例如來源幀率低於輪詢速度），不可亂重連。"""
        t, now = self._clock()
        s = FakeSource([img(1)] + [None] * 50, now_fn=now,
                       sleep_fn=lambda _: None, stall_timeout_s=5.0)
        s.open()
        s.read()
        opens_before = s.opens

        t[0] += 2000                   # 只過 2 秒
        s.read()

        assert s.opens == opens_before

    def test_successful_frame_resets_the_stall_clock(self):
        t, now = self._clock()
        s = FakeSource([img(1), None, img(2)] + [None] * 50, now_fn=now,
                       sleep_fn=lambda _: None, stall_timeout_s=5.0)
        s.open()
        s.read()
        t[0] += 4000
        s.read()                       # None，尚未逾時
        t[0] += 1000
        s.read()                       # 成功取得幀，計時歸零
        opens_before = s.opens

        t[0] += 4000                   # 距離上次成功只有 4 秒
        s.read()

        assert s.opens == opens_before

    def test_stall_is_recorded_for_diagnosis(self):
        """要留下痕跡 —— 這個故障先前完全無聲。"""
        t, now = self._clock()
        s = FakeSource([None] * 500, now_fn=now, sleep_fn=lambda _: None,
                       stall_timeout_s=5.0)
        s.open()
        s.read()
        t[0] += 6000
        s.read()

        assert s.stats.stalls >= 1


class TestReconnectStorm:
    """斷線之後不可以固定間隔硬敲攝影機。

    **這一組是實際把兩支攝影機鎖死之後補的。** 攝影機的同時 RTSP session
    上限是 2，斷線後要約 60 秒才會回收舊 session。重試若不退避，每次都在
    釋放完成前敲進去、把它的計時器重設 —— 於是**永遠**開不回來，
    最後連攝影機自己的網頁都沒有回應。

    log 上的特徵：只有一行「第 1 次重連」，之後全是「RTSP 開啟失敗」
    以固定間隔重複 —— 那些就是繞過退避的那條路。
    """

    def test_開不起來時每一次都要退避(self):
        waits = []

        class Dead(FrameSource):
            def _open(self):
                raise RuntimeError("開不起來")

            def _read_raw(self):
                return None

            def _close(self):
                pass

        source = Dead("cam", sleep_fn=waits.append)
        for _ in range(6):
            assert source.read() is None

        # 第一次立刻試（不等），之後每一次都要等，而且要越等越久
        assert waits, "重開完全沒有退避 —— 會把攝影機的 session 鎖死"
        assert waits == sorted(waits), f"退避沒有遞增：{waits}"
        assert waits[0] < waits[-1], f"退避沒有成長：{waits}"

    def test_退避上限要大於攝影機釋放_session_的時間(self):
        """上限小於 60 秒的話，每次重試都在釋放完成前敲進去。"""
        class Any(FrameSource):
            def _open(self):
                pass

            def _read_raw(self):
                return None

            def _close(self):
                pass

        source = Any("cam")
        assert source._backoff_max >= 60.0, (
            "退避上限必須大於攝影機回收 session 所需的約 60 秒，"
            "否則不是恢復得慢，是根本不會恢復")

    def test_第一次讀取不必等(self):
        """服務剛起來時沒有 session 要釋放，白等一秒沒有意義。"""
        waits = []

        class Ok(FrameSource):
            def _open(self):
                pass

            def _read_raw(self):
                return None

            def _close(self):
                pass

        Ok("cam", sleep_fn=waits.append).read()
        assert waits == []
