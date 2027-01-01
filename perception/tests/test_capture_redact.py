"""擷取層的帳密遮蔽測試。

**這幾條是因為實際洩漏過才寫的。** Capture Spike 第一次部署時，PyAV 的例外訊息
整段夾帶了含帳密與 IP 的 RTSP URL，直接寫進了 stdout 與 metrics 檔案 ——
而程式裡明明有「不印 URL」的註解，也早就有 `urls.mask_url` 可用。

「不主動印」不等於「不會外流」：例外訊息是函式庫給的，內容不受我們控制。
凡是要進 log 或 metrics 的字串，一律先過 `_redact`。
"""

from capture.pyav_source import _redact

# 假的連線資訊，格式與現場相同但都是虛構值（本 repo 不得含現場資訊）
FAKE_URL = "rtsp://admin:p%40ssw0rd@203.0.113.7/Src/MediaInput/stream_1"


def test_例外訊息夾帶的url要被遮蔽():
    """這就是實際洩漏的那個字串形狀。"""
    message = ("Server returned 5XX Server Error reply: "
               f"'{FAKE_URL}'")
    safe = _redact(message, FAKE_URL)

    assert "p%40ssw0rd" not in safe
    assert "p@ssw0rd" not in safe
    assert "admin:***@" in safe


def test_url對不上時仍要靠樣式擋住():
    """FFmpeg 有時會重組 URL（改編碼或補預設 port），精確取代就對不上。"""
    reorganised = "rtsp://admin:p%40ssw0rd@203.0.113.7:554/Src/MediaInput/stream_1"
    safe = _redact(f"Connection failed: {reorganised}", FAKE_URL)

    assert "p%40ssw0rd" not in safe
    assert "***:***@" in safe


def test_不知道url時也要遮蔽():
    """呼叫端沒傳 url 也不能漏。"""
    safe = _redact(f"error opening {FAKE_URL}")
    assert "p%40ssw0rd" not in safe


def test_沒有帳密的訊息不要被動到():
    """遮蔽不能把正常訊息弄髒，否則會有人為了看清楚而把遮蔽拿掉。"""
    message = "Immediate exit requested"
    assert _redact(message, FAKE_URL) == message


def test_接受例外物件不只是字串():
    """呼叫端傳的是 exception，不是字串。"""
    exc = RuntimeError(f"failed: {FAKE_URL}")
    safe = _redact(exc, FAKE_URL)
    assert "p%40ssw0rd" not in safe
