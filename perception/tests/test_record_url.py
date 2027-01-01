"""RTSP URL 處理與 ffmpeg 訊息過濾。

URL 處理錯了症狀是「連不上攝影機」，而密碼可能含 '@'，這條路徑每次
啟動都會走到，必須釘死。

憑證政策：本模組會公開（AGPL），因此測試一律使用假密碼與 RFC 5737
保留的文件用位址（192.0.2.0/24、198.51.100.0/24）。測試驗證的是解析
邏輯，假憑證完全能達到同樣目的；真實連線資訊放在版控外的現場設定。
"""

import pytest

from record import BENIGN_FFMPEG_MESSAGES, mask_url, normalize_rtsp_url, real_ffmpeg_errors
from urls import build_rtsp_url

# 密碼本身含 '@' 的 URL —— 這正是 FFmpeg 會解析錯的情形
SAMPLE_RAW = "rtsp://admin:s3cr3t@pw@192.0.2.10/Src/MediaInput/stream_1"
SAMPLE_FIXED = "rtsp://admin:s3cr3t%40pw@192.0.2.10/Src/MediaInput/stream_1"


class TestNormalizeRtspUrl:
    """以最後一個 '@' 為 userinfo 與 host 的分界，並編碼密碼。"""

    def test_password_containing_at_sign(self):
        """FFmpeg 以第一個 '@' 切分，會把 host 解析成 'pw' 而連線失敗。"""
        assert normalize_rtsp_url(SAMPLE_RAW) == SAMPLE_FIXED

    def test_plain_password_unchanged(self):
        url = "rtsp://user:plainpass@192.0.2.11/stream"
        assert normalize_rtsp_url(url) == url

    def test_url_without_userinfo_unchanged(self):
        url = "rtsp://192.0.2.11/stream"
        assert normalize_rtsp_url(url) == url

    def test_string_without_scheme_returned_as_is(self):
        """允許傳入本地檔案路徑 —— edge worker 要能吃錄影檔。"""
        assert normalize_rtsp_url(r"D:\recordings\cam1_001.mp4") == r"D:\recordings\cam1_001.mp4"

    def test_user_only_no_colon(self):
        url = "rtsp://admin@192.0.2.11/stream"
        assert normalize_rtsp_url(url) == url

    def test_password_with_colon(self):
        result = normalize_rtsp_url("rtsp://admin:pa:ss@192.0.2.12/s")
        assert result == "rtsp://admin:pa%3Ass@192.0.2.12/s"

    def test_password_with_slash_and_question_mark(self):
        result = normalize_rtsp_url("rtsp://admin:a/b?c@192.0.2.12/s")
        assert result == "rtsp://admin:a%2Fb%3Fc@192.0.2.12/s"

    def test_is_not_idempotent_by_design(self):
        """已編碼的 URL 再跑一次會雙重編碼，'%' 變成 '%25'。

        這是已知限制，docstring 有明確警告：傳入必須是原始未編碼的 URL。
        測試在此記錄該行為，避免有人誤以為重複呼叫安全。
        """
        assert normalize_rtsp_url(SAMPLE_FIXED) != SAMPLE_FIXED
        assert "%2540" in normalize_rtsp_url(SAMPLE_FIXED)

    def test_host_with_port_preserved(self):
        result = normalize_rtsp_url("rtsp://admin:p@ss@192.0.2.13:554/stream_1")
        assert result == "rtsp://admin:p%40ss@192.0.2.13:554/stream_1"


class TestBuildRtspUrl:
    """帳密與 URL 分開傳入，由這裡合成 —— 呼叫端不必自己處理編碼。

    存在的理由是一個實際發生過的故障：業務層（C# 側）用自己的實作組出
    **已經 percent-encode 過**的完整 URL，感知層收到後又跑一次
    normalize_rtsp_url，'%40' 變成 '%2540'，兩支攝影機全部 401 Unauthorized。
    兩邊各自實作是授權邊界的要求（不可共用程式碼），所以真正的解法是讓
    **介面上不要出現「已編碼的 URL」這種需要雙方約定的東西** ——
    傳原始帳密，編碼只發生在最後這一步。
    """

    def test_composes_credentials(self):
        assert build_rtsp_url("rtsp://192.0.2.10/s", "admin", "pw") == \
            "rtsp://admin:pw@192.0.2.10/s"

    def test_does_not_encode(self):
        """組裝不編碼 —— 編碼統一由 normalize_rtsp_url 做，全系統只有一處。"""
        assert build_rtsp_url("rtsp://192.0.2.10/s", "admin", "s3cr3t@pw") == \
            "rtsp://admin:s3cr3t@pw@192.0.2.10/s"

    def test_pipeline_encodes_at_sign_exactly_once(self):
        """組裝 → normalize 的完整路徑，就是 worker 實際會走的那一條。"""
        built = build_rtsp_url("rtsp://192.0.2.10/s", "admin", "s3cr3t@pw")
        assert normalize_rtsp_url(built) == \
            "rtsp://admin:s3cr3t%40pw@192.0.2.10/s"

    def test_pipeline_encodes_percent_exactly_once(self):
        """'%' 最危險 —— 少編一次或多編一次都會安靜地認證失敗。"""
        built = build_rtsp_url("rtsp://192.0.2.10/s", "admin", "a%b")
        assert normalize_rtsp_url(built) == "rtsp://admin:a%25b@192.0.2.10/s"

    def test_without_credentials_unchanged(self):
        url = "rtsp://192.0.2.10/s"
        assert build_rtsp_url(url, None, None) == url
        assert build_rtsp_url(url, "", "") == url

    def test_username_without_password(self):
        """有些攝影機不設密碼。硬塞 ':' 會讓部分裝置拒絕連線。"""
        assert build_rtsp_url("rtsp://192.0.2.10/s", "admin", None) == \
            "rtsp://admin@192.0.2.10/s"

    def test_credentials_already_in_url_are_kept(self):
        """URL 自己就帶帳密時不重複加 —— 單機測試常直接給完整 URL。"""
        url = "rtsp://admin:pw@192.0.2.10/s"
        assert build_rtsp_url(url, "other", "other") == url

    def test_local_file_path_unchanged(self):
        """edge worker 要能吃錄影檔。"""
        assert build_rtsp_url(r"D:\rec\cam1.mp4", "admin", "pw") == r"D:\rec\cam1.mp4"

    def test_plain_password_survives_pipeline_unchanged(self):
        """不含特殊字元時整條路徑不該動到密碼。"""
        built = build_rtsp_url("rtsp://192.0.2.10/s", "admin", "plainpw")
        assert normalize_rtsp_url(built) == "rtsp://admin:plainpw@192.0.2.10/s"


class TestMaskUrl:
    """log 與 metadata 不可寫出密碼。"""

    def test_masks_password(self):
        masked = mask_url(SAMPLE_FIXED)
        assert masked == "rtsp://admin:***@192.0.2.10/Src/MediaInput/stream_1"

    def test_masks_raw_password_with_at_sign(self):
        """未編碼的密碼也不能洩漏 —— 密碼含 '@' 時特別容易漏掉後半段。"""
        masked = mask_url(SAMPLE_RAW)
        assert "s3cr3t" not in masked
        assert "pw@" not in masked

    def test_no_userinfo_unchanged(self):
        url = "rtsp://192.0.2.11/stream"
        assert mask_url(url) == url

    def test_no_scheme_unchanged(self):
        assert mask_url("cam1_001.mp4") == "cam1_001.mp4"

    def test_user_without_password_still_masked(self):
        """沒有密碼時仍加上 ***。輸出略有失真但不會洩漏，log 用途可接受。"""
        assert mask_url("rtsp://admin@192.0.2.12/s") == "rtsp://admin:***@192.0.2.12/s"


class TestRealFfmpegErrors:
    """過濾已知無害訊息，讓真正的問題不被淹沒。"""

    BENIGN = ("[segment @ 000001210b2a1940] Timestamps are unset in a packet "
              "for stream 0. This is deprecated and will stop working in the future.")

    def _write(self, tmp_path, content):
        p = tmp_path / "cam1_ffmpeg.log"
        p.write_text(content, encoding="utf-8")
        return str(p)

    def test_benign_message_filtered(self):
        """部分攝影機的 HEVC packet 缺 PTS 會產生這行，但輸出檔實測完整。"""
        assert any(b in self.BENIGN for b in BENIGN_FFMPEG_MESSAGES)

    def test_only_benign_gives_empty(self, tmp_path):
        path = self._write(tmp_path, self.BENIGN + "\n")
        assert real_ffmpeg_errors(path) == []

    def test_real_error_kept(self, tmp_path):
        err = "[rtsp @ 0000] method DESCRIBE failed: 401 Unauthorized"
        path = self._write(tmp_path, f"{self.BENIGN}\n{err}\n")
        assert real_ffmpeg_errors(path) == [err]

    def test_multiple_real_errors_kept_in_order(self, tmp_path):
        lines = ["Connection timed out", "Server returned 404 Not Found"]
        path = self._write(tmp_path, "\n".join([self.BENIGN] + lines) + "\n")
        assert real_ffmpeg_errors(path) == lines

    def test_blank_lines_ignored(self, tmp_path):
        path = self._write(tmp_path, "\n\n   \n")
        assert real_ffmpeg_errors(path) == []

    def test_empty_file(self, tmp_path):
        path = self._write(tmp_path, "")
        assert real_ffmpeg_errors(path) == []

    def test_missing_file_gives_empty_not_raise(self, tmp_path):
        """log 檔不存在不該讓收尾流程掛掉。"""
        assert real_ffmpeg_errors(str(tmp_path / "nope.log")) == []

    def test_lines_are_stripped(self, tmp_path):
        path = self._write(tmp_path, "   Connection refused   \n")
        assert real_ffmpeg_errors(path) == ["Connection refused"]
