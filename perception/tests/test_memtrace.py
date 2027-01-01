"""memtrace：沒設 MEM_TRACE 必須什麼都不做；設了要起執行緒並印出「驗證完要關」的提醒。"""

import logging

import memtrace


def test_沒設環境變數就不啟用():
    assert memtrace.start_if_enabled({}) is None
    assert memtrace.start_if_enabled({"MEM_TRACE": "0"}) is None


def test_啟用時起_daemon_執行緒並提醒要關(caplog):
    with caplog.at_level(logging.WARNING, logger="memtrace"):
        thread = memtrace.start_if_enabled({"MEM_TRACE": "1", "MEM_TRACE_INTERVAL_S": "30"})
    assert thread is not None and thread.daemon and thread.is_alive()
    assert "驗證完要把環境變數 MEM_TRACE 拿掉" in caplog.text


def test_快照格式一行一個配置點():
    class Frame:
        filename, lineno = "x.py", 7

    class Stat:
        size_diff, size, count = 2048, 4096, 3
        traceback = [Frame()]

    out = memtrace.format_top([Stat()])
    assert "x.py:7" in out and "+2 KB" in out
