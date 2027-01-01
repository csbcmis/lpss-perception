"""啟動時印出「現在跑的是哪一版程式」。

**為什麼不是手寫版號。** 程式碼可能是掛載進容器的，容器裡沒有
git、映像 tag 也不隨程式更新 —— 唯一能回答「線上跑的是哪一版」的東西只有
檔案本身。而手寫的版號有個致命弱點：它答不出**局部更新**。實際發生過的故障是
上傳了 ``worker.py`` 卻漏了 ``ocr.py``，服務行為不一致，而手寫版號會顯示
「新版」因為那個常數跟著 worker.py 一起上去了。

指紋是所有 ``.py`` 的內容雜湊聚合，漏傳任何一支都會變 —— 它答的是「這一整份
程式碼是什麼」而不是「我以為我部署了什麼」。

另外印每支關鍵檔的雜湊與時間，這樣兩台機器比對版本時看得出**是哪一支**不同，
而不是只知道「不一樣」。

**要能從開發機直接比對線上**，因此兩件事必須成立（兩者都踩過）：
排除的目錄要與 ``.dockerignore`` 一致，換行符要正規化。詳見下方註解。
本機比對線上的方式：

    cd perception && python -c "import version; print(version.describe()[0])"
"""
import hashlib
import logging
import os
import time

log = logging.getLogger(__name__)

# 這幾支是行為的核心，版本不一致的後果最嚴重（配對規則、判定規則、設定載入）。
# 逐支列出讓比對版本時看得出是哪一支不同。
KEY_FILES = (
    "main.py",
    "edge/worker.py",
    "perceive/ppyoloe.py",
    "perceive/boxmot_tracker.py",
    "alpr/gating.py",
    "alpr/ocr.py",
    "alpr/base.py",
    "region.py",
    "rpc/service.py",
)


# 不納入指紋的目錄。**這份清單必須與 repo 根目錄的 `.dockerignore` 一致** ——
# 映像裡沒有的東西若算進指紋，本機算出來的值就永遠不可能跟容器裡的相符，
# 而「線上跑的是不是我手上這份」正是指紋要回答的問題。改一邊就要改另一邊。
#
# 曾經只排除 __pycache__ 與 tests，而 .dockerignore 另外擋掉 tools 與 train：
# 本機看到 35 支 .py、容器裡只有 23 支，兩邊的指紋從來沒有對上過。
EXCLUDED_DIRS = ("__pycache__", "tests", "tools", "train")


def _iter_sources(root):
    """走訪 root 底下所有 .py，回傳相對路徑排序後的清單。

    排序是必要的：``os.walk`` 的順序依檔案系統而定，不排序的話同一份程式碼在
    不同機器上會算出不同的指紋，那個指紋就沒有比對價值了。
    """
    found = []
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS]
        for name in files:
            if name.endswith(".py"):
                path = os.path.join(base, name)
                found.append((os.path.relpath(path, root).replace("\\", "/"),
                              path))
    return sorted(found)


def _digest(path):
    """檔案內容的 SHA256，**換行符先正規化成 LF**。

    開發機是 Windows（工作區 CRLF，見 git core.autocrlf），容器是
    Linux（LF）。指紋算的是位元組，不正規化的話同一份程式碼在兩邊必然不同 ——
    這曾經讓「線上是不是我手上這份」完全無法判斷，還誤判成「部署沒生效」。
    換行符不影響程式行為，就不該影響指紋。
    """
    with open(path, "rb") as handle:
        content = handle.read().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def describe(root=None):
    """算出程式碼指紋，回傳 ``(指紋, [(相對路徑, 短雜湊, mtime)])``。"""
    root = root or os.path.dirname(os.path.abspath(__file__))
    aggregate = hashlib.sha256()
    for relative, path in _iter_sources(root):
        # 路徑一起餵進去：檔案改名或搬移也要讓指紋變動
        aggregate.update(relative.encode("utf-8"))
        try:
            aggregate.update(_digest(path).encode("ascii"))
        except OSError as exc:               # 讀不到就記下來，不要靜默略過
            log.warning("版本指紋略過 %s：%s", relative, exc)

    details = []
    for relative in KEY_FILES:
        path = os.path.join(root, relative)
        try:
            stamp = time.strftime("%Y-%m-%d %H:%M:%S",
                                  time.localtime(os.path.getmtime(path)))
            details.append((relative, _digest(path)[:8], stamp))
        except OSError:
            # 缺檔要看得見。局部更新漏傳一支就是這個症狀，
            # 而它與「功能沒生效」在畫面上完全一樣。
            details.append((relative, "缺檔", "-"))
    return aggregate.hexdigest()[:12], details


def log_version(root=None):
    """把版本資訊寫進 log。啟動時呼叫一次。"""
    try:
        fingerprint, details = describe(root)
    except Exception as exc:                # noqa: BLE001 —— 印版號不該讓服務起不來
        log.warning("版本指紋計算失敗：%s", exc)
        return None

    # 部署時可另外放一個 VERSION 檔（內容自由，例如 git commit）。
    # 有就印，沒有也不影響 —— 指紋本身已經能唯一辨識這份程式碼。
    label = os.environ.get("CODE_VERSION", "")
    if not label:
        root = root or os.path.dirname(os.path.abspath(__file__))
        marker = os.path.join(root, "VERSION")
        if os.path.exists(marker):
            try:
                with open(marker, encoding="utf-8") as handle:
                    label = handle.read().strip()
            except OSError:
                label = ""

    log.info("程式碼指紋 %s%s", fingerprint, f"（{label}）" if label else "")
    for relative, short, stamp in details:
        log.info("  %-24s %s  %s", relative, short, stamp)
    return fingerprint
