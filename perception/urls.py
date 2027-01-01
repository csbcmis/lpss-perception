"""串流 URL 處理。

抽成共用模組是因為 record.py（錄影工具）與 edge/sources.py（worker 來源層）
都需要同一套規則。兩份實作會漂移，然後變成「錄影工具連得上、worker 連不上」
這種極難追查的問題。
"""

from urllib.parse import quote, unquote, urlsplit, urlunsplit


def normalize_rtsp_url(raw):
    """修正密碼內含 '@' 的 RTSP URL。

    FFmpeg 以第一個 '@' 切分 userinfo 與 host，密碼含 '@' 時會把 host 解析錯
    （例如密碼 "pw@x" 會讓它以為 host 是 "x"）。這裡以最後一個 '@' 為真正
    分界，並將密碼 percent-encode。

    **不是冪等的** —— 傳入必須是原始未編碼的 URL；若已預先編碼，'%' 會被再次
    編碼成 '%25' 而導致認證失敗。

    非 URL 的字串（例如本地檔案路徑）原樣回傳，讓來源層能統一處理。
    """
    if "://" not in raw:
        return raw
    scheme, rest = raw.split("://", 1)
    if "@" not in rest:
        return raw
    userinfo, host_part = rest.rsplit("@", 1)
    if ":" in userinfo:
        user, password = userinfo.split(":", 1)
        userinfo = f"{user}:{quote(password, safe='')}"
    return f"{scheme}://{userinfo}@{host_part}"


def build_rtsp_url(url, username=None, password=None):
    """把帳號密碼合成進 RTSP URL。**只做組裝，不做編碼。**

    產出的是「原始未編碼」的 URL，正好是 :func:`normalize_rtsp_url` 要求的
    輸入形式，來源層照常 normalize 即可 —— 全系統只有那一個地方做編碼。

    設定檔請傳「不含帳密的 URL」＋「原始帳密」兩者分開，不要自己組好完整
    URL 再傳進來。原因是一次實際的故障：業務層自行組出**已編碼**的完整 URL，
    這邊又跑一次 normalize，'%40' 變成 '%2540'，所有攝影機一律 401，
    而錯誤訊息只說 Unauthorized，完全看不出是編碼問題。

    「URL 裡有沒有先編碼過」是兩個 repo 之間無法從資料本身判斷的約定，
    而授權邊界要求兩邊各自實作、不可共用程式碼 —— 約定遲早會漂移。
    所以正解是讓介面上根本不出現那個約定：傳原始值，編碼只有一個地方做。

    URL 本身已帶帳密（單機測試常這樣給）或非 URL（本地錄影檔）時原樣回傳。
    """
    if "://" not in url:
        return url
    scheme, rest = url.split("://", 1)
    if "@" in rest or not username:
        return url

    # 有些攝影機不設密碼。硬塞 ':' 會讓部分裝置拒絕連線。
    userinfo = f"{username}:{password}" if password else username
    return f"{scheme}://{userinfo}@{rest}"


def mask_url(url):
    """遮蔽密碼供 log 與 metadata 輸出。

    沒有密碼時仍會加上 ***，輸出略有失真但不會洩漏，log 用途可接受。
    """
    if "://" not in url or "@" not in url:
        return url
    scheme, rest = url.split("://", 1)
    userinfo, host_part = rest.rsplit("@", 1)
    user = userinfo.split(":", 1)[0] if ":" in userinfo else userinfo
    return f"{scheme}://{user}:***@{host_part}"


def split_http_credentials(url):
    """把 HTTP URL 的帳密拆出來，回傳 (乾淨 URL, 使用者, 密碼)。

    urllib 不接受 URL 內嵌帳密，必須改用 auth handler；但呼叫端習慣「URL 帶
    帳密」的形式（與 RTSP 一致），故在此轉換。

    沒有帳密時回傳 (原 URL, None, None)。
    """
    parts = urlsplit(url)
    if "@" not in parts.netloc:
        return url, None, None
    userinfo, host = parts.netloc.rsplit("@", 1)
    if ":" in userinfo:
        user, password = userinfo.split(":", 1)
    else:
        user, password = userinfo, ""
    clean = urlunsplit((parts.scheme, host, parts.path,
                        parts.query, parts.fragment))
    return clean, unquote(user), unquote(password)
