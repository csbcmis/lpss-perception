"""gRPC 伺服端的 IDP JWT 驗證。

驗證語意：

* access token 是 **RS256**，公鑰在 ``{authority}/oauth2/v1.0/certs``（JWKS）。
  discovery 文件寫的 HS256 是 id_token 的，不適用 access token —— 演算法
  在這裡硬寫死，不看 discovery。
* **不驗 aud**，隔離靠 scope：``scp`` claim（空白分隔）必須包含
  ``IDP_REQUIRED_SCOPE``。
* issuer 是 authority 裸網址的精確比對（無尾斜線）。
* **驗證只發生在 RPC 建立時** —— 長串流（SubscribePlateReads）跨過 token
  過期不斷流，與 .NET JwtBearer 在請求開始時驗一次的語意相同。重連時
  client 會帶新 token。

要防的兩種 IDP 行為：

* **kid 在金鑰輪替後可能不變**。快取的公鑰對不上新簽章時，要用同 kid 重抓一次 JWKS ——
  驗簽失敗會強制刷新一次再判，並以最小間隔節流防止壞 token 洪流打爆 IDP。
* **JWKS 可能回 ``{"keys": []}`` 且 HTTP 200**，
  空集合視為抓取失敗，不能當成「沒有金鑰所以放行」。

設定全走環境變數且**無預設值**（授權邊界第 4 條，IDP 網址是內部網址）：

* ``IDP_AUTHORITY``      必填，缺值拒絕啟動（安靜降級是最難查的故障）
* ``IDP_REQUIRED_SCOPE`` 必填，同上
* ``IDP_CA_CERT``        選配，內部 CA 憑證檔路徑（容器缺系統 CA 時掛入）

JWKS 是**惰性抓取**：啟動時不連 IDP —— IDP 掛掉不該擋住攝影機管線起動，
只有訂閱受影響（該次呼叫回 UNAVAILABLE）。抓到過一次之後公鑰留在快取，
IDP 短暫離線期間既有 token 仍驗得過。
"""

import json
import logging
import os
import ssl
import threading
import time
import urllib.request
from dataclasses import dataclass

import grpc
import jwt

log = logging.getLogger(__name__)

JWKS_PATH = "/oauth2/v1.0/certs"

# 驗簽失敗觸發的強制刷新，兩次之間的最小間隔。刷新是對 IDP 的一次 HTTP
# 請求，沒有節流的話，一個拿壞 token 掃描的來源就能讓這裡變成打 IDP 的放大器
REFRESH_MIN_INTERVAL_S = 30

# IDP 以本地時鐘簽發 iat/exp，與本機時鐘的小幅漂移不該讓合法 token 被拒
CLOCK_SKEW_LEEWAY_S = 30


@dataclass(frozen=True)
class IdpConfig:
    """IDP 驗證設定，值一律來自環境變數。"""

    authority: str
    required_scope: str
    ca_cert: str | None = None


def load_idp_config(environ=os.environ):
    """讀取並檢查 IDP 環境變數。缺必填值就拋 RuntimeError —— 呼叫端讓服務
    拒絕啟動，不可以退回「不驗證」。"""
    authority = (environ.get("IDP_AUTHORITY") or "").strip().rstrip("/")
    required_scope = (environ.get("IDP_REQUIRED_SCOPE") or "").strip()
    if not authority or not required_scope:
        raise RuntimeError(
            "IDP_AUTHORITY 與 IDP_REQUIRED_SCOPE 必須設定（gRPC 驗證）。"
            "缺值拒絕啟動 —— 不驗證的服務起來了才是事故。")
    ca_cert = (environ.get("IDP_CA_CERT") or "").strip() or None
    if ca_cert and not os.path.isfile(ca_cert):
        raise RuntimeError(f"IDP_CA_CERT 指向的檔案不存在：{ca_cert}")
    return IdpConfig(authority=authority, required_scope=required_scope,
                     ca_cert=ca_cert)


class JwksCache:
    """JWKS 公鑰快取。fetcher 可注入（測試用），預設走 HTTPS 抓 IDP。"""

    def __init__(self, jwks_url, ca_cert=None, fetcher=None):
        self._jwks_url = jwks_url
        self._fetcher = fetcher or self._fetch_http
        self._ssl_context = (ssl.create_default_context(cafile=ca_cert)
                             if ca_cert else ssl.create_default_context())
        self._keys = {}           # kid -> 公鑰物件
        self._attempted_at = 0.0  # 上次抓取「嘗試」的 monotonic 時間（成敗都算）
        self._fetching = False    # single-flight：同一時間只有一條執行緒在抓
        self._lock = threading.Lock()

    def _fetch_http(self):
        with urllib.request.urlopen(
                self._jwks_url, timeout=10, context=self._ssl_context) as resp:
            return json.loads(resp.read())

    @staticmethod
    def _parse(data):
        """解析 JWKS 回應。空 keys 視為失敗（見模組說明）。"""
        jwks = data.get("keys") or []
        if not jwks:
            raise RuntimeError("IDP JWKS 回傳空的 keys（公鑰尚未產生或遺失）")
        return {entry.get("kid"): jwt.PyJWK.from_dict(entry).key
                for entry in jwks}

    def key_for(self, kid, force=False):
        """取 kid 對應的公鑰；快取沒有（或 force）就抓一次。

        抓取在**鎖外**進行且 single-flight（外部審查的可靠性問題）：先前是
        拿著鎖做最長 10 秒的網路請求，IDP 不通時進來的 RPC 逐筆排隊各等
        10 秒，32 個 gRPC worker 會被逐一佔滿。現在同一時間最多一條執行緒
        在抓，其他請求直接以快取現值判定。

        節流看「上次嘗試」不是「上次成功」—— 只看成功時間的話，從來沒
        成功過（冷啟動撞上 IDP 停機）節流永遠不生效，正是 worker 被佔滿
        的那條路徑。節流中（或別條執行緒抓取中）而快取還是空的，拋例外
        讓呼叫端回 UNAVAILABLE —— 回 None 會被判成「壞 token」
        （UNAUTHENTICATED），業務層就不重試了。抓取失敗同樣往上拋。
        """
        with self._lock:
            if not force and kid in self._keys:
                return self._keys[kid]
            throttled = (self._attempted_at > 0 and
                         time.monotonic() - self._attempted_at
                         < REFRESH_MIN_INTERVAL_S)
            if throttled or self._fetching:
                if not self._keys:
                    raise RuntimeError(
                        "JWKS 尚無可用公鑰且抓取節流中（IDP 可能不通）")
                return self._keys.get(kid)
            self._fetching = True
            self._attempted_at = time.monotonic()
        try:
            keys = self._parse(self._fetcher())
        except BaseException:
            with self._lock:
                self._fetching = False
            raise
        with self._lock:
            self._keys = keys
            self._fetching = False
        log.info("JWKS 已更新：%d 把公鑰", len(keys))
        return keys.get(kid)


def _abort_handler_like(handler, code, details):
    """回傳一個與原 handler **同串流型別**的 handler，行為只有 abort。

    直接回 unary_unary 的 abort handler 對 streaming 方法會型別錯亂，
    因此照原 handler 的四種組合建對應的 handler，序列化器也照抄。
    """
    def abort_unary(request, context):
        context.abort(code, details)

    def abort_stream(request, context):
        context.abort(code, details)
        yield  # 不會執行到；讓這個函式成為 generator

    kwargs = {
        "request_deserializer": handler.request_deserializer,
        "response_serializer": handler.response_serializer,
    }
    if handler.request_streaming and handler.response_streaming:
        return grpc.stream_stream_rpc_method_handler(
            lambda it, ctx: abort_stream(it, ctx), **kwargs)
    if handler.request_streaming:
        return grpc.stream_unary_rpc_method_handler(
            lambda it, ctx: abort_unary(it, ctx), **kwargs)
    if handler.response_streaming:
        return grpc.unary_stream_rpc_method_handler(abort_stream, **kwargs)
    return grpc.unary_unary_rpc_method_handler(abort_unary, **kwargs)


class JwtAuthInterceptor(grpc.ServerInterceptor):
    """對所有 PerceptionService RPC 驗 IDP access token。"""

    def __init__(self, config, fetcher=None):
        self._issuer = config.authority
        self._required_scope = config.required_scope
        self._jwks = JwksCache(config.authority + JWKS_PATH,
                               ca_cert=config.ca_cert, fetcher=fetcher)

    def validate(self, metadata):
        """驗證 metadata 裡的 token。回 None 表通過，否則 (StatusCode, 訊息)。

        訊息只講類別不回細節 —— 這是對外的服務，錯誤訊息不該變成
        探測工具的回饋。細節進 log。
        """
        token = self._bearer_token(metadata)
        if token is None:
            return (grpc.StatusCode.UNAUTHENTICATED, "缺少 Bearer token")

        try:
            header = jwt.get_unverified_header(token)
        except jwt.InvalidTokenError:
            return (grpc.StatusCode.UNAUTHENTICATED, "token 格式不正確")
        # access token 一律 RS256。明確擋掉其他演算法 —— 尤其 HS256：
        # 用「公鑰當對稱金鑰」的混淆攻擊只有這一行擋得住
        if header.get("alg") != "RS256":
            log.warning("拒絕非 RS256 的 token（alg=%s）", header.get("alg"))
            return (grpc.StatusCode.UNAUTHENTICATED, "token 演算法不正確")

        kid = header.get("kid")
        try:
            key = self._jwks.key_for(kid)
        except Exception as exc:
            log.warning("JWKS 取得失敗：%s", exc)
            return (grpc.StatusCode.UNAVAILABLE, "無法取得 IDP 簽章金鑰")
        if key is None:
            return (grpc.StatusCode.UNAUTHENTICATED, "token 簽章金鑰不明")

        try:
            claims = self._decode(token, key)
        except jwt.InvalidSignatureError:
            # kid 不變的坑：金鑰輪替後 kid 相同、快取的是舊公鑰。
            # 強制刷新一次再驗；還是不過才是真的壞 token
            try:
                key = self._jwks.key_for(kid, force=True)
            except Exception as exc:
                log.warning("JWKS 強制刷新失敗：%s", exc)
                return (grpc.StatusCode.UNAVAILABLE, "無法取得 IDP 簽章金鑰")
            try:
                claims = self._decode(token, key) if key is not None else None
            except jwt.InvalidTokenError:
                claims = None
            if claims is None:
                return (grpc.StatusCode.UNAUTHENTICATED, "token 驗證失敗")
        except jwt.ExpiredSignatureError:
            return (grpc.StatusCode.UNAUTHENTICATED, "token 已過期")
        except jwt.InvalidTokenError as exc:
            log.warning("token 驗證失敗：%s", exc)
            return (grpc.StatusCode.UNAUTHENTICATED, "token 驗證失敗")

        scopes = str(claims.get("scp", "")).split()
        if self._required_scope not in scopes:
            log.warning("token 缺少 scope %s（sub=%s scp=%s）",
                        self._required_scope, claims.get("sub"),
                        claims.get("scp"))
            return (grpc.StatusCode.PERMISSION_DENIED, "token 缺少必要 scope")
        return None

    def _decode(self, token, key):
        return jwt.decode(
            token, key=key, algorithms=["RS256"], issuer=self._issuer,
            leeway=CLOCK_SKEW_LEEWAY_S,
            options={"verify_aud": False})  # 隔離靠 scope，見模組說明

    @staticmethod
    def _bearer_token(metadata):
        for key, value in metadata or ():
            if key.lower() == "authorization":
                parts = value.split(" ", 1)
                if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1]:
                    return parts[1]
                return None
        return None

    def intercept_service(self, continuation, handler_call_details):
        error = self.validate(handler_call_details.invocation_metadata)
        handler = continuation(handler_call_details)
        if error is None or handler is None:
            return handler
        code, details = error
        return _abort_handler_like(handler, code, details)
