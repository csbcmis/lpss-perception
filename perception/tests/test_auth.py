"""gRPC IDP JWT 驗證（rpc/auth.py）。

用自簽 RSA 金鑰模擬 IDP：fetcher 可注入，不需要真的 IDP 伺服器。
重點案例：kid 輪替後不變、JWKS 可能回空 keys、
HS256 只屬於 id_token（access token 硬性 RS256）。
"""

import time
from collections import namedtuple

import grpc
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from rpc import auth
from rpc.auth import IdpConfig, JwtAuthInterceptor, load_idp_config

AUTHORITY = "https://idp.example.test"
SCOPE = "lpss_perception.access"
KID = "test-kid"


def _keypair():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key(), as_dict=True)
    jwk["kid"] = KID
    return key, jwk


PRIVATE, JWK = _keypair()
PRIVATE2, JWK2 = _keypair()  # 模擬金鑰輪替：不同金鑰、同一個 kid


def _token(private=PRIVATE, *, issuer=AUTHORITY, scope=SCOPE,
           expires_in=600, kid=KID, alg="RS256"):
    now = int(time.time())
    claims = {"sub": "lpss-realtime", "iss": issuer,
              "scp": f"openid profile {scope}" if scope else "openid profile",
              "iat": now, "exp": now + expires_in}
    key = private if alg == "RS256" else "not-a-secret"
    return jwt.encode(claims, key, algorithm=alg, headers={"kid": kid})


def _interceptor(jwks=None, config=None):
    config = config or IdpConfig(authority=AUTHORITY, required_scope=SCOPE)
    return JwtAuthInterceptor(config, fetcher=lambda: {"keys": [jwks or JWK]})


def _metadata(token):
    return (("authorization", f"Bearer {token}"),)


class TestConfig:
    def test_missing_env_refuses_to_start(self):
        with pytest.raises(RuntimeError):
            load_idp_config(environ={})
        with pytest.raises(RuntimeError):
            load_idp_config(environ={"IDP_AUTHORITY": AUTHORITY})

    def test_trailing_slash_stripped(self):
        cfg = load_idp_config(environ={
            "IDP_AUTHORITY": AUTHORITY + "/",
            "IDP_REQUIRED_SCOPE": SCOPE,
        })
        assert cfg.authority == AUTHORITY

    def test_missing_ca_file_refuses(self):
        with pytest.raises(RuntimeError):
            load_idp_config(environ={
                "IDP_AUTHORITY": AUTHORITY,
                "IDP_REQUIRED_SCOPE": SCOPE,
                "IDP_CA_CERT": "Z:/does/not/exist.pem",
            })


class TestValidate:
    def test_valid_token_passes(self):
        assert _interceptor().validate(_metadata(_token())) is None

    def test_missing_header_unauthenticated(self):
        code, _ = _interceptor().validate(())
        assert code == grpc.StatusCode.UNAUTHENTICATED

    def test_malformed_bearer_unauthenticated(self):
        code, _ = _interceptor().validate((("authorization", "Basic abc"),))
        assert code == grpc.StatusCode.UNAUTHENTICATED

    def test_wrong_issuer_rejected(self):
        token = _token(issuer="https://evil.example.test")
        code, _ = _interceptor().validate(_metadata(token))
        assert code == grpc.StatusCode.UNAUTHENTICATED

    def test_expired_rejected(self):
        # leeway 30 秒，過期要超過它才算數
        token = _token(expires_in=-3600)
        code, _ = _interceptor().validate(_metadata(token))
        assert code == grpc.StatusCode.UNAUTHENTICATED

    def test_hs256_confusion_rejected(self):
        """演算法混淆攻擊：拿公鑰內容當 HS256 對稱金鑰簽。
        IDP 的 id_token 是 HS256，但 access token 一律 RS256 ——
        alg 檢查是唯一擋住這類 token 的防線。"""
        token = _token(alg="HS256")
        code, _ = _interceptor().validate(_metadata(token))
        assert code == grpc.StatusCode.UNAUTHENTICATED

    def test_missing_scope_permission_denied(self):
        token = _token(scope="todotask_web.role_sync.sync")
        code, _ = _interceptor().validate(_metadata(token))
        assert code == grpc.StatusCode.PERMISSION_DENIED

    def test_unknown_kid_rejected(self):
        token = _token(kid="other-kid")
        code, _ = _interceptor().validate(_metadata(token))
        assert code == grpc.StatusCode.UNAUTHENTICATED

    def test_key_rotation_same_kid_refreshes(self, monkeypatch):
        """kid 輪替後可能不變 —— 驗簽失敗必須強制刷新
        JWKS 再驗一次，否則輪替後所有新 token 都被拒到快取過期為止。"""
        monkeypatch.setattr(auth, "REFRESH_MIN_INTERVAL_S", 0)
        current = {"jwk": JWK}
        it = JwtAuthInterceptor(
            IdpConfig(authority=AUTHORITY, required_scope=SCOPE),
            fetcher=lambda: {"keys": [current["jwk"]]})
        assert it.validate(_metadata(_token(PRIVATE))) is None  # 快取住舊鑰

        current["jwk"] = JWK2                                   # IDP 換了金鑰
        assert it.validate(_metadata(_token(PRIVATE2))) is None  # 刷新後通過

    def test_empty_jwks_is_unavailable(self):
        it = JwtAuthInterceptor(
            IdpConfig(authority=AUTHORITY, required_scope=SCOPE),
            fetcher=lambda: {"keys": []})
        code, _ = it.validate(_metadata(_token()))
        assert code == grpc.StatusCode.UNAVAILABLE

    def test_jwks_fetch_error_is_unavailable(self):
        def boom():
            raise OSError("IDP 連不上")
        it = JwtAuthInterceptor(
            IdpConfig(authority=AUTHORITY, required_scope=SCOPE), fetcher=boom)
        code, _ = it.validate(_metadata(_token()))
        assert code == grpc.StatusCode.UNAVAILABLE


class TestJwksThrottle:
    """冷快取＋IDP 不通的 worker 佔滿問題（外部審查的可靠性項）。"""

    def _boom_interceptor(self):
        calls = {"n": 0}

        def boom():
            calls["n"] += 1
            raise OSError("IDP 連不上")

        it = JwtAuthInterceptor(
            IdpConfig(authority=AUTHORITY, required_scope=SCOPE), fetcher=boom)
        return it, calls

    def test_failed_fetch_throttles_next_attempt(self):
        """先前的節流只看「上次成功」—— 從來沒成功過（冷啟動撞上 IDP
        停機）節流永遠不生效，每個 RPC 各抓一次、各卡最長 10 秒，
        32 個 gRPC worker 被逐一佔滿。失敗也要起算節流：窗口內的請求
        不再打 IDP，直接 fail-fast 回 UNAVAILABLE（不是 UNAUTHENTICATED
        —— 那會讓業務層以為 token 壞了而不重試）。"""
        it, calls = self._boom_interceptor()
        code, _ = it.validate(_metadata(_token()))
        assert code == grpc.StatusCode.UNAVAILABLE
        code, _ = it.validate(_metadata(_token()))
        assert code == grpc.StatusCode.UNAVAILABLE
        assert calls["n"] == 1  # 節流中，第二個請求沒有再打 IDP

    def test_throttle_window_elapsed_retries(self, monkeypatch):
        monkeypatch.setattr(auth, "REFRESH_MIN_INTERVAL_S", 0)
        it, calls = self._boom_interceptor()
        it.validate(_metadata(_token()))
        it.validate(_metadata(_token()))
        assert calls["n"] == 2  # 窗口過了要重試，不能永久拒絕


_HCD = namedtuple("HCD", ["method", "invocation_metadata"])


class _Aborted(Exception):
    pass


class _FakeContext:
    code = None

    def abort(self, code, details):
        self.code = code
        raise _Aborted()


class TestInterceptor:
    def _continuation(self, handler):
        return lambda details: handler

    def test_valid_call_gets_original_handler(self):
        handler = grpc.unary_unary_rpc_method_handler(lambda req, ctx: "ok")
        got = _interceptor().intercept_service(
            self._continuation(handler),
            _HCD("/lpss.PerceptionService/GetHealth", _metadata(_token())))
        assert got is handler

    def test_invalid_unary_call_aborts(self):
        handler = grpc.unary_unary_rpc_method_handler(lambda req, ctx: "ok")
        got = _interceptor().intercept_service(
            self._continuation(handler),
            _HCD("/lpss.PerceptionService/GetHealth", ()))
        ctx = _FakeContext()
        with pytest.raises(_Aborted):
            got.unary_unary(None, ctx)
        assert ctx.code == grpc.StatusCode.UNAUTHENTICATED

    def test_invalid_stream_call_aborts_with_stream_handler(self):
        """對 streaming RPC 必須回 streaming 型別的 abort handler ——
        回 unary 的會型別錯亂，client 看到的不是 UNAUTHENTICATED。"""
        handler = grpc.unary_stream_rpc_method_handler(
            lambda req, ctx: iter(()))
        got = _interceptor().intercept_service(
            self._continuation(handler),
            _HCD("/lpss.PerceptionService/SubscribePlateReads", ()))
        assert got.response_streaming and not got.request_streaming
        ctx = _FakeContext()
        with pytest.raises(_Aborted):
            next(got.unary_stream(None, ctx))
        assert ctx.code == grpc.StatusCode.UNAUTHENTICATED

    def test_unregistered_method_passes_through(self):
        # continuation 回 None（未知方法）時不包裝，讓 gRPC 自己回 UNIMPLEMENTED
        got = _interceptor().intercept_service(
            lambda details: None, _HCD("/nope/Nope", ()))
        assert got is None
