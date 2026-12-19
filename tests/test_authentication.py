from __future__ import annotations

import asyncio
import base64
from collections import defaultdict
from dataclasses import dataclass, replace
import time
import traceback
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

from aiohttp import (
    ClientError,
    ClientPayloadError,
    ClientResponseError,
    ClientSession,
    ConnectionTimeoutError,
    hdrs,
    web,
)
from aiohttp.test_utils import TestServer
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa
import meteorjson
import pytest

from deebot_client.api_client import ApiClient
from deebot_client.authentication import Authenticator, create_rest_config
from deebot_client.exceptions import (
    AuthenticationError,
    DeviceVerificationRequiredError,
    InvalidAuthenticationError,
    InvalidVerificationCodeError,
)
from deebot_client.models import AccountCredentials, Credentials
from tests.helpers.crypto import decrypt
from tests.helpers.tasks import block_till_done

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from deebot_client.authentication import RestConfiguration


_ACCOUNT_ID = "test@example.com"
_PASSWORD_HASH = "password-hash"  # noqa: S105
_PASSWORD = "p@ss+word/="  # noqa: S105
_EMAIL_CODE = "469831"
_DEVICE_ID = "ABC12345"
_PUBLIC_KEY_CONFIG = "PUBLIC.KEY.CONFIG"
_REDIRECT_ERRORS = [
    ("app://login", "NonHttpUrlRedirectClientError"),
    ("http://host:99999/", "InvalidUrlRedirectClientError"),
]


@dataclass(frozen=True, kw_only=True)
class _RecordedRequest:
    """Request received by the fake Ecovacs api."""

    path: str
    query: dict[str, str]
    json: dict[str, Any] | None


class _FakeEcovacsApi:
    """Fake Ecovacs api, which answers with the configured payload per endpoint.

    Requests are routed by the last segment of their path, so a test only needs
    to configure the endpoints it cares about. Requesting an endpoint without a
    payload fails with a 404 instead of silently succeeding.
    """

    def __init__(self, responses: dict[str, Any]) -> None:
        self.url = ""
        self.responses = responses
        self.requests: defaultdict[str, list[_RecordedRequest]] = defaultdict(list)
        self._server: TestServer | None = None

    async def start(self) -> None:
        """Start the api."""
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", self._handle)
        self._server = TestServer(app)
        # the access log would leak the credentials of the query into the log
        await self._server.start_server(access_log=None)
        self.url = str(self._server.make_url("")).rstrip("/")

    async def stop(self) -> None:
        """Stop the api."""
        if self._server is not None:
            await self._server.close()

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        endpoint = request.path.rpartition("/")[2]
        self.requests[endpoint].append(
            _RecordedRequest(
                path=request.path,
                query=dict(request.query),
                json=meteorjson.loads(await request.read())
                if request.can_read_body
                else None,
            )
        )

        if endpoint not in self.responses:
            raise web.HTTPNotFound
        response = self.responses[endpoint]
        if callable(response):
            result = response(request)
            assert isinstance(result, web.StreamResponse)
            return result
        body = meteorjson.dumps(response)

        if request.method == hdrs.METH_POST:
            return web.Response(body=body, content_type="application/json")
        # the auth api returns a json, but declares it as text
        return web.Response(body=body, content_type="text/plain", charset="utf-8")


def _key_config(value: Any) -> dict[str, Any]:
    return {"key": _PUBLIC_KEY_CONFIG, "value": value}


def _public_key_config(
    public_key: rsa.RSAPublicKey | ec.EllipticCurvePublicKey | ed25519.Ed25519PublicKey,
) -> str:
    """Return the public key configuration value as sent by the api."""
    encoded_key = base64.b64encode(
        public_key.public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    ).decode()
    return meteorjson.dumps({"publicKey": encoded_key}).decode()


def _successful_responses(private_key: rsa.RSAPrivateKey) -> dict[str, Any]:
    """Return the responses of a successful login and device verification."""
    user_data = {"uid": "user-id", "accessToken": "access-token"}
    user = {"code": "0000", "data": user_data}
    return {
        "login": user,
        "loginCheckMobile": user,
        "login2": {
            "code": "0000",
            "data": {**user_data, "loginResult": "SUCCESS", "riskTicket": None},
        },
        "loginByRiskVerify": {
            "code": "0000",
            "data": {**user_data, "loginResult": "SUCCESS"},
        },
        "verifyDevice": user,
        "sendEmailVerifyCode": {"code": "0000", "data": {"verifyId": "verify-id"}},
        "getAuthCode": {"code": "0000", "data": {"authCode": "auth-code"}},
        "getConfig": {
            "code": "0000",
            "data": [_key_config(_public_key_config(private_key.public_key()))],
        },
        "user.do": {
            "result": "ok",
            "userId": "user-id",
            "token": "portal-token",
            "last": 604800000,
        },
    }


@pytest.fixture(scope="session")
def private_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture
async def api(private_key: rsa.RSAPrivateKey) -> AsyncGenerator[_FakeEcovacsApi]:
    api = _FakeEcovacsApi(_successful_responses(private_key))
    await api.start()
    yield api
    await api.stop()


@pytest.fixture
def alpha_2_country() -> str:
    return "US"


@pytest.fixture
async def auth(
    session: ClientSession, api: _FakeEcovacsApi, alpha_2_country: str
) -> AsyncGenerator[Authenticator]:
    authenticator = Authenticator(
        create_rest_config(
            session=session,
            device_id=_DEVICE_ID,
            alpha_2_country=alpha_2_country,
            override_rest_url=api.url,
        ),
        _ACCOUNT_ID,
        _PASSWORD_HASH,
    )
    yield authenticator
    await authenticator.teardown()


@pytest.fixture
def cloud_config(
    session: ClientSession, api: _FakeEcovacsApi, alpha_2_country: str
) -> RestConfiguration:
    # The fake api stands in for the Ecovacs cloud.
    config = create_rest_config(
        session=session,
        device_id=_DEVICE_ID,
        alpha_2_country=alpha_2_country,
        override_rest_url=api.url,
    )
    return replace(config, self_hosted=False)


@pytest.fixture
async def password_auth(
    cloud_config: RestConfiguration,
) -> AsyncGenerator[Authenticator]:
    authenticator = Authenticator(
        cloud_config, _ACCOUNT_ID, _PASSWORD_HASH, password=_PASSWORD
    )
    yield authenticator
    await authenticator.teardown()


def _require_risk_verification(api: _FakeEcovacsApi) -> None:
    api.responses["login2"] = {
        "code": "0000",
        "data": {
            "uid": None,
            "accessToken": None,
            "loginResult": "HIGH_RISK",
            "riskTicket": "risk-ticket",
            "loginRiskScene": "NEW_DEVICE",
        },
    }


@pytest.fixture
async def risk_auth(
    api: _FakeEcovacsApi, password_auth: Authenticator
) -> Authenticator:
    _require_risk_verification(api)
    with pytest.raises(DeviceVerificationRequiredError):
        await password_auth.authenticate()
    await password_auth.request_device_verification_code()
    return password_auth


@pytest.fixture
async def endpoint_auth(
    api: _FakeEcovacsApi,
    auth: Authenticator,
    password_auth: Authenticator,
    endpoint: str,
) -> Authenticator:
    """Prepare a login or verification against the endpoint under test."""
    if endpoint == "loginByRiskVerify":
        _require_risk_verification(api)
        with pytest.raises(DeviceVerificationRequiredError):
            await password_auth.authenticate()
        await password_auth.request_device_verification_code()
    return password_auth if endpoint in {"login2", "loginByRiskVerify"} else auth


async def _login(auth: Authenticator, endpoint: str) -> Credentials:
    if endpoint in {"verifyDevice", "loginByRiskVerify"}:
        return await auth.verify_device(_EMAIL_CODE)
    return await auth.authenticate()


def _decrypt_parameter(
    private_key: rsa.RSAPrivateKey | ec.EllipticCurvePrivateKey,
    params: dict[str, Any],
    parameter: str,
) -> str:
    return decrypt(private_key, base64.b64decode(params[parameter])).decode()


async def test_authenticator_authenticate(rest_config: RestConfiguration) -> None:
    on_changed_called = asyncio.Event()

    async def on_changed(_: Credentials) -> None:
        if on_changed_called.is_set():
            pytest.fail("Event was already set")
        on_changed_called.set()

    with patch("deebot_client.authentication._AuthClient", spec_set=True) as api_client:
        login_mock: AsyncMock = api_client.return_value.login
        login_mock.return_value = Credentials(
            "token", "user_id", int(time.time() + 123456789)
        )
        authenticator = Authenticator(rest_config, "test", "test")

        unsub = authenticator.subscribe(on_changed)

        assert (await authenticator.authenticate()) == login_mock.return_value
        login_mock.assert_awaited_once()
        async with asyncio.timeout(0.1):
            await on_changed_called.wait()
            on_changed_called.clear()

        login_mock.reset_mock()

        # re-authenticate but this time we can use the cached credentials
        assert (await authenticator.authenticate()) == login_mock.return_value
        login_mock.assert_not_called()
        assert not on_changed_called.is_set()

        # Unsubscribe from authenticator
        unsub()

        # re-authenticate with force=True should call again the api
        assert (await authenticator.authenticate(force=True)) == login_mock.return_value
        login_mock.assert_awaited_once()
        assert not on_changed_called.is_set()


@pytest.mark.parametrize(
    (
        "country",
        "override_rest_url",
        "expected_portal_url",
        "expected_login_url",
        "expected_auth_code_url",
    ),
    [
        (
            "CN",
            "http://example.com",
            "http://example.com",
            "http://example.com",
            "http://example.com",
        ),
        (
            "CN",
            None,
            "https://portal.ecouser.net",
            "https://gl-cn-api.ecovacs.cn",
            "https://gl-cn-openapi.ecovacs.cn",
        ),
        (
            "IT",
            "http://example.com",
            "http://example.com",
            "http://example.com",
            "http://example.com",
        ),
        (
            "IT",
            None,
            "https://portal-eu.ecouser.net",
            "https://gl-it-api.ecovacs.com",
            "https://gl-it-openapi.ecovacs.com",
        ),
    ],
)
def test_config_override_rest_url(
    session: ClientSession,
    country: str,
    override_rest_url: str | None,
    expected_portal_url: str,
    expected_login_url: str,
    expected_auth_code_url: str,
) -> None:
    """Test rest configuration."""
    config = create_rest_config(
        session=session,
        device_id="123",
        alpha_2_country=country,
        override_rest_url=override_rest_url,
    )
    assert config.portal_url == expected_portal_url
    assert config.login_url == expected_login_url
    assert config.auth_code_url == expected_auth_code_url


async def test_login_completes_login_and_sanitizes_response_log(
    api: _FakeEcovacsApi,
    auth: Authenticator,
    caplog: pytest.LogCaptureFixture,
) -> None:
    api.responses["user.do"]["userId"] = "short-user-id"

    credentials = await auth.authenticate()

    assert credentials.token == "portal-token"  # noqa: S105
    assert credentials.user_id == "short-user-id"
    assert credentials.expires_at > time.time()
    assert "'accessToken': '[REMOVED]'" in caplog.text
    assert "access-token" not in caplog.text

    request = api.requests["login"][0]
    assert request.path == (
        f"/v1/private/us/EN/{_DEVICE_ID}/global_e/3.16.1/google_play/1/user/login"
    )
    assert request.query["account"] == _ACCOUNT_ID
    assert request.query["password"] == _PASSWORD_HASH
    assert api.requests["user.do"][0].json == {
        "edition": "ECOGLOBLE",
        "userId": "user-id",
        "token": "auth-code",
        "realm": "ecouser.net",
        "resource": _DEVICE_ID,
        "org": "ECOWW",
        "last": "",
        "country": "US",
        "todo": "loginByItToken",
    }


async def test_login_without_validity_expires_after_7_days(
    api: _FakeEcovacsApi, auth: Authenticator
) -> None:
    del api.responses["user.do"]["last"]
    started = time.time()

    credentials = await auth.authenticate()

    assert credentials.expires_at >= int(started + 7 * 24 * 60 * 60 * 0.99)


@pytest.mark.parametrize("alpha_2_country", ["CN"])
async def test_login_china_uses_check_mobile_endpoint(
    api: _FakeEcovacsApi, auth: Authenticator
) -> None:
    credentials = await auth.authenticate()

    assert credentials.token == "portal-token"  # noqa: S105
    assert api.requests["loginCheckMobile"][0].path == (
        f"/v1/private/cn/EN/{_DEVICE_ID}/global_e/3.16.1/google_play/1/user/loginCheckMobile"
    )
    portal_json = api.requests["user.do"][0].json
    assert portal_json is not None
    assert portal_json["org"] == "ECOCN"
    assert portal_json["country"] == "Chinese"


@pytest.mark.parametrize(
    ("code", "error_type"),
    [
        ("1005", InvalidAuthenticationError),
        ("1010", InvalidAuthenticationError),
        ("1012", InvalidVerificationCodeError),
        ("1013", DeviceVerificationRequiredError),
    ],
)
async def test_auth_response_error_codes(
    api: _FakeEcovacsApi,
    auth: Authenticator,
    code: str,
    error_type: type[AuthenticationError],
) -> None:
    api.responses["login"] = {"code": code, "msg": f"error {code}", "data": None}

    with pytest.raises(error_type, match=f"error {code}"):
        await auth.authenticate()

    assert list(api.requests) == ["login"]


@pytest.mark.parametrize(
    ("response", "error"),
    [
        ({"code": "9999", "msg": "Boom"}, r"failure code 9999 \(Boom\)"),
        # the api does not always include a message
        ({"code": "9999"}, r"failure code 9999 \(\)"),
        ([], "Invalid authentication response"),
        ({"code": "0000", "data": []}, "Invalid login response"),
        ({"code": "0000", "data": {"uid": "user-id"}}, "Invalid login response"),
    ],
)
async def test_login_rejects_invalid_response(
    api: _FakeEcovacsApi, auth: Authenticator, response: Any, error: str
) -> None:
    api.responses["login"] = response

    with pytest.raises(AuthenticationError, match=error):
        await auth.authenticate()


async def test_login_rejects_invalid_auth_code_response(
    api: _FakeEcovacsApi, auth: Authenticator
) -> None:
    api.responses["getAuthCode"] = {"code": "0000", "data": []}

    with pytest.raises(AuthenticationError, match="Invalid auth code response"):
        await auth.authenticate()


async def test_request_device_verification_code(
    api: _FakeEcovacsApi, auth: Authenticator, private_key: rsa.RSAPrivateKey
) -> None:
    await auth.request_device_verification_code()

    assert api.requests["getConfig"][0].query["keys"] == _PUBLIC_KEY_CONFIG
    params = api.requests["sendEmailVerifyCode"][0].query
    assert _decrypt_parameter(private_key, params, "encryptEmail") == _ACCOUNT_ID
    assert params["verifyType"] == "EMAIL_VERIFY_DEVICE"
    assert params["supportChar"] == "N"
    assert params["isForce"] == "N"
    assert params["authAppkey"] == "1520391301804"
    assert params["authSign"]
    assert params["requestId"]
    assert params["authTimespan"]
    assert params["authTimeZone"] == "GMT-8"


async def test_public_key_is_only_requested_once(
    api: _FakeEcovacsApi, auth: Authenticator
) -> None:
    await auth.request_device_verification_code()
    await auth.request_device_verification_code()

    assert len(api.requests["getConfig"]) == 1
    assert len(api.requests["sendEmailVerifyCode"]) == 2


async def test_verify_device_completes_login_and_caches_credentials(
    api: _FakeEcovacsApi, auth: Authenticator, private_key: rsa.RSAPrivateKey
) -> None:
    await auth.request_device_verification_code()
    credentials = await auth.verify_device(" 123456 ")

    assert credentials.token == "portal-token"  # noqa: S105
    assert credentials.user_id == "user-id"
    assert credentials.expires_at > time.time()
    # the credentials are cached, therefore no login is performed
    assert await auth.authenticate() == credentials
    assert "login" not in api.requests

    params = api.requests["verifyDevice"][0].query
    assert _decrypt_parameter(private_key, params, "encryptAccount") == _ACCOUNT_ID
    assert params["verifyCode"] == "123456"
    assert params["model"] == "Pixel 7"
    assert params["system"] == "Android 14"
    assert params["backUpEmail"] == ""


async def test_verify_device_notifies_subscribers(auth: Authenticator) -> None:
    changed: asyncio.Queue[Credentials] = asyncio.Queue()
    auth.subscribe(changed.put)

    credentials = await auth.verify_device("123456")

    async with asyncio.timeout(0.1):
        assert await changed.get() == credentials


async def test_verify_device_rejects_invalid_code(
    api: _FakeEcovacsApi, auth: Authenticator
) -> None:
    api.responses["verifyDevice"] = {"code": "1012", "msg": "Wrong code", "data": None}

    with pytest.raises(InvalidVerificationCodeError):
        await auth.verify_device("123456")

    assert list(api.requests) == ["getConfig", "verifyDevice"]


@pytest.mark.parametrize("response_data", [[], {"uid": "user-id"}])
async def test_verify_device_rejects_invalid_response(
    api: _FakeEcovacsApi, auth: Authenticator, response_data: object
) -> None:
    api.responses["verifyDevice"] = {"code": "0000", "data": response_data}

    with pytest.raises(AuthenticationError, match="Invalid verifyDevice response"):
        await auth.verify_device("123456")


@pytest.mark.parametrize(
    ("response_data", "error"),
    [
        ({}, "Invalid public key configuration response"),
        ([], "public key configuration is missing"),
        ([_key_config(None)], "public key configuration is missing"),
        ([{"key": "OTHER", "value": "{}"}], "public key configuration is missing"),
        ([_key_config("not-json")], "Invalid Ecovacs public key"),
        ([_key_config('{"publicKey":123}')], "Invalid Ecovacs public key"),
        ([_key_config('{"publicKey":"bm90LWEta2V5"}')], "Invalid Ecovacs public key"),
    ],
)
async def test_request_device_verification_rejects_invalid_public_key(
    api: _FakeEcovacsApi, auth: Authenticator, response_data: object, error: str
) -> None:
    api.responses["getConfig"] = {"code": "0000", "data": response_data}

    with pytest.raises(AuthenticationError, match=error):
        await auth.request_device_verification_code()

    assert list(api.requests) == ["getConfig"]


async def test_request_device_verification_rejects_unsupported_public_key(
    api: _FakeEcovacsApi, auth: Authenticator
) -> None:
    public_key = ed25519.Ed25519PrivateKey.generate().public_key()
    api.responses["getConfig"]["data"] = [_key_config(_public_key_config(public_key))]

    with pytest.raises(
        AuthenticationError,
        match=r"Invalid Ecovacs public key: unsupported key algorithm 1\.3\.101\.112",
    ):
        await auth.request_device_verification_code()


async def test_request_device_verification_with_ec_public_key(
    api: _FakeEcovacsApi,
    auth: Authenticator,
) -> None:
    private_key = ec.generate_private_key(ec.SECP256R1())
    api.responses["getConfig"]["data"] = [
        _key_config(_public_key_config(private_key.public_key()))
    ]

    await auth.request_device_verification_code()

    params = api.requests["sendEmailVerifyCode"][0].query
    assert _decrypt_parameter(private_key, params, "encryptEmail") == _ACCOUNT_ID


async def test_request_device_verification_skips_invalid_duplicate_config(
    api: _FakeEcovacsApi, auth: Authenticator
) -> None:
    api.responses["getConfig"]["data"].insert(0, _key_config(None))

    await auth.request_device_verification_code()

    assert len(api.requests["sendEmailVerifyCode"]) == 1


async def test_authenticate_prefers_token_based_renewal(
    session: ClientSession, api: _FakeEcovacsApi
) -> None:
    """A seeded access token mints portal credentials without a password login."""
    authenticator = Authenticator(
        create_rest_config(
            session=session,
            device_id=_DEVICE_ID,
            alpha_2_country="US",
            override_rest_url=api.url,
        ),
        _ACCOUNT_ID,
        _PASSWORD_HASH,
        account_credentials=AccountCredentials(
            access_token="access-token",  # noqa: S106
            user_id="user-id",
        ),
    )
    try:
        credentials = await authenticator.authenticate()

        assert credentials.token == "portal-token"  # noqa: S105
        assert credentials.user_id == "user-id"
        assert "login" not in api.requests
        assert api.requests["getAuthCode"][0].query["accessToken"] == "access-token"
        assert api.requests["user.do"][0].json is not None
    finally:
        await authenticator.teardown()


async def test_authenticate_falls_back_to_password_login(
    rest_config: RestConfiguration,
) -> None:
    """An expired access token falls back to the password login."""
    with patch("deebot_client.authentication._AuthClient", spec_set=True) as api_client:
        login_with_account_mock: AsyncMock = api_client.return_value.login_with_account
        login_with_account_mock.side_effect = AuthenticationError("token expired")
        login_mock: AsyncMock = api_client.return_value.login
        login_mock.return_value = Credentials(
            "token", "user_id", int(time.time() + 123456789)
        )
        account = AccountCredentials(access_token="expired", user_id="user_id")  # noqa: S106
        authenticator = Authenticator(
            rest_config, "test", "test", account_credentials=account
        )

        assert (await authenticator.authenticate()) == login_mock.return_value
        login_with_account_mock.assert_awaited_once_with(account)
        login_mock.assert_awaited_once()


async def test_login_stores_and_notifies_account_credentials(
    auth: Authenticator,
) -> None:
    """A password login stores the account credentials and notifies subscribers."""
    changed: asyncio.Queue[AccountCredentials] = asyncio.Queue()
    auth.subscribe_account_credentials(changed.put)
    before = auth.account_credentials
    assert before is None

    await auth.authenticate()

    account = AccountCredentials(access_token="access-token", user_id="user-id")  # noqa: S106
    assert auth.account_credentials == account
    async with asyncio.timeout(0.1):
        assert await changed.get() == account


async def test_verify_device_stores_account_credentials(auth: Authenticator) -> None:
    """A device verification stores the account credentials for later renewals."""
    await auth.verify_device("123456")

    assert auth.account_credentials == AccountCredentials(
        access_token="access-token",  # noqa: S106
        user_id="user-id",
    )


async def test_teardown_lets_account_credentials_be_stored(auth: Authenticator) -> None:
    """Teardown right after a login must not cancel storing the account credentials.

    Losing them sends the next start back to the password login, which is the
    1013 loop this renewal exists to avoid.
    """
    stored: list[AccountCredentials] = []

    async def _store(account: AccountCredentials) -> None:
        await asyncio.sleep(0.01)
        stored.append(account)

    auth.subscribe_account_credentials(_store)

    await auth.authenticate()
    await auth.teardown()

    assert stored == [
        AccountCredentials(access_token="access-token", user_id="user-id")  # noqa: S106
    ]


@pytest.mark.parametrize("override", [None, "", "http://example.com"])
def test_self_hosted_requires_nonempty_override(
    session: ClientSession, override: str | None
) -> None:
    config = create_rest_config(
        session=session,
        device_id=_DEVICE_ID,
        alpha_2_country="US",
        override_rest_url=override,
    )
    assert config.self_hosted is bool(override)


async def test_password_login_uses_encrypted_login2(
    api: _FakeEcovacsApi,
    password_auth: Authenticator,
    private_key: rsa.RSAPrivateKey,
) -> None:
    credentials = await password_auth.authenticate()

    assert credentials.token == "portal-token"  # noqa: S105
    assert password_auth.account_credentials == AccountCredentials(
        access_token="access-token",  # noqa: S106
        user_id="user-id",
    )
    request = api.requests["login2"][0]
    assert request.path == (
        f"/v2/private/us/EN/{_DEVICE_ID}/global_e/3.16.1/google_play/1/user/login2"
    )
    assert _decrypt_parameter(private_key, request.query, "encryptAccount") == (
        _ACCOUNT_ID
    )
    assert _decrypt_parameter(private_key, request.query, "encryptPwd") == _PASSWORD
    assert "account" not in request.query
    assert "password" not in request.query
    assert "login" not in api.requests


async def _check_legacy_verification(auth: Authenticator, api: _FakeEcovacsApi) -> None:
    await auth.request_device_verification_code()
    request = api.requests["sendEmailVerifyCode"][0]
    assert request.query["verifyType"] == "EMAIL_VERIFY_DEVICE"
    await auth.verify_device(_EMAIL_CODE)
    assert api.requests["verifyDevice"][0].path.endswith("/user/verifyDevice")
    assert "loginByRiskVerify" not in api.requests


async def test_password_login_self_hosted_uses_login(
    session: ClientSession, api: _FakeEcovacsApi
) -> None:
    authenticator = Authenticator(
        create_rest_config(
            session=session,
            device_id=_DEVICE_ID,
            alpha_2_country="US",
            override_rest_url=api.url,
        ),
        _ACCOUNT_ID,
        _PASSWORD_HASH,
        password=_PASSWORD,
    )

    await authenticator.authenticate()
    await _check_legacy_verification(authenticator, api)
    await authenticator.teardown()

    assert api.requests["login"][0].query["password"] == _PASSWORD_HASH
    assert "login2" not in api.requests


@pytest.mark.parametrize("alpha_2_country", ["CN"])
async def test_password_login_china_uses_check_mobile_endpoint(
    api: _FakeEcovacsApi, password_auth: Authenticator
) -> None:
    await password_auth.authenticate()
    await _check_legacy_verification(password_auth, api)

    assert api.requests["loginCheckMobile"][0].query["password"] == _PASSWORD_HASH
    assert "login2" not in api.requests


@pytest.mark.parametrize("password", [None, ""])
async def test_cloud_login_selects_endpoint_by_password(
    api: _FakeEcovacsApi, cloud_config: RestConfiguration, password: str | None
) -> None:
    authenticator = Authenticator(
        cloud_config, _ACCOUNT_ID, _PASSWORD_HASH, password=password
    )
    await authenticator.authenticate()
    await authenticator.teardown()

    if password is None:
        assert list(api.requests) == ["login", "getAuthCode", "user.do"]
    else:
        assert list(api.requests) == ["getConfig", "login2", "getAuthCode", "user.do"]


@pytest.mark.parametrize("expired", [False, True])
async def test_password_login_tries_stored_account_first(
    api: _FakeEcovacsApi, cloud_config: RestConfiguration, expired: bool
) -> None:
    authenticator = Authenticator(
        cloud_config,
        _ACCOUNT_ID,
        _PASSWORD_HASH,
        password=_PASSWORD,
        account_credentials=AccountCredentials(
            access_token="stored-token",  # noqa: S106
            user_id="user-id",
        ),
    )
    if expired:
        api.responses["getAuthCode"] = {"code": "1005", "msg": "Token expired"}
        _require_risk_verification(api)
        with pytest.raises(DeviceVerificationRequiredError):
            await authenticator.authenticate()
        assert list(api.requests) == ["getAuthCode", "getConfig", "login2"]
    else:
        await authenticator.authenticate()
        assert list(api.requests) == ["getAuthCode", "user.do"]
    assert api.requests["getAuthCode"][0].query["accessToken"] == "stored-token"
    # A stored account alone is not evidence that a code was accepted.
    with pytest.raises(AuthenticationError):
        await authenticator.verify_device(_EMAIL_CODE)
    assert len(api.requests["getAuthCode"]) == 1
    await authenticator.teardown()


@pytest.mark.parametrize(
    ("result", "ticket", "error"),
    [
        ("PASSWORD_ERROR", None, InvalidAuthenticationError),
        ("MEDIUM_RISK", "ticket", InvalidAuthenticationError),
        ("HIGH_RISK", "risk-ticket", DeviceVerificationRequiredError),
        ("HIGH_RISK", None, InvalidAuthenticationError),
        ("HIGH_RISK", "", InvalidAuthenticationError),
        ("HIGH_RISK", 123, InvalidAuthenticationError),
        (None, None, AuthenticationError),
    ],
)
async def test_password_login_rejects_unsuccessful_results(
    api: _FakeEcovacsApi,
    password_auth: Authenticator,
    result: str | None,
    ticket: str | int | None,
    error: type[AuthenticationError],
    caplog: pytest.LogCaptureFixture,
) -> None:
    api.responses["login2"]["data"].update(loginResult=result, riskTicket=ticket)

    with pytest.raises(error) as exc:
        await password_auth.authenticate()

    assert exc.type is error
    if error is InvalidAuthenticationError:
        assert str(result) in str(exc.value)
        with pytest.raises(AuthenticationError):
            await password_auth.request_device_verification_code()
        assert list(api.requests) == ["getConfig", "login2"]
    assert any(
        record.levelname == "WARNING" and str(result) in record.getMessage()
        for record in caplog.records
    )
    assert "getAuthCode" not in api.requests


async def test_password_login_missing_result(
    api: _FakeEcovacsApi, password_auth: Authenticator
) -> None:
    del api.responses["login2"]["data"]["loginResult"]

    with pytest.raises(AuthenticationError) as exc:
        await password_auth.authenticate()

    assert exc.type is AuthenticationError
    assert "getAuthCode" not in api.requests


async def test_password_login_risk_verification_with_email_code(
    api: _FakeEcovacsApi,
    password_auth: Authenticator,
    private_key: rsa.RSAPrivateKey,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _require_risk_verification(api)

    with pytest.raises(DeviceVerificationRequiredError, match="NEW_DEVICE"):
        await password_auth.authenticate()

    await password_auth.request_device_verification_code()
    email = api.requests["sendEmailVerifyCode"][0]
    assert email.path.startswith("/v1/private/")
    assert email.query["verifyType"] == "EMAIL_LOGIN_RISK_CHECK"
    assert _decrypt_parameter(private_key, email.query, "encryptEmail") == _ACCOUNT_ID

    credentials = await password_auth.verify_device(" 123456 ")

    assert credentials.token == "portal-token"  # noqa: S105
    assert password_auth.account_credentials == AccountCredentials(
        access_token="access-token",  # noqa: S106
        user_id="user-id",
    )
    request = api.requests["loginByRiskVerify"][0]
    assert request.path == (
        f"/v2/private/us/EN/{_DEVICE_ID}/global_e/3.16.1/google_play/1/user/loginByRiskVerify"
    )
    assert request.query["riskTicket"] == "risk-ticket"
    assert request.query["verifyId"] == "verify-id"
    assert request.query["verifyCode"] == "123456"
    assert _decrypt_parameter(private_key, request.query, "encryptEmail") == (
        _ACCOUNT_ID
    )
    assert "verifyDevice" not in api.requests
    for secret in (_PASSWORD, "risk-ticket", "123456"):
        assert secret not in caplog.text


async def test_password_verification_without_ticket_sends_nothing(
    api: _FakeEcovacsApi, password_auth: Authenticator
) -> None:
    with pytest.raises(AuthenticationError):
        await password_auth.request_device_verification_code()
    with pytest.raises(AuthenticationError):
        await password_auth.verify_device("123456")

    assert not api.requests


async def test_password_verification_without_verify_id_sends_nothing(
    api: _FakeEcovacsApi, password_auth: Authenticator
) -> None:
    _require_risk_verification(api)
    with pytest.raises(DeviceVerificationRequiredError):
        await password_auth.authenticate()

    with pytest.raises(AuthenticationError):
        await password_auth.verify_device("123456")

    assert list(api.requests) == ["getConfig", "login2"]


@pytest.mark.parametrize(
    "response",
    [
        {"code": "0000", "data": {}},
        {"code": "0000", "data": None},
        {"code": "0000", "data": {"verifyId": None}},
        {"code": "0000", "data": {"verifyId": ""}},
        {"code": "0000", "data": {"verifyId": 123}},
        {"code": "9999", "msg": "Failed"},
    ],
)
async def test_failed_code_request_keeps_previous_verify_id(
    api: _FakeEcovacsApi, risk_auth: Authenticator, response: dict[str, Any]
) -> None:
    api.responses["sendEmailVerifyCode"] = response
    with pytest.raises(AuthenticationError):
        await risk_auth.request_device_verification_code()
    await risk_auth.verify_device("123456")

    assert len(api.requests["sendEmailVerifyCode"]) == 2
    assert api.requests["loginByRiskVerify"][0].query["verifyId"] == "verify-id"


async def test_new_code_replaces_verify_id(
    api: _FakeEcovacsApi, risk_auth: Authenticator
) -> None:
    api.responses["sendEmailVerifyCode"]["data"]["verifyId"] = "new-id"
    await risk_auth.request_device_verification_code()
    await risk_auth.verify_device("123456")

    assert api.requests["loginByRiskVerify"][0].query["verifyId"] == "new-id"


async def test_code_request_waits_for_login(
    api: _FakeEcovacsApi, password_auth: Authenticator
) -> None:
    _require_risk_verification(api)
    login, request = await asyncio.gather(
        password_auth.authenticate(),
        password_auth.request_device_verification_code(),
        return_exceptions=True,
    )

    assert isinstance(login, DeviceVerificationRequiredError)
    assert request is None
    assert list(api.requests) == ["getConfig", "login2", "sendEmailVerifyCode"]
    assert api.requests["sendEmailVerifyCode"][0].query["verifyType"] == (
        "EMAIL_LOGIN_RISK_CHECK"
    )


async def test_legacy_code_request_ignores_missing_verify_id(
    api: _FakeEcovacsApi, auth: Authenticator
) -> None:
    api.responses["sendEmailVerifyCode"]["data"] = None
    await auth.request_device_verification_code()

    assert api.requests["sendEmailVerifyCode"][0].query["verifyType"] == (
        "EMAIL_VERIFY_DEVICE"
    )


def _truncated_response(_: web.Request) -> web.Response:
    """Close the connection before the advertised body has arrived."""
    response = web.Response(body=b"{", headers={"Content-Length": "5"})
    response.force_close()
    return response


@pytest.mark.parametrize(
    ("response", "error"),
    [
        ({"code": "1012", "msg": "Wrong code"}, InvalidVerificationCodeError),
        ({"code": "9999", "msg": "Rejected"}, AuthenticationError),
        (
            {"code": "0000", "data": {"uid": None, "accessToken": "token"}},
            AuthenticationError,
        ),
        (
            {
                "code": "0000",
                "data": {"uid": "id", "accessToken": "token", "loginResult": "FAIL"},
            },
            AuthenticationError,
        ),
        (_truncated_response, ClientPayloadError),
    ],
)
async def test_risk_verification_keeps_ticket_after_failure(
    api: _FakeEcovacsApi,
    risk_auth: Authenticator,
    response: Any,
    error: type[Exception],
) -> None:
    success = api.responses["loginByRiskVerify"]
    api.responses["loginByRiskVerify"] = response
    with pytest.raises(error) as exc:
        await risk_auth.verify_device("000000")
    assert exc.type is error
    assert risk_auth.account_credentials is None
    assert "getAuthCode" not in api.requests

    api.responses["loginByRiskVerify"] = success
    await risk_auth.verify_device("123456")

    assert len(api.requests["login2"]) == len(api.requests["sendEmailVerifyCode"]) == 1
    assert len(api.requests["loginByRiskVerify"]) == 2
    for request in api.requests["loginByRiskVerify"]:
        assert request.query["riskTicket"] == "risk-ticket"
        assert request.query["verifyId"] == "verify-id"
    assert "verifyDevice" not in api.requests


@pytest.mark.parametrize("endpoint", ["getAuthCode", "user.do"])
async def test_accepted_code_retries_only_account_login(
    api: _FakeEcovacsApi, risk_auth: Authenticator, endpoint: str
) -> None:
    success = api.responses[endpoint]
    api.responses[endpoint] = (
        {"code": "9999"}
        if endpoint == "getAuthCode"
        else {"result": "fail", "error": "failed", "errno": 1}
    )
    with pytest.raises(AuthenticationError):
        await risk_auth.verify_device("123456")
    assert risk_auth.account_credentials == AccountCredentials(
        access_token="access-token",  # noqa: S106
        user_id="user-id",
    )
    with pytest.raises(AuthenticationError):
        await risk_auth.request_device_verification_code()

    api.responses[endpoint] = success
    credentials = await risk_auth.verify_device("123456")
    assert await risk_auth.authenticate() == credentials
    with pytest.raises(AuthenticationError):
        await risk_auth.verify_device("123456")

    assert len(api.requests["login2"]) == len(api.requests["sendEmailVerifyCode"]) == 1
    assert len(api.requests["loginByRiskVerify"]) == 1
    assert len(api.requests["getAuthCode"]) == 2
    assert len(api.requests["user.do"]) == (2 if endpoint == "user.do" else 1)
    assert "verifyDevice" not in api.requests


@pytest.mark.parametrize("force", [False, True])
async def test_accepted_code_allows_new_login2_after_account_rejection(
    api: _FakeEcovacsApi, risk_auth: Authenticator, force: bool
) -> None:
    success = api.responses["getAuthCode"]
    api.responses["getAuthCode"] = {"code": "1005"}
    with pytest.raises(AuthenticationError):
        await risk_auth.verify_device(_EMAIL_CODE)

    api.responses["login2"]["data"]["riskTicket"] = "new-ticket"
    with pytest.raises(DeviceVerificationRequiredError):
        await risk_auth.authenticate(force=force)
    assert len(api.requests["getAuthCode"]) == len(api.requests["login2"]) == 2

    api.responses["getAuthCode"] = success
    await risk_auth.request_device_verification_code()
    await risk_auth.verify_device("123456")

    assert len(api.requests["sendEmailVerifyCode"]) == 2
    assert len(api.requests["loginByRiskVerify"]) == 2
    assert api.requests["loginByRiskVerify"][1].query["riskTicket"] == "new-ticket"
    assert len(api.requests["getAuthCode"]) == 3


@pytest.mark.parametrize(
    ("code", "new_ticket"), [("0000", None), ("0000", "second-ticket"), ("1013", None)]
)
async def test_new_login2_drops_previous_ticket_and_verify_id(
    api: _FakeEcovacsApi, risk_auth: Authenticator, code: str, new_ticket: str | None
) -> None:
    api.responses["login2"]["code"] = code
    api.responses["login2"]["data"]["riskTicket"] = new_ticket
    with pytest.raises(AuthenticationError):
        await risk_auth.authenticate(force=True)
    with pytest.raises(AuthenticationError):
        await risk_auth.verify_device("123456")
    if new_ticket is None:
        with pytest.raises(AuthenticationError):
            await risk_auth.request_device_verification_code()

    assert len(api.requests["login2"]) == 2
    assert len(api.requests["sendEmailVerifyCode"]) == 1
    assert "loginByRiskVerify" not in api.requests
    assert "verifyDevice" not in api.requests


@pytest.mark.parametrize(
    ("endpoint", "alpha_2_country"),
    [
        ("login", "US"),
        ("loginCheckMobile", "CN"),
        ("verifyDevice", "US"),
        ("login2", "US"),
        ("loginByRiskVerify", "US"),
    ],
)
@pytest.mark.parametrize("field", ["uid", "accessToken"])
@pytest.mark.parametrize("value", [None, "", "missing"])
async def test_invalid_account_credentials_are_never_stored(
    api: _FakeEcovacsApi,
    endpoint_auth: Authenticator,
    endpoint: str,
    field: str,
    value: str | None,
) -> None:
    changed = AsyncMock()
    endpoint_auth.subscribe_account_credentials(changed)
    data = api.responses[endpoint]["data"]
    if value == "missing":
        del data[field]
    else:
        data[field] = value

    with pytest.raises(AuthenticationError) as exc:
        await _login(endpoint_auth, endpoint)

    assert exc.type is AuthenticationError
    assert len(api.requests[endpoint]) == 1
    assert endpoint_auth.account_credentials is None
    changed.assert_not_called()
    assert "getAuthCode" not in api.requests


@pytest.mark.parametrize("result", [None, "missing"])
async def test_risk_verification_accepts_numeric_credentials_without_result(
    api: _FakeEcovacsApi, risk_auth: Authenticator, result: str | None
) -> None:
    data: dict[str, Any] = {"uid": 0, "accessToken": 123}
    if result is None:
        data["loginResult"] = result
    api.responses["loginByRiskVerify"]["data"] = data

    await risk_auth.verify_device("123456")

    assert risk_auth.account_credentials == AccountCredentials(
        access_token="123",  # noqa: S106
        user_id="0",
    )


@pytest.mark.parametrize(
    "endpoint", ["login", "login2", "verifyDevice", "loginByRiskVerify", "getAuthCode"]
)
@pytest.mark.parametrize(("status", "requests"), [(500, 1), (0, 10)])
async def test_auth_http_errors_hide_query(
    api: _FakeEcovacsApi,
    endpoint_auth: Authenticator,
    endpoint: str,
    status: int,
    requests: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def failure(request: web.Request) -> web.Response:
        if status:
            return web.Response(status=status, reason="Authentication unavailable")
        # TooManyRedirects includes the original request in its history.
        return web.Response(status=302, headers={hdrs.LOCATION: request.path_qs})

    api.responses[endpoint] = failure
    with pytest.raises(ClientResponseError) as exc:
        await _login(endpoint_auth, endpoint)

    assert len(api.requests[endpoint]) == requests
    error = exc.value
    formatted = "".join(traceback.format_exception(error))
    secrets = (_PASSWORD, _PASSWORD_HASH, "risk-ticket", _EMAIL_CODE, "access-token")
    for secret in secrets:
        assert secret not in formatted
        assert secret not in caplog.text
        assert secret not in repr(error)
    assert error.status == status
    if status:
        assert error.message == "Authentication unavailable"
    assert error.history == ()
    assert not error.request_info.url.query
    assert not error.request_info.real_url.query


def _redirect(request: web.Request, target: str) -> web.Response:
    location = f"{target}?{request.rel_url.raw_query_string}"
    return web.Response(status=302, headers={hdrs.LOCATION: location})


@pytest.mark.parametrize(("target", "error"), _REDIRECT_ERRORS)
async def test_verification_redirect_hides_query(
    api: _FakeEcovacsApi,
    risk_auth: Authenticator,
    target: str,
    error: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    api.responses["loginByRiskVerify"] = lambda request: _redirect(request, target)
    with pytest.raises(ClientError) as exc:
        await risk_auth.verify_device(_EMAIL_CODE)

    assert len(api.requests["loginByRiskVerify"]) == 1
    formatted = "".join(traceback.format_exception(exc.value))
    for secret in ("risk-ticket", _EMAIL_CODE):
        assert secret not in formatted
        assert secret not in caplog.text
    assert exc.type is ClientError
    assert str(exc.value) == error


async def test_connection_timeout_hides_query(
    session: ClientSession, auth: Authenticator
) -> None:
    timeout = ConnectionTimeoutError("Connection timeout to /login?password=secret")
    with (
        patch.object(session, "get", side_effect=timeout),
        pytest.raises(ClientError) as exc,
    ):
        await auth.authenticate()
    assert exc.type is ClientError
    assert str(exc.value) == "ConnectionTimeoutError"
    assert "password=secret" not in "".join(traceback.format_exception(exc.value))


@pytest.mark.parametrize(
    ("target", "error"), [(None, "ClientResponseError"), *_REDIRECT_ERRORS]
)
async def test_refresh_http_error_does_not_log_access_token(
    api: _FakeEcovacsApi,
    auth: Authenticator,
    target: str | None,
    error: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Schedule an immediate refresh, then fail its getAuthCode.
    api.responses["user.do"]["last"] = 0
    await auth.authenticate()
    if target is None:
        api.responses["getAuthCode"] = lambda _: web.Response(status=500)
    else:
        api.responses["getAuthCode"] = lambda request: _redirect(request, target)

    await asyncio.sleep(0)  # let the refresh timer fire
    await block_till_done(auth._tasks)

    assert len(api.requests["login"]) == 1
    assert len(api.requests["getAuthCode"]) == 2
    assert len(api.requests["user.do"]) == 1
    assert error in caplog.text
    assert "access-token" not in caplog.text


async def test_verification_error_does_not_expose_secrets(
    api: _FakeEcovacsApi, risk_auth: Authenticator, caplog: pytest.LogCaptureFixture
) -> None:
    api.responses["loginByRiskVerify"] = {
        "code": "9999",
        "msg": "Verification rejected",
        "data": {"riskTicket": "risk-ticket"},
    }
    with pytest.raises(AuthenticationError, match="Verification rejected") as exc:
        await risk_auth.verify_device(_EMAIL_CODE)

    assert len(api.requests["login2"]) == len(api.requests["sendEmailVerifyCode"]) == 1
    assert len(api.requests["loginByRiskVerify"]) == 1
    assert any(
        record.levelname == "ERROR" and "Verification rejected" in record.getMessage()
        for record in caplog.records
    )
    assert "'riskTicket': '[REMOVED]'" in caplog.text
    formatted = "".join(traceback.format_exception(exc.value))
    for secret in (_PASSWORD, "risk-ticket", _EMAIL_CODE):
        assert secret not in caplog.text
        assert secret not in formatted


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (
            {"code": "0000", "data": {"loginResult": "PASSWORD_ERROR"}},
            InvalidAuthenticationError,
        ),
        ({"code": "1005", "msg": "Wrong password"}, InvalidAuthenticationError),
        ({"code": "1013", "msg": "Verify device"}, DeviceVerificationRequiredError),
    ],
)
async def test_login2_rejection_blocks_password_until_forced(
    api: _FakeEcovacsApi,
    password_auth: Authenticator,
    response: dict[str, Any],
    error: type[AuthenticationError],
) -> None:
    api.responses["login2"] = response
    client = ApiClient(password_auth)
    with pytest.raises(error) as first:
        await client.get_devices()
    with pytest.raises(error) as repeated:
        await password_auth.authenticate()
    with pytest.raises(error):
        await client.get_devices()

    assert repeated.value.args == first.value.args
    assert len(api.requests["getConfig"]) == len(api.requests["login2"]) == 1
    assert "getAuthCode" not in api.requests

    _require_risk_verification(api)
    with pytest.raises(DeviceVerificationRequiredError):
        await password_auth.authenticate(force=True)
    assert len(api.requests["login2"]) == 2


async def test_get_devices_preserves_first_ticket_until_verified(
    api: _FakeEcovacsApi, password_auth: Authenticator
) -> None:
    _require_risk_verification(api)
    client = ApiClient(password_auth)
    with pytest.raises(DeviceVerificationRequiredError):
        await client.get_devices()
    await password_auth.request_device_verification_code()
    api.responses["login2"]["data"]["riskTicket"] = "second-ticket"
    with pytest.raises(DeviceVerificationRequiredError):
        await client.get_devices()
    with pytest.raises(DeviceVerificationRequiredError):
        await password_auth.authenticate()

    credentials = await password_auth.verify_device(_EMAIL_CODE)

    assert len(api.requests["login2"]) == len(api.requests["sendEmailVerifyCode"]) == 1
    assert len(api.requests["loginByRiskVerify"]) == 1
    assert api.requests["loginByRiskVerify"][0].query["riskTicket"] == "risk-ticket"
    assert len(api.requests["getAuthCode"]) == len(api.requests["user.do"]) == 1

    # A successful verification allows password fallback again on expiry.
    api.responses["getAuthCode"] = {"code": "1005"}
    with (
        patch("time.time", return_value=credentials.expires_at + 1),
        pytest.raises(DeviceVerificationRequiredError),
    ):
        await password_auth.authenticate()
    assert len(api.requests["getAuthCode"]) == len(api.requests["login2"]) == 2


async def test_login2_rejection_allows_renewal_and_clears_on_success(
    api: _FakeEcovacsApi, password_auth: Authenticator
) -> None:
    credentials = await password_auth.authenticate()
    success = api.responses["getAuthCode"]
    api.responses["getAuthCode"] = {"code": "1005"}
    _require_risk_verification(api)

    with patch("time.time", return_value=credentials.expires_at + 1):
        for _ in range(3):
            with pytest.raises(DeviceVerificationRequiredError):
                await password_auth.authenticate()
        assert len(api.requests["getAuthCode"]) == 4
        assert len(api.requests["login2"]) == 2

        api.responses["getAuthCode"] = success
        renewed = await password_auth.authenticate()
        assert len(api.requests["getAuthCode"]) == 5
        assert len(api.requests["login2"]) == 2

    api.responses["getAuthCode"] = {"code": "1005"}
    with (
        patch("time.time", return_value=renewed.expires_at + 1),
        pytest.raises(DeviceVerificationRequiredError),
    ):
        await password_auth.authenticate()

    assert len(api.requests["getAuthCode"]) == 6
    assert len(api.requests["login2"]) == 3


async def test_transient_login2_error_allows_retry(
    api: _FakeEcovacsApi, password_auth: Authenticator
) -> None:
    api.responses["login2"]["data"]["loginResult"] = None
    with pytest.raises(AuthenticationError):
        await password_auth.authenticate()
    api.responses["login2"]["data"]["loginResult"] = "SUCCESS"
    await password_auth.authenticate()

    assert len(api.requests["login2"]) == 2
    assert len(api.requests["getAuthCode"]) == len(api.requests["user.do"]) == 1


async def test_legacy_rejection_allows_retry(
    api: _FakeEcovacsApi, auth: Authenticator
) -> None:
    api.responses["login"] = {"code": "1013"}
    for _ in range(2):
        with pytest.raises(DeviceVerificationRequiredError):
            await auth.authenticate()
    assert len(api.requests["login"]) == 2
