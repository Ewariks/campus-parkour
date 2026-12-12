"""Async Shimmer Shop points client.

Create and reuse an ``httpx.AsyncClient`` in the caller's application lifespan,
then pass it to ``add_points``. Required settings:
SHIMMER_OPENAPI_BASE_URL, SHIMMER_OPENAPI_APP_ID,
SHIMMER_OPENAPI_API_KEY, SHIMMER_OPENAPI_SERVER_NAME.
"""

import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import uuid
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

import httpx

_POINT_GRANT_PATH = "/api/open/v1/point/grant"
_USER_BASIC_GET_PATH = "/api/open/v1/user/basic/get"
_BIZ_TYPES = {"external.reward", "external.adjustment", "campaign.reward"}


class ShimmerShopError(Exception):
    """Shimmer Shop request or business failure with response details."""

    def __init__(
        self,
        *,
        http_status: int | None,
        code: int | str | None,
        message: str,
        request_id: str | None,
    ) -> None:
        self.http_status = http_status
        self.code = code
        self.message = message
        self.request_id = request_id
        super().__init__(message)


def build_idempotency_key(
    app_id: str,
    user_id: str,
    biz_type: str,
    biz_id: str,
) -> str:
    """Build the same globally unique key for every retry of one business event."""
    values = (app_id, user_id, biz_type, biz_id)
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError("app_id, user_id, biz_type, and biz_id must be non-empty strings")
    if not isinstance(biz_type, str) or biz_type not in _BIZ_TYPES:
        raise ValueError("unsupported biz_type")
    canonical = json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _setting(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _signed_headers(
    *,
    path: str,
    body: bytes,
    platform_token: str,
    idempotency_key: str,
    request_id: str,
    app_id: str,
    api_key: str,
    server_name: str,
) -> dict[str, str]:
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", app_id):
        raise RuntimeError("SHIMMER_OPENAPI_APP_ID has an invalid format")
    if not server_name or "\r" in server_name or "\n" in server_name:
        raise RuntimeError("SHIMMER_OPENAPI_SERVER_NAME has an invalid format")

    amz_date = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    date_scope = amz_date[:8]
    nonce = secrets.token_urlsafe(24)
    canonical_request = "\n".join(
        (
            "POST",
            path,
            hashlib.sha256(b"").hexdigest(),
            hashlib.sha256(body).hexdigest(),
            amz_date,
            nonce,
            app_id,
            server_name,
        )
    )
    scope = f"{date_scope}/shimmer/openapi/aws4_request"
    string_to_sign = "\n".join(
        (
            "AWS4-HMAC-SHA256",
            amz_date,
            scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        )
    )
    api_key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    signature = hmac.new(
        ("AWS4" + api_key_hash).encode("utf-8"),
        string_to_sign.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    headers = {
        "Authorization": (
            "AWS4-HMAC-SHA256 "
            f"Credential={app_id}/{date_scope}/shimmer/openapi/aws4_request, "
            f"SignedHeaders=host;x-amz-date;x-amz-nonce, Signature={signature}"
        ),
        "X-Amz-Date": amz_date,
        "X-Amz-Nonce": nonce,
        "X-OpenAPI-Server-Name": server_name,
        "X-Platform-Access-Token": platform_token,
        "X-Request-Id": request_id,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if idempotency_key:
        headers["X-Idempotency-Key"] = idempotency_key
    return headers


def _base_url() -> str:
    base_url = _setting("SHIMMER_OPENAPI_BASE_URL").rstrip("/")
    try:
        parsed_url = urlsplit(base_url)
        hostname = parsed_url.hostname
        _ = parsed_url.port
    except ValueError as error:
        raise RuntimeError("SHIMMER_OPENAPI_BASE_URL is invalid") from error
    is_loopback = hostname == "localhost"
    if hostname:
        try:
            is_loopback = is_loopback or ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            pass
    allow_local_http = os.getenv("SHIMMER_OPENAPI_ALLOW_INSECURE_LOCAL_HTTP", "").lower() in {
        "1",
        "true",
        "yes",
    }
    valid_scheme = parsed_url.scheme == "https" or (
        parsed_url.scheme == "http" and is_loopback and allow_local_http
    )
    if (
        not valid_scheme
        or not parsed_url.netloc
        or not hostname
        or parsed_url.path not in ("", "/")
        or parsed_url.username is not None
        or parsed_url.password is not None
        or parsed_url.query
        or parsed_url.fragment
    ):
        raise RuntimeError(
            "SHIMMER_OPENAPI_BASE_URL must be an HTTPS origin; HTTP is only allowed for "
            "localhost/loopback when SHIMMER_OPENAPI_ALLOW_INSECURE_LOCAL_HTTP=true"
        )
    return base_url


async def resolve_platform_user_id(
    platform_access_token: str,
    *,
    client: httpx.AsyncClient,
) -> str:
    """Preserve the platform ID as an opaque string."""
    if not isinstance(platform_access_token, str) or not platform_access_token.strip():
        raise ValueError("platform_access_token must be a non-empty string")
    platform_token = platform_access_token.strip()
    if platform_token.lower().startswith("bearer "):
        platform_token = platform_token[7:].strip()
    if not platform_token or "\r" in platform_token or "\n" in platform_token:
        raise ValueError("platform_access_token is invalid")

    base_url = _base_url()
    app_id = _setting("SHIMMER_OPENAPI_APP_ID")
    api_key = _setting("SHIMMER_OPENAPI_API_KEY")
    server_name = _setting("SHIMMER_OPENAPI_SERVER_NAME")
    request_id = "req_" + uuid.uuid4().hex
    body = b""
    headers = _signed_headers(
        path=_USER_BASIC_GET_PATH,
        body=body,
        platform_token=platform_token,
        idempotency_key="",
        request_id=request_id,
        app_id=app_id,
        api_key=api_key,
        server_name=server_name,
    )
    try:
        response = await client.post(
            base_url + _USER_BASIC_GET_PATH,
            content=body,
            headers=headers,
            timeout=10.0,
        )
    except httpx.HTTPError as error:
        raise ShimmerShopError(
            http_status=None,
            code=None,
            message=f"Shimmer Shop token validation failed: {type(error).__name__}",
            request_id=request_id,
        ) from error

    response_request_id = response.headers.get("X-Request-Id", request_id)
    try:
        result = response.json()
    except (ValueError, UnicodeDecodeError) as error:
        raise ShimmerShopError(
            http_status=response.status_code,
            code=None,
            message="Shimmer Shop returned an invalid JSON response",
            request_id=response_request_id,
        ) from error

    if not isinstance(result, dict):
        raise ShimmerShopError(
            http_status=response.status_code,
            code=None,
            message="Shimmer Shop returned an invalid user response",
            request_id=response_request_id,
        )
    response_request_id = result.get("request_id") or response_request_id
    code = result.get("code")
    message = result.get("message")
    if response.status_code != 200 or type(code) is not int or code != 0:
        raise ShimmerShopError(
            http_status=response.status_code,
            code=code if (type(code) is int or isinstance(code, str)) else None,
            message=message if isinstance(message, str) else "Shimmer Shop rejected the platform token",
            request_id=response_request_id,
        )
    data = result.get("data")
    user = data.get("user") if isinstance(data, dict) else None
    user_id = user.get("user_id") if isinstance(user, dict) else None
    if type(user_id) is int and user_id >= 0:
        return str(user_id)
    if not isinstance(user_id, str) or not user_id.strip() or "\x00" in user_id:
        raise ShimmerShopError(
            http_status=response.status_code,
            code=code,
            message="Invalid Shimmer user_id",
            request_id=response_request_id,
        )
    return user_id


async def add_points(
    platform_access_token: str,
    points: int,
    biz_id: str,
    idempotency_key: str,
    *,
    client: httpx.AsyncClient,
    biz_type: str = "external.reward",
    remark: str | None = None,
) -> dict[str, Any]:
    """Grant points and return the Shimmer transaction object.

    ``client`` is supplied by the caller so its connection pool can be reused.
    """
    if not isinstance(platform_access_token, str) or not platform_access_token.strip():
        raise ValueError("platform_access_token must be a non-empty string")
    if isinstance(points, bool) or not isinstance(points, int) or not 0 < points <= 2**63 - 1:
        raise ValueError("points must be a positive int64")
    if not isinstance(biz_id, str) or not 1 <= len(biz_id) <= 128:
        raise ValueError("biz_id must contain between 1 and 128 characters")
    if not isinstance(idempotency_key, str) or not 8 <= len(idempotency_key) <= 128:
        raise ValueError("idempotency_key must contain between 8 and 128 characters")
    if not isinstance(biz_type, str) or biz_type not in _BIZ_TYPES:
        raise ValueError("unsupported biz_type")
    if remark is not None and (not isinstance(remark, str) or len(remark) > 256):
        raise ValueError("remark must not exceed 256 characters")
    if biz_type == "external.adjustment" and not remark:
        raise ValueError("remark is required for external.adjustment")

    platform_token = platform_access_token.strip()
    if platform_token.lower().startswith("bearer "):
        platform_token = platform_token[7:].strip()
    if not platform_token or "\r" in platform_token or "\n" in platform_token:
        raise ValueError("platform_access_token is invalid")

    base_url = _base_url()
    app_id = _setting("SHIMMER_OPENAPI_APP_ID")
    api_key = _setting("SHIMMER_OPENAPI_API_KEY")
    server_name = _setting("SHIMMER_OPENAPI_SERVER_NAME")
    request_id = "req_" + uuid.uuid4().hex
    body_data: dict[str, Any] = {
        "points": points,
        "biz_type": biz_type,
        "biz_id": biz_id,
    }
    if remark is not None:
        body_data["remark"] = remark
    body = json.dumps(body_data, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    headers = _signed_headers(
        path=_POINT_GRANT_PATH,
        body=body,
        platform_token=platform_token,
        idempotency_key=idempotency_key,
        request_id=request_id,
        app_id=app_id,
        api_key=api_key,
        server_name=server_name,
    )

    try:
        response = await client.post(
            base_url + _POINT_GRANT_PATH,
            content=body,
            headers=headers,
            timeout=10.0,
        )
    except httpx.HTTPError as error:
        raise ShimmerShopError(
            http_status=None,
            code=None,
            message=f"Shimmer Shop request failed: {type(error).__name__}",
            request_id=request_id,
        ) from error

    response_request_id = response.headers.get("X-Request-Id", request_id)
    try:
        result = response.json()
    except (ValueError, UnicodeDecodeError) as error:
        raise ShimmerShopError(
            http_status=response.status_code,
            code=None,
            message="Shimmer Shop returned an invalid JSON response",
            request_id=response_request_id,
        ) from error

    if isinstance(result, dict):
        response_request_id = result.get("request_id") or response_request_id
        code = result.get("code")
        message = result.get("message")
        message = message if isinstance(message, str) else ""
    else:
        code = None
        message = ""

    if response.status_code != 200 or type(code) is not int or code != 0:
        raise ShimmerShopError(
            http_status=response.status_code,
            code=code if (type(code) is int or isinstance(code, str)) else None,
            message=message or f"Shimmer Shop request failed with HTTP {response.status_code}",
            request_id=response_request_id,
        )

    data = result.get("data")
    transaction = data.get("transaction") if isinstance(data, dict) else None
    if not isinstance(transaction, dict):
        raise ShimmerShopError(
            http_status=response.status_code,
            code=code,
            message="Shimmer Shop response did not contain a transaction",
            request_id=response_request_id,
        )
    return transaction
