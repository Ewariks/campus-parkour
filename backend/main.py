"""FastAPI game backend backed by PostgreSQL."""

import logging
import os
import secrets
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Annotated, Any

import httpx
from fastapi import FastAPI, Header, HTTPException, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    Numeric,
    String,
    UniqueConstraint,
    func,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from starlette.types import ASGIApp

from shimmer_shop_points import (
    ShimmerShopError,
    add_points,
    resolve_platform_user_id,
)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    userid: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    platform_user_id: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    enabled_skins: Mapped[list[int]] = mapped_column(
        ARRAY(Integer),
        nullable=False,
        default=list,
        server_default=text("'{}'"),
    )
    coins: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
        default=0,
        server_default=text("0"),
    )
    processing: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
        default=0,
        server_default=text("0"),
    )
    task_status: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )


class PointRedemption(Base):
    __tablename__ = "transactions"
    __table_args__ = (
        UniqueConstraint("idempotency_key", name="uq_transactions_idempotency_key"),
        UniqueConstraint(
            "userid",
            "client_request_key",
            name="uq_transactions_user_request_key",
        ),
        CheckConstraint("coins > 0", name="ck_transactions_coins_positive"),
        CheckConstraint("points > 0", name="ck_transactions_points_positive"),
        CheckConstraint(
            "status IN ('processing', 'pending', 'completed', 'failed')",
            name="ck_transactions_status",
        ),
    )

    transaction_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    userid: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("users.userid", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    idempotency_key: Mapped[Decimal] = mapped_column(
        Numeric(39, 0),
        nullable=False,
    )
    client_request_key: Mapped[str] = mapped_column(String(128), nullable=False)
    time: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
    coins: Mapped[int] = mapped_column(BigInteger, nullable=False)
    points: Mapped[int] = mapped_column(BigInteger, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    processing_started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    shimmer_transaction: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB,
        nullable=True,
    )
    error_message: Mapped[str | None] = mapped_column(String(512), nullable=True)


class RedemptionAttempt(Base):
    """The highest version owns the order. All writers lock its parent first."""

    __tablename__ = "redemption_attempts"

    transaction_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("transactions.transaction_id"), primary_key=True
    )
    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    outcome: Mapped[str] = mapped_column(String(24))
    request_id: Mapped[str | None] = mapped_column(String)
    error_message: Mapped[str | None] = mapped_column(String(512))
    late_transaction: Mapped[dict[str, Any] | None] = mapped_column(JSONB)


class CoinGrant(Base):
    __tablename__ = "coin_grants"

    userid: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("users.userid", ondelete="RESTRICT"),
        primary_key=True,
    )
    request_key: Mapped[str] = mapped_column(String(128), primary_key=True)
    amount: Mapped[int] = mapped_column(BigInteger, nullable=False)
    balance_after: Mapped[int] = mapped_column(BigInteger, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )


class TaskUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: int = Field(strict=True, ge=0, description="任务编号", examples=[1])
    status: int = Field(strict=True, ge=0, description="新的任务进度", examples=[50])


class SkinEnable(BaseModel):
    model_config = ConfigDict(extra="forbid")

    skin_id: int = Field(strict=True, ge=0, le=2**31 - 1, description="皮肤编号", examples=[3])


class CoinAddition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    amount: int = Field(strict=True, ge=0, le=2**63 - 1, description="增加的金币数", examples=[200])


class Redemption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    points: int = Field(strict=True, gt=0, le=2**63 - 1, description="兑换的积分数", examples=[1])


def _database_url() -> str:
    value = os.getenv("DATABASE_URL", "").strip()
    if not value:
        raise RuntimeError("DATABASE_URL is required")
    if value.startswith("postgres://"):
        return "postgresql+asyncpg://" + value[len("postgres://") :]
    if value.startswith("postgresql://"):
        return "postgresql+asyncpg://" + value[len("postgresql://") :]
    if not value.startswith("postgresql+asyncpg://"):
        raise RuntimeError("DATABASE_URL must use PostgreSQL")
    return value


@asynccontextmanager
async def lifespan(application: FastAPI):
    engine = create_async_engine(_database_url(), pool_pre_ping=True)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    application.state.db_engine = engine
    application.state.db_session_factory = session_factory
    application.state.shimmer_http_client = httpx.AsyncClient(timeout=10.0)
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        yield
    finally:
        await application.state.shimmer_http_client.aclose()
        await engine.dispose()


common_responses: dict[int | str, dict[str, Any]] = {
    401: {"description": "缺少平台令牌或令牌失效"},
    404: {"description": "玩家尚未建档，请先调用 GET /userinfo"},
    502: {"description": "商城请求失败，请检查 detail 中的上游错误"},
    503: {"description": "服务配置异常或暂时不可用"},
}

app = FastAPI(
    title="校园跑酷 · 游戏后端",
    lifespan=lifespan,
    description=(
        "点击 **Authorize** 输入平台令牌，再展开 **GET /userinfo**，"
        "点击 **Try it out → Execute** 完成首次建档。\n\n"
        "**请使用测试账号和测试商城。** 写入操作会修改玩家数据，兑换会实际发放积分。"
    ),
    swagger_ui_parameters={"filter": True, "displayRequestDuration": True, "docExpansion": "list"},
    responses=common_responses,
)
PlatformToken = Annotated[str | None, Security(APIKeyHeader(
    name="X-Platform-Access-Token", scheme_name="PlatformToken", auto_error=False,
    description="输入平台 Access Token，可带 Bearer 前缀。所有游戏接口共用此令牌。",
))]
RequestKey = Annotated[str, Header(
    alias="Idempotency-Key", min_length=8, max_length=128,
    description="每笔新业务填写独立的键（建议 UUID）。重试时复用原键和请求体。",
)]


def documented_result(example: dict, conflict: str | None = None) -> dict:
    responses = {200: {"description": "成功", "content": {"application/json": {"example": example}}}}
    if conflict:
        responses[409] = {"description": conflict}
    return responses


cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
]
if "*" in cors_origins:
    raise RuntimeError("CORS_ALLOWED_ORIGINS must list explicit trusted origins")


def _cors_middleware(application: ASGIApp) -> ASGIApp:
    return CORSMiddleware(
        application,
        allow_origins=cors_origins,
        allow_methods=["GET", "POST", "PUT"],
        allow_headers=["Content-Type", "X-Platform-Access-Token", "Idempotency-Key"],
        expose_headers=["Retry-After"],
        allow_credentials=False,
    )


app.add_middleware(_cors_middleware)


def _token_header(
    token: str | None,
) -> str:
    if not token or not token.strip():
        raise HTTPException(
            status_code=401,
            detail="X-Platform-Access-Token header is required",
        )
    return token.strip()


async def _authenticated_userid(
    request: Request, token: str | None, *, create: bool = False
) -> int:
    platform_token = _token_header(token)
    client: httpx.AsyncClient = request.app.state.shimmer_http_client
    try:
        platform_id = await resolve_platform_user_id(platform_token, client=client)
    except ValueError as error:
        raise HTTPException(status_code=401, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ShimmerShopError as error:
        status_code = 401 if error.http_status == 401 else 502
        raise HTTPException(
            status_code=status_code,
            detail={
                "message": error.message,
                "upstream_status": error.http_status,
                "code": error.code,
                "request_id": error.request_id,
            },
        ) from error
    async with _session_factory(request)() as session, session.begin():
        if create:
            await session.execute(
                pg_insert(User)
                .values(platform_user_id=platform_id)
                .on_conflict_do_nothing(index_elements=[User.platform_user_id])
            )
        userid = await session.scalar(
            select(User.userid).where(User.platform_user_id == platform_id)
        )
        if userid is None:
            raise HTTPException(status_code=404, detail="User does not exist")
        return userid


def _session_factory(request: Request) -> async_sessionmaker[AsyncSession]:
    return request.app.state.db_session_factory


@app.get(
    "/userinfo", tags=["玩家档案"], summary="查询或创建玩家档案",
    description="首次访问自动建档。coins 为可用金币，processing 为累计获得的金币。",
    responses=documented_result({
        "userid": 1, "enabled_skins": [3], "coins": 100, "processing": 200,
        "task_status": {"1": {"status": 50}},
    }),
)
async def userinfo(
    request: Request,
    x_platform_access_token: PlatformToken,
):
    userid = await _authenticated_userid(request, x_platform_access_token, create=True)
    async with _session_factory(request)() as session:
        user = await session.get(User, userid)
    if user is None:
        raise HTTPException(status_code=404, detail="User does not exist")
    return {
        "userid": user.userid,
        "enabled_skins": user.enabled_skins,
        "coins": user.coins,
        "processing": user.processing,
        "task_status": user.task_status,
    }


@app.put(
    "/task", tags=["游戏进度"], summary="创建任务或更新进度",
    description="任务不存在时自动创建，已存在时覆盖原进度。",
    responses=documented_result({"userid": 1, "task_id": 1, "status": 50}),
)
async def update_task(
    payload: TaskUpdate,
    request: Request,
    x_platform_access_token: PlatformToken,
):
    userid = await _authenticated_userid(request, x_platform_access_token)
    async with _session_factory(request)() as session, session.begin():
        user = await session.scalar(
            select(User).where(User.userid == userid).with_for_update()
        )
        if user is None:
            raise HTTPException(status_code=404, detail="User does not exist")
        tasks = dict(user.task_status or {})
        task_key = str(payload.task_id)
        tasks[task_key] = {"status": payload.status}
        user.task_status = tasks
    return {"userid": userid, "task_id": payload.task_id, "status": payload.status}


@app.post(
    "/enableskin", tags=["游戏进度"], summary="启用皮肤",
    responses=documented_result({"userid": 1, "enabled_skins": [3]}, "该皮肤已启用"),
)
async def enable_skin(
    payload: SkinEnable,
    request: Request,
    x_platform_access_token: PlatformToken,
):
    userid = await _authenticated_userid(request, x_platform_access_token)
    async with _session_factory(request)() as session, session.begin():
        user = await session.scalar(
            select(User).where(User.userid == userid).with_for_update()
        )
        if user is None:
            raise HTTPException(status_code=404, detail="User does not exist")
        skins = list(user.enabled_skins or [])
        if payload.skin_id in skins:
            raise HTTPException(status_code=409, detail="Skin is already enabled")
        skins.append(payload.skin_id)
        user.enabled_skins = skins
    return {"userid": userid, "enabled_skins": skins}


@app.post(
    "/coin", tags=["金币与积分"], summary="增加金币",
    description="同时增加余额和累计金币。重复提交返回首次入账后的余额，replayed 为 true。超过用户滚动限额时返回 429。",
    responses=documented_result(
        {"userid": 1, "amount": 200, "coins": 200, "replayed": False},
        "同一幂等键对应不同金额，或金币数超限",
    ),
)
async def add_coins(
    payload: CoinAddition,
    request: Request,
    x_platform_access_token: PlatformToken,
    request_key: RequestKey,
):
    userid = await _authenticated_userid(request, x_platform_access_token)
    async with _session_factory(request)() as session, session.begin():
        user = await session.scalar(
            select(User).where(User.userid == userid).with_for_update()
        )
        if user is None:
            raise HTTPException(status_code=404, detail="User does not exist")
        existing_grant = await session.get(
            CoinGrant,
            {"userid": userid, "request_key": request_key},
            with_for_update=True,
        )
        if existing_grant is not None:
            if existing_grant.amount != payload.amount:
                raise HTTPException(
                    status_code=409,
                    detail="Idempotency key was already used for a different coin amount",
                )
            return {
                "userid": userid,
                "amount": existing_grant.amount,
                "coins": existing_grant.balance_after,
                "replayed": True,
            }
        if (
            user.coins > 2**63 - 1 - payload.amount
            or user.processing > 2**63 - 1 - payload.amount
        ):
            raise HTTPException(
                status_code=409,
                detail="Coin balance or processing total limit exceeded",
            )
        now = datetime.now(UTC)
        period = os.getenv("COINTIMERATE", "").strip().lower()
        minutes = {"hour": 60, "minute": 10}.get(period)
        if minutes is not None:
            try:
                limit = int(os.getenv("COINRATELIMIT", ""))
                if limit < 0:
                    raise ValueError
            except ValueError:
                raise HTTPException(
                    status_code=500, detail="COINRATELIMIT must be a non-negative integer"
                ) from None
            earned = await session.scalar(
                select(func.coalesce(func.sum(CoinGrant.amount), 0)).where(
                    CoinGrant.userid == userid,
                    CoinGrant.created_at > now - timedelta(minutes=minutes),
                    CoinGrant.created_at <= now,
                )
            )
            if (earned or 0) + payload.amount > limit:
                raise HTTPException(
                    status_code=429,
                    detail=f"Coin limit of {limit} per {minutes} minutes exceeded",
                )
        user.coins += payload.amount
        user.processing += payload.amount
        session.add(
            CoinGrant(
                userid=userid,
                request_key=request_key,
                amount=payload.amount,
                balance_after=user.coins,
                created_at=now,
            )
        )
    return {
        "userid": userid,
        "amount": payload.amount,
        "coins": user.coins,
        "replayed": False,
    }


def _redeem_rate() -> int:
    raw_rate = os.getenv("REDEEM_RATE", os.getenv("REDEEMRATE", "")).strip()
    try:
        rate = int(raw_rate)
    except ValueError as error:
        raise HTTPException(
            status_code=503,
            detail="REDEEMRATE must be a positive integer",
        ) from error
    if rate <= 0:
        raise HTTPException(status_code=503, detail="REDEEMRATE must be a positive integer")
    return rate


def _new_transaction_id(now: datetime) -> int:
    return int(now.strftime("%Y%m%d%H%M%S") + f"{secrets.randbelow(100000):05d}")


def _latest_version(transaction_id: int):
    return select(func.max(RedemptionAttempt.version)).where(
        RedemptionAttempt.transaction_id == transaction_id
    )


def _failed_order(transaction_id: int) -> HTTPException:
    return HTTPException(
        status_code=409,
        detail={
            "message": "This redemption already failed and was refunded",
            "transaction_id": str(transaction_id),
            "retry_with_same_idempotency_key": False,
        },
    )


async def _reserve_redemption(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    userid: int,
    points: int,
    coins: int,
    request_key: str,
) -> tuple[PointRedemption, int | dict[str, Any]]:
    """Return the cached receipt or the version allowed to settle this attempt."""
    async with session_factory() as session, session.begin():
        user = await session.scalar(
            select(User).where(User.userid == userid).with_for_update()
        )
        if user is None:
            raise HTTPException(status_code=404, detail="User does not exist")
        transaction = await session.scalar(
            select(PointRedemption)
            .where(
                PointRedemption.userid == userid,
                PointRedemption.client_request_key == request_key,
            )
            .with_for_update()
        )
        now = datetime.now(UTC)
        if transaction is not None:
            if transaction.points != points:
                raise HTTPException(
                    status_code=409,
                    detail="Idempotency key was already used for a different point amount",
                )
            if transaction.status == "completed":
                if transaction.shimmer_transaction is None:
                    raise HTTPException(status_code=503, detail="Missing redemption receipt")
                return transaction, transaction.shimmer_transaction
            if transaction.status == "failed":
                raise _failed_order(transaction.transaction_id)
            if transaction.status == "processing":
                if (
                    transaction.processing_started_at is not None
                    and now - transaction.processing_started_at < timedelta(seconds=30)
                ):
                    raise HTTPException(
                        status_code=409,
                        detail="This redemption is already being processed; retry shortly",
                        headers={"Retry-After": "5"},
                    )
            elif transaction.status != "pending":
                raise HTTPException(
                    status_code=500,
                    detail="Redemption record has an invalid state",
                )
            # A pre-upgrade pending/expired order also has an unresolved first call.
            last = await session.scalar(_latest_version(transaction.transaction_id))
            version = (last or 1) + 1
            transaction.status = "processing"
            transaction.processing_started_at = now
            transaction.error_message = None
        else:
            if user.coins < coins:
                raise HTTPException(status_code=409, detail="Not enough coins")
            version = 1
            transaction = PointRedemption(
                transaction_id=_new_transaction_id(now),
                userid=userid,
                idempotency_key=Decimal(secrets.randbelow(2**128 - 10**7) + 10**7),
                client_request_key=request_key,
                time=now,
                coins=coins,
                points=points,
                status="processing",
                processing_started_at=now,
            )
            session.add(transaction)
            await session.flush()
            user.coins -= coins

        session.add(
            RedemptionAttempt(
                transaction_id=transaction.transaction_id,
                version=version,
                started_at=now,
                outcome="processing",
            )
        )
        return transaction, version


def _definite_rejection(error: ShimmerShopError) -> bool:
    # OpenAPI v1.2 §7.2. Unknown/malformed errors cannot authorize a refund.
    return str(error.code) in {
        400: {"400"},
        401: {"401", "403", "404", "503"},
        405: {"400"},
        424: {"400", "401", "403", "412"},
    }.get(error.http_status, set())


def _matches_grant(data: dict, order: PointRedemption, user: User) -> bool:
    receipt_id = data.get("transaction_id")
    return (
        isinstance(receipt_id, str)
        and bool(receipt_id.strip())
        and data.get("user_id") == user.platform_user_id
        and data.get("biz_id") == str(order.transaction_id)
        and data.get("biz_type") == "external.reward"
        and data.get("transaction_type") == "GRANT"
        and data.get("direction") == "IN"
        and type(data.get("points")) is int
        and data["points"] == order.points
    )


async def _set_redemption_result(
    session_factory: async_sessionmaker[AsyncSession],
    order: PointRedemption,
    version: int,
    *,
    receipt: dict[str, Any] | None,
    error: ShimmerShopError | RuntimeError | ValueError | None,
) -> tuple[PointRedemption, bool]:
    """Return the durable order and whether this call settled its own version."""
    async with session_factory() as session, session.begin():
        # Keep the same lock order as reservation, including on refunds.
        user = await session.get(User, order.userid, with_for_update=True)
        transaction = await session.get(
            PointRedemption, order.transaction_id, with_for_update=True
        )
        attempt = await session.get(RedemptionAttempt, (order.transaction_id, version))
        if user is None or transaction is None or transaction.userid != order.userid or attempt is None:
            raise HTTPException(status_code=503, detail="Missing redemption record")

        latest = await session.scalar(_latest_version(order.transaction_id))
        if attempt.outcome != "processing":
            return transaction, False
        if isinstance(error, ShimmerShopError):
            attempt.request_id = error.request_id if isinstance(error.request_id, str) else None
        if error is not None:
            attempt.error_message = str(error)[:512]

        if transaction.status != "processing" or version != latest:
            attempt.outcome = "late_error" if error is not None else "late_success"
            if receipt is not None:
                attempt.late_transaction = receipt
                logging.getLogger(__name__).warning(
                    "Reconcile late grant for transaction %s version %s", order.transaction_id, version
                )
            return transaction, False

        if receipt is not None and _matches_grant(receipt, transaction, user):
            transaction.status = "completed"
            transaction.shimmer_transaction = receipt
        elif version == 1 and isinstance(error, ShimmerShopError) and _definite_rejection(error):
            # Every later attempt follows a call that may already have granted points.
            transaction.status = "failed"
            user.coins += transaction.coins
        else:
            transaction.status = "pending"
            if error is None:
                attempt.error_message = "Shimmer Shop returned a mismatched grant"
        attempt.outcome = transaction.status
        transaction.error_message = attempt.error_message
        transaction.processing_started_at = None
        return transaction, True


def _completed_response(transaction: PointRedemption, receipt: dict) -> dict:
    return {
        "transaction_id": str(transaction.transaction_id),
        "status": transaction.status,
        "coins": transaction.coins,
        "points": transaction.points,
        "transaction": receipt,
    }


@app.post(
    "/redeem", tags=["金币与积分"], summary="用金币兑换商城积分",
    description="按服务端兑换比例扣除金币。若结果未确认，请使用原幂等键重试。",
    responses=documented_result(
        {"transaction_id": "2026121614302512345", "status": "completed", "coins": 100,
         "points": 1, "transaction": {"transaction_id": "ptx_example", "points": 1}},
        "金币不足、交易正在处理、已退款或同一幂等键对应不同积分数",
    ),
)
async def redeem_points(
    payload: Redemption,
    request: Request,
    x_platform_access_token: PlatformToken,
    request_key: RequestKey,
):
    userid = await _authenticated_userid(request, x_platform_access_token)
    rate = _redeem_rate()
    if payload.points > (2**63 - 1) // rate:
        raise HTTPException(status_code=422, detail="Requested redemption exceeds the limit")
    coin_cost = payload.points * rate
    try:
        transaction, result = await _reserve_redemption(
            _session_factory(request),
            userid=userid,
            points=payload.points,
            coins=coin_cost,
            request_key=request_key,
        )
    except IntegrityError as error:
        raise HTTPException(
            status_code=503,
            detail="Could not create a unique redemption transaction; retry with the same Idempotency-Key",
        ) from error

    if isinstance(result, dict):
        return _completed_response(transaction, result)

    receipt = None
    failure = None
    try:
        receipt = await add_points(
            platform_access_token=_token_header(x_platform_access_token),
            points=payload.points,
            biz_id=str(transaction.transaction_id),
            idempotency_key=str(int(transaction.idempotency_key)),
            client=request.app.state.shimmer_http_client,
            biz_type="external.reward",
            remark=f"Game coin redemption {transaction.transaction_id}",
        )
    except (ShimmerShopError, RuntimeError, ValueError) as error:
        failure = error

    saved, applied = await _set_redemption_result(
        _session_factory(request), transaction, result, receipt=receipt, error=failure
    )
    if saved.status == "completed":
        if saved.shimmer_transaction is None:
            raise HTTPException(status_code=503, detail="Missing redemption receipt")
        return _completed_response(saved, saved.shimmer_transaction)

    detail = {
        "transaction_id": str(saved.transaction_id),
        "retry_with_same_idempotency_key": saved.status in {"pending", "processing"},
    }
    if not applied:
        if saved.status == "failed":
            raise _failed_order(saved.transaction_id)
        detail["message"] = "A newer redemption attempt exists; retry with the same key"
        raise HTTPException(status_code=409, detail=detail, headers={"Retry-After": "5"})

    if isinstance(failure, ShimmerShopError):
        detail.update(
            message=failure.message,
            upstream_status=failure.http_status,
            code=failure.code,
            request_id=failure.request_id,
        )
        raise HTTPException(
            status_code=401 if failure.http_status == 401 else 502, detail=detail
        ) from failure
    if failure is not None:
        detail["message"] = "Shimmer Shop integration is not configured correctly"
        raise HTTPException(status_code=503, detail=detail) from failure
    detail["message"] = saved.error_message
    raise HTTPException(status_code=502, detail=detail)
