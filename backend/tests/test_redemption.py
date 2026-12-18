"""Offline redemption tests with separate sessions and controllable Shop responses."""

import asyncio
import json
import os
import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

import main


class RedemptionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.user = main.User(userid=1, platform_user_id="001", coins=200, processing=200)
        self.order = None
        self.attempts = {}
        self.calls = []
        self.waiting = asyncio.Event()
        self.responses = []
        self.enterContext(patch.dict(os.environ, {
            "REDEEM_RATE": "100",
            "SHIMMER_OPENAPI_BASE_URL": "https://example.invalid",
            "SHIMMER_OPENAPI_APP_ID": "test",
            "SHIMMER_OPENAPI_API_KEY": "test",
            "SHIMMER_OPENAPI_SERVER_NAME": "test",
        }))
        self.clock = self.enterContext(patch("main.datetime"))
        self.clock.now.return_value = datetime(2026, 12, 16, tzinfo=UTC)
        shop = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.MockTransport(self.shop))
        )
        self.enterContext(patch.object(main.app.state, "shimmer_http_client", shop, create=True))
        self.enterContext(patch("main._session_factory", return_value=self.session))
        self.enterContext(patch("main._authenticated_userid", return_value=1))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://test",
            headers={"X-Platform-Access-Token": "test", "Idempotency-Key": "order-001"},
        ))

    def session(self):
        # One player and one order. Interleaving occurs only outside local transactions.
        def scalar(statement):
            entity = statement.column_descriptions[0]["expr"]
            if entity is main.User:
                return self.user
            if entity is main.PointRedemption:
                return self.order
            return max(self.attempts, default=None)

        def get(model, key, **kwargs):
            if model is main.User:
                return self.user
            if model is main.PointRedemption:
                return self.order
            self.assertEqual(key[0], self.order.transaction_id)
            return self.attempts[key[1]]

        def add(row):
            if isinstance(row, main.PointRedemption):
                self.assertIsNone(self.order)
                self.order = row
            else:
                self.assertNotIn(row.version, self.attempts)
                self.attempts[row.version] = row

        session = MagicMock()
        session.__aenter__.return_value = session
        session.scalar = AsyncMock(side_effect=scalar)
        session.get = AsyncMock(side_effect=get)
        session.add.side_effect = add
        session.flush = AsyncMock()
        return session

    async def shop(self, request):
        self.assertEqual(request.url.path, "/api/open/v1/point/grant")
        body = json.loads(request.content)
        self.assertNotIn("user_id", body)
        self.assertEqual(body["biz_id"], str(self.order.transaction_id))
        key = request.headers["X-Idempotency-Key"]
        self.assertEqual(key, str(self.order.idempotency_key))
        self.calls.append((body, key))
        result = self.responses.pop(0)
        if isinstance(result, asyncio.Future):
            self.waiting.set()
            result = await result
        if result == "timeout":
            raise httpx.ReadTimeout("timeout")
        if isinstance(result, tuple):
            status, code = result
            return httpx.Response(status, json={"code": code, "request_id": "req_test"})
        http_status = result.pop("http_status", 200)
        receipt = {
            "transaction_id": "ptx_test",
            "user_id": "001",
            "transaction_type": "GRANT",
            "direction": "IN",
            **body,
            **result,
        }
        return httpx.Response(http_status, json={"code": 0, "data": {"transaction": receipt}})

    async def redeem(self, points=1):
        return await self.client.post("/redeem", json={"points": points})

    async def test_timeout_then_rejection_then_success_and_replay(self):
        self.responses = ["timeout", (401, 403), (424, 412), {}]
        for expected in (502, 401, 502):
            response = await self.redeem()
            self.assertEqual(response.status_code, expected)
            self.assertTrue(response.json()["detail"]["retry_with_same_idempotency_key"])
            self.assertEqual((self.order.status, self.user.coins), ("pending", 100))
        success = await self.redeem()
        self.assertEqual(success.status_code, 200)
        self.assertEqual(success.json()["status"], "completed")
        self.assertEqual(success.json()["transaction_id"], str(self.order.transaction_id))
        self.assertEqual((await self.redeem()).json(), success.json())
        self.assertEqual((await self.redeem(2)).status_code, 409)
        self.assertEqual(self.calls, [self.calls[0]] * 4)
        self.assertEqual((self.user.coins, self.user.processing), (100, 200))
        self.assertEqual(self.attempts[2].request_id, "req_test")

    async def test_first_definite_rejection_refunds_once(self):
        self.responses = [(424, 412)]
        response = await self.redeem()
        self.assertEqual(response.status_code, 502)
        self.assertFalse(response.json()["detail"]["retry_with_same_idempotency_key"])
        _, applied = await main._set_redemption_result(
            self.session, self.order, 1, receipt=None,
            error=main.ShimmerShopError(
                http_status=424, code=412, message="rejected", request_id="req_test"
            ),
        )
        self.assertFalse(applied)
        self.assertEqual((await self.redeem()).status_code, 409)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual((self.order.status, self.user.coins), ("failed", 200))
        self.assertEqual(self.user.processing, 200)

    async def test_pre_upgrade_pending_has_uncertain_history(self):
        self.responses = ["timeout", (401, 403)]
        await self.redeem()
        self.attempts.clear()
        response = await self.redeem()
        self.assertTrue(response.json()["detail"]["retry_with_same_idempotency_key"])
        self.assertEqual(list(self.attempts), [2])
        self.assertEqual((self.order.status, self.user.coins), ("pending", 100))

    async def test_uncertain_first_errors(self):
        for status, code in ((424, 429), (424, "503"), (500, 400), (401, None), (424, 999)):
            with self.subTest(status=status, code=code):
                self.order = None
                self.attempts.clear()
                self.user.coins = 200
                self.responses = [(status, code)]
                response = await self.redeem()
                self.assertTrue(response.json()["detail"]["retry_with_same_idempotency_key"])
                self.assertEqual((self.order.status, self.user.coins), ("pending", 100))

    async def test_accepted_is_not_confirmed_success(self):
        self.responses = [{"http_status": 202}, {}]
        self.assertEqual((await self.redeem()).status_code, 502)
        self.assertEqual((self.order.status, self.user.coins), ("pending", 100))
        self.assertEqual((await self.redeem()).status_code, 200)
        self.assertEqual((self.order.status, self.user.coins), ("completed", 100))

    async def test_mismatched_grants_do_not_complete(self):
        for field, value in (
            ("user_id", "1"), ("points", True), ("points", 2), ("transaction_id", ""),
            ("biz_type", "campaign.reward"), ("biz_id", "wrong"),
            ("direction", "OUT"), ("transaction_type", "FREEZE"),
        ):
            with self.subTest(field=field):
                self.responses = [{field: value}]
                self.assertEqual((await self.redeem()).status_code, 502)
                self.assertEqual((self.order.status, self.user.coins), ("pending", 100))
                self.assertIsNone(self.order.shimmer_transaction)

    async def start_blocked_call(self):
        future = asyncio.get_running_loop().create_future()
        self.responses.append(future)
        self.waiting.clear()
        task = asyncio.create_task(self.redeem())
        await asyncio.wait_for(self.waiting.wait(), timeout=3)
        return future, task

    async def test_old_rejection_cannot_refund_new_attempt(self):
        first, old_call = await self.start_blocked_call()
        busy = await self.redeem()
        self.assertEqual(busy.status_code, 409)
        self.assertEqual(busy.headers["Retry-After"], "5")
        self.clock.now.return_value += timedelta(seconds=30)
        second, new_call = await self.start_blocked_call()
        first.set_result((401, 403))
        stale = await old_call
        self.assertEqual(stale.status_code, 409)
        self.assertEqual(self.attempts[1].outcome, "late_error")
        self.assertEqual((self.order.status, self.user.coins), ("processing", 100))
        second.set_result({})
        self.assertEqual((await new_call).status_code, 200)
        self.assertEqual((self.order.status, self.user.coins), ("completed", 100))
        self.assertEqual(self.calls[0], self.calls[1])

    async def test_late_success_after_new_rejection_is_saved_for_review(self):
        first, old_call = await self.start_blocked_call()
        self.clock.now.return_value += timedelta(seconds=31)
        self.responses = [(424, 400)]
        self.assertEqual((await self.redeem()).status_code, 502)
        with self.assertLogs("main", level="WARNING"):
            first.set_result({})
            stale = await old_call
        self.assertEqual(stale.status_code, 409)
        self.assertTrue(stale.json()["detail"]["retry_with_same_idempotency_key"])
        self.assertEqual((self.order.status, self.user.coins), ("pending", 100))
        self.assertEqual(self.attempts[1].late_transaction["transaction_id"], "ptx_test")
        self.assertIsNone(self.order.shimmer_transaction)

    async def test_late_error_returns_persisted_success(self):
        first, old_call = await self.start_blocked_call()
        self.clock.now.return_value += timedelta(seconds=31)
        self.responses = [{}]
        completed = await self.redeem()
        first.set_result("timeout")
        late = await old_call
        self.assertEqual(late.status_code, 200)
        self.assertEqual(late.json(), completed.json())
        self.assertEqual((self.order.status, self.user.coins), ("completed", 100))
