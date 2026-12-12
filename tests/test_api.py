import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

import main


class ApiTests(unittest.IsolatedAsyncioTestCase):
    @patch.dict(os.environ, {"COINTIMERATE": "hour", "COINRATELIMIT": "10"})
    @patch("main._authenticated_userid", return_value=1)
    async def test_coin_limit(self, auth):
        payload = main.CoinAddition(amount=4)
        for period, minutes in [("hour", 60), ("minute", 10)]:
            os.environ["COINTIMERATE"] = period
            self.session.scalar.side_effect = [self.user, 7]
            with self.assertRaises(main.HTTPException) as error:
                await main.add_coins(payload, self.request, "t", "grant-001")
            self.assertEqual(error.exception.status_code, 429)
            params = self.session.scalar.call_args.args[0].compile().params
            self.assertEqual(params["created_at_2"] - params["created_at_1"],
                             main.timedelta(minutes=minutes))
            self.session.add.assert_not_called()
            self.assertEqual((self.user.coins, self.user.processing), (5, 9))

        self.session.scalar.side_effect = [self.user, 6, self.user]
        await main.add_coins(payload, self.request, "t", "grant-001")
        self.session.get.return_value = self.session.add.call_args.args[0]
        replay = await main.add_coins(payload, self.request, "t", "grant-001")
        self.assertTrue(replay["replayed"])
        self.assertEqual((self.user.coins, self.user.processing), (9, 13))

    def setUp(self):
        session = MagicMock()
        session.begin.return_value.__aenter__ = AsyncMock()
        session.scalar = AsyncMock()
        session.execute = AsyncMock()
        session.get = AsyncMock(return_value=None)
        factory = MagicMock()
        factory.return_value.__aenter__.return_value = session
        self.session = session
        self.request = SimpleNamespace(app=SimpleNamespace(
            state=SimpleNamespace(db_session_factory=factory, shimmer_http_client=None)
        ))
        self.user = SimpleNamespace(userid=1, task_status={}, coins=5, processing=9)
        self.session.scalar.return_value = self.user

    @patch.dict(os.environ, {
        "SHIMMER_OPENAPI_BASE_URL": "https://example.invalid",
        "SHIMMER_OPENAPI_APP_ID": "app",
        "SHIMMER_OPENAPI_API_KEY": "test",
        "SHIMMER_OPENAPI_SERVER_NAME": "test",
    })
    async def test_platform_ids(self):
        for uid in ["usr_xxx", "001", 123]:
            client = AsyncMock()
            client.post.return_value = httpx.Response(
                200, json={"code": 0, "data": {"user": {"user_id": uid}}}
            )
            self.assertEqual(await main.resolve_platform_user_id("test", client=client), str(uid))

    @patch("main.resolve_platform_user_id", return_value="usr_a")
    async def test_registration(self, resolve):
        self.session.scalar.side_effect = [None, 1]
        self.session.get.return_value = self.user
        self.user.enabled_skins = []
        with self.assertRaises(main.HTTPException) as error:
            await main.enable_skin(main.SkinEnable(skin_id=2), self.request, "test")
        self.assertEqual(error.exception.status_code, 404)
        self.session.execute.assert_not_awaited()
        await main.userinfo(self.request, "test")
        self.session.execute.assert_awaited_once()

    @patch("main._authenticated_userid", return_value=1)
    async def test_tasks(self, auth):
        for status in (1, 2):
            await main.update_task(main.TaskUpdate(task_id=3, status=status), self.request, "t")
            self.assertEqual(self.user.task_status, {"3": {"status": status}})

    @patch.dict(os.environ, COINTIMERATE="")
    @patch("main._authenticated_userid", return_value=1)
    async def test_coin(self, auth):
        params = main.app.openapi()["paths"]["/coin"]["post"]["parameters"]
        self.assertEqual({p["name"] for p in params}, {"Idempotency-Key"})
        payload = main.CoinAddition(amount=4)
        await main.add_coins(payload, self.request, "t", "grant-001")
        self.session.get.return_value = self.session.add.call_args.args[0]
        replay = await main.add_coins(payload, self.request, "t", "grant-001")
        self.assertTrue(replay["replayed"])
        self.assertEqual((self.user.coins, self.user.processing), (9, 13))

    async def test_swagger(self):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://test"
        ) as client:
            docs = await client.get("/docs")
            self.assertIn("SwaggerUIBundle", docs.text)
            schema = (await client.get("/openapi.json")).json()
            scheme = schema["components"]["securitySchemes"]["PlatformToken"]
            self.assertEqual(scheme["name"], "X-Platform-Access-Token")
            for methods in schema["paths"].values():
                for operation in methods.values():
                    self.assertEqual(operation["security"], [{"PlatformToken": []}])
                    self.assertIn("example", operation["responses"]["200"]["content"]["application/json"])
            self.assertEqual((await client.get("/userinfo")).status_code, 401)
            with patch("main._authenticated_userid", return_value=1) as auth, patch(
                "main._session_factory", return_value=self.request.app.state.db_session_factory
            ):
                response = await client.put(
                    "/task", headers={"X-Platform-Access-Token": "test"},
                    json={"task_id": 1, "status": 50},
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(auth.await_args.args[1], "test")

    def test_bounds(self):
        main.SkinEnable(skin_id=2**31 - 1)
        with self.assertRaises(ValueError):
            main.SkinEnable(skin_id=2**31)
        with self.assertRaises(ValueError):
            main.CoinAddition(amount=-1)

    @patch.dict(os.environ, REDEEM_RATE="100")
    @patch("main._authenticated_userid", return_value=1)
    @patch("main._reserve_redemption")
    async def test_transaction_id(self, reserve, auth):
        tx = SimpleNamespace(transaction_id=2026121614302512345, status="completed", coins=100, points=1)
        reserve.return_value = (tx, {"transaction_id": "ptx_test"})
        result = await main.redeem_points(main.Redemption(points=1), self.request, "t", "order-001")
        self.assertEqual(result["transaction_id"], str(tx.transaction_id))
