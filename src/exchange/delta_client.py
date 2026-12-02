"""
Delta Exchange Async Client (REST & WebSocket).
Supports both Delta Global (api.delta.exchange) and Delta India (india.delta.exchange).
Implements HMAC-SHA256 signature generation, post-only order placement, batch cancellation,
and real-time order/fill status tracking.
"""

import asyncio
import hashlib
import hmac
import json
import time
from typing import Any, Dict, List, Optional
import aiohttp
import orjson

from config.settings import DeltaConfig


class DeltaClient:
    def __init__(self, config: DeltaConfig, mock_mode: bool = False):
        self.config = config
        self.mock_mode = mock_mode or not (config.api_key and config.api_secret)
        self.session: Optional[aiohttp.ClientSession] = None
        self.ws: Optional[aiohttp.ClientWebSocketResponse] = None

        if self.mock_mode:
            print("[DeltaClient] Running in MOCK / PAPER TRADING mode (no live capital risked).")

    async def init_session(self) -> None:
        if self.session is None or self.session.closed:
            self.session = aiohttp.ClientSession(
                headers={"Content-Type": "application/json", "User-Agent": "LeadLag-MM-Bot/1.0"}
            )

    async def close(self) -> None:
        if self.ws and not self.ws.closed:
            await self.ws.close()
        if self.session and not self.session.closed:
            await self.session.close()

    def _generate_signature(self, method: str, path: str, query: str = "", body: str = "") -> tuple[str, str]:
        """
        Delta Exchange HMAC-SHA256 signature generator:
        message = method + timestamp + path + query + body
        """
        ts = str(int(time.time()))
        message = method + ts + path + (f"?{query}" if query else "") + body
        sig = hmac.new(
            self.config.api_secret.encode("utf-8"),
            message.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return sig, ts

    async def get_products(self) -> List[Dict[str, Any]]:
        """Fetch list of traded products and contract specifications."""
        if self.mock_mode:
            return [{"id": 1, "symbol": self.config.symbol, "tick_size": str(self.config.tick_size)}]

        await self.init_session()
        url = f"{self.config.rest_url}/v2/products"
        async with self.session.get(url) as resp:
            data = await resp.json()
            return data.get("result", [])

    async def place_order(
        self,
        symbol: str,
        side: str,          # "buy" or "sell"
        price: float,
        qty: float,
        post_only: bool = True,
        product_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Places a limit order on Delta.
        post_only: True ensures maker rebate/fee and rejects if it would cross spread.
        """
        p_id = product_id or self.config.product_id or 1
        payload = {
            "product_id": p_id,
            "size": int(qty / self.config.contract_size) if self.config.contract_size > 0 else int(qty),
            "side": side.lower(),
            "order_type": "limit_order",
            "limit_price": str(price),
            "post_only": post_only,
            "time_in_force": "gtc",
        }

        if self.mock_mode:
            mock_id = f"MOCK_{int(time.time_ns())}"
            return {
                "success": True,
                "result": {
                    "id": mock_id,
                    "product_id": p_id,
                    "side": side.lower(),
                    "limit_price": str(price),
                    "size": payload["size"],
                    "state": "open",
                },
            }

        await self.init_session()
        path = "/v2/orders"
        body_str = json.dumps(payload)
        sig, ts = self._generate_signature("POST", path, body=body_str)

        headers = {
            "api-key": self.config.api_key,
            "signature": sig,
            "timestamp": ts,
        }

        url = f"{self.config.rest_url}{path}"
        async with self.session.post(url, data=body_str, headers=headers) as resp:
            return await resp.json()

    async def cancel_order(self, order_id: str, product_id: Optional[int] = None) -> Dict[str, Any]:
        """Cancels an open order by ID."""
        p_id = product_id or self.config.product_id or 1
        if self.mock_mode:
            return {"success": True, "result": {"id": order_id, "state": "cancelled"}}

        await self.init_session()
        path = "/v2/orders"
        payload = {"id": order_id, "product_id": p_id}
        body_str = json.dumps(payload)
        sig, ts = self._generate_signature("DELETE", path, body=body_str)

        headers = {
            "api-key": self.config.api_key,
            "signature": sig,
            "timestamp": ts,
        }

        url = f"{self.config.rest_url}{path}"
        async with self.session.delete(url, data=body_str, headers=headers) as resp:
            return await resp.json()

    async def cancel_all_orders(self, product_id: Optional[int] = None) -> Dict[str, Any]:
        """Emergency kill-switch: cancels all resting orders for the product."""
        p_id = product_id or self.config.product_id or 1
        if self.mock_mode:
            return {"success": True, "message": "All mock orders cancelled"}

        await self.init_session()
        path = "/v2/orders/all"
        payload = {"product_id": p_id}
        body_str = json.dumps(payload)
        sig, ts = self._generate_signature("DELETE", path, body=body_str)

        headers = {
            "api-key": self.config.api_key,
            "signature": sig,
            "timestamp": ts,
        }

        url = f"{self.config.rest_url}{path}"
        async with self.session.delete(url, data=body_str, headers=headers) as resp:
            return await resp.json()
