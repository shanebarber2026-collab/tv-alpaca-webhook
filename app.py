"""Paper-only TradingView webhook bridge for Alpaca."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import threading
import time
from decimal import Decimal, InvalidOperation
from typing import Any

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest
from flask import Flask, jsonify, request

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,14}$")
_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_DEDUP_TTL_SECONDS = 15 * 60
_dedupe_lock = threading.Lock()
_seen: dict[str, tuple[float, dict[str, Any]]] = {}
_client: TradingClient | None = None


class PayloadError(ValueError):
    pass


def _paper_client() -> TradingClient:
    """Create a paper client only. Refuse startup/use if paper mode is not explicit."""
    global _client
    if os.getenv("ALPACA_PAPER", "").strip().lower() != "true":
        raise RuntimeError("Paper trading is not enabled")
    key = os.getenv("ALPACA_API_KEY", "").strip()
    secret = os.getenv("ALPACA_SECRET_KEY", "").strip()
    if not key or not secret:
        raise RuntimeError("Alpaca credentials are not configured")
    if _client is None:
        _client = TradingClient(key, secret, paper=True)
    return _client


def _authenticate(data: dict[str, Any]) -> bool:
    expected = os.getenv("WEBHOOK_SECRET", "")
    supplied = data.get("secret")
    if not expected or not isinstance(supplied, str):
        return False
    return hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))


def _positive_decimal(value: Any, field: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise PayloadError(f"{field} must be a positive number")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise PayloadError(f"{field} must be a positive number") from None
    if not number.is_finite() or number <= 0:
        raise PayloadError(f"{field} must be a positive finite number")
    return number


def _validate(data: dict[str, Any]) -> dict[str, Any]:
    action = data.get("action")
    if not isinstance(action, str) or action.lower() not in {"buy", "sell"}:
        raise PayloadError("action must be 'buy' or 'sell'")
    symbol = data.get("symbol")
    if not isinstance(symbol, str) or not _SYMBOL_RE.fullmatch(symbol.strip().upper()):
        raise PayloadError("symbol is invalid")
    has_qty, has_notional = "qty" in data, "notional" in data
    if has_qty == has_notional:
        raise PayloadError("provide exactly one of qty or notional")
    amount_field = "qty" if has_qty else "notional"
    amount = _positive_decimal(data[amount_field], amount_field)
    # Alpaca accepts fractional shares; cap values that cannot be represented safely.
    if amount > Decimal("1000000000"):
        raise PayloadError(f"{amount_field} exceeds the supported limit")
    request_id = data.get("idempotency_key", data.get("alert_id"))
    if request_id is not None and (not isinstance(request_id, str) or not _ID_RE.fullmatch(request_id)):
        raise PayloadError("idempotency_key/alert_id must be 1-128 safe characters")
    return {
        "action": action.lower(),
        "symbol": symbol.strip().upper(),
        "field": amount_field,
        "amount": amount,
        "request_id": request_id,
    }


def _dedupe_key(data: dict[str, Any], order: dict[str, Any]) -> str:
    identity = order["request_id"] or json.dumps(
        {"action": order["action"], "symbol": order["symbol"], "field": order["field"], "amount": str(order["amount"])},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


@app.get("/health")
def health() -> tuple[Any, int]:
    # Health reports app availability without exposing secrets or making broker calls.
    return jsonify({"status": "ok", "trading_mode": "paper"}), 200


@app.post("/webhook")
def webhook() -> tuple[Any, int]:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be a JSON object"}), 400
    if not _authenticate(data):
        return jsonify({"error": "Unauthorized"}), 401
    try:
        order = _validate(data)
    except PayloadError as exc:
        return jsonify({"error": str(exc)}), 400

    key = _dedupe_key(data, order)
    now = time.monotonic()
    # Serialize check and submit so concurrent retries cannot create two orders in this process.
    with _dedupe_lock:
        expired = [item for item, (created, _) in _seen.items() if now - created > _DEDUP_TTL_SECONDS]
        for item in expired:
            del _seen[item]
        if key in _seen:
            previous = _seen[key][1]
            return jsonify({**previous, "duplicate": True}), 200
        try:
            client = _paper_client()
            side = OrderSide.BUY if order["action"] == "buy" else OrderSide.SELL
            kwargs: dict[str, Any] = {
                "symbol": order["symbol"],
                "side": side,
                "time_in_force": TimeInForce.DAY,
                "client_order_id": f"tvwh-{key[:40]}",
            }
            kwargs[order["field"]] = float(order["amount"])
            submitted = client.submit_order(MarketOrderRequest(**kwargs))
            response = {
                "status": "submitted",
                "order_id": str(submitted.id),
                "client_order_id": str(submitted.client_order_id),
                "symbol": order["symbol"],
                "action": order["action"],
            }
            _seen[key] = (now, response)
            return jsonify(response), 202
        except Exception:
            # Do not return broker exception text, request contents, or credentials.
            app.logger.exception("Paper order submission failed")
            return jsonify({"error": "Order submission failed"}), 502


@app.errorhandler(413)
def too_large(_: Exception) -> tuple[Any, int]:
    return jsonify({"error": "Request body is too large"}), 413


if __name__ == "__main__":
    # Render runs Gunicorn; this is for local development only.
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
