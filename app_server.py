import json
import mimetypes
import os
import ssl
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from eth_account import Account
from py_clob_client.client import ClobClient
from py_clob_client.clob_types import OrderArgs

from Polymarket import PolymarketAPIError, build_feed_payload

HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))
BASE_DIR = Path(__file__).resolve().parent
MODEL = "claude-sonnet-4-20250514"
POLYMARKET_HOST = os.environ.get("POLYMARKET_HOST", "https://clob.polymarket.com")
POLYMARKET_CHAIN_ID = int(os.environ.get("POLYMARKET_CHAIN_ID", "137"))
POLYMARKET_SIGNATURE_TYPE = int(os.environ.get("POLYMARKET_SIGNATURE_TYPE", "0"))
LIVE_FEED_TTL_SECONDS = int(os.environ.get("APOLLO_LIVE_FEED_TTL_SECONDS", "90"))

_live_feed_cache: dict[str, object] = {"payload": None, "fetched_at": 0.0}
_live_feed_lock = threading.Lock()


def call_claude_trade_desk(prompt: str, story: dict) -> str:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")

    system_instructions = (
        "You are an AI trade desk assistant for Polymarket users. "
        "You analyze a selected prediction-market story and discuss possible trades, risk, sizing, and uncertainty. "
        "Do not claim to execute trades. Be concise, practical, and explicit about uncertainty."
    )

    story_context = json.dumps(story, indent=2)
    body = {
        "model": MODEL,
        "max_tokens": 900,
        "system": system_instructions,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Selected story context:\n"
                    f"{story_context}\n\n"
                    "User request:\n"
                    f"{prompt}\n\n"
                    "Respond with:\n"
                    "1. Trade thesis\n"
                    "2. Entry idea\n"
                    "3. Main risks\n"
                    "4. What would change your mind"
                ),
            }
        ],
    }

    request = Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=60, context=ssl.create_default_context()) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Anthropic API error {exc.code}: {error_body or exc.reason}") from exc
    except URLError as exc:
        raise RuntimeError(f"Anthropic network error: {exc.reason}") from exc

    parts = []
    for content in payload.get("content", []):
        text = content.get("text")
        if text:
            parts.append(text)
    if parts:
        return "\n".join(parts)

    raise RuntimeError("Anthropic API returned no text output.")


def get_polymarket_account_config() -> dict[str, str | int | bool]:
    private_key = os.environ.get("POLYMARKET_PRIVATE_KEY") or os.environ.get("PRIVATE_KEY")
    funder = os.environ.get("POLYMARKET_FUNDER_ADDRESS") or os.environ.get("POLYMARKET_PROXY_ADDRESS")
    if not private_key:
        return {
            "configured": False,
            "error": "POLYMARKET_PRIVATE_KEY is not set.",
        }

    wallet_address = Account.from_key(private_key).address
    return {
        "configured": True,
        "private_key": private_key,
        "wallet_address": wallet_address,
        "funder": funder or wallet_address,
        "signature_type": POLYMARKET_SIGNATURE_TYPE,
        "chain_id": POLYMARKET_CHAIN_ID,
        "host": POLYMARKET_HOST,
    }


def get_polymarket_client() -> tuple[ClobClient, dict[str, str | int | bool]]:
    config = get_polymarket_account_config()
    if not config["configured"]:
        raise RuntimeError(str(config["error"]))

    client = ClobClient(
        config["host"],
        chain_id=int(config["chain_id"]),
        key=str(config["private_key"]),
        signature_type=int(config["signature_type"]),
        funder=str(config["funder"]),
    )
    client.set_api_creds(client.create_or_derive_api_creds())
    return client, config


def get_polymarket_status() -> dict[str, object]:
    config = get_polymarket_account_config()
    if not config["configured"]:
        return {
            "configured": False,
            "error": config["error"],
        }

    try:
        client, resolved = get_polymarket_client()
        balance = client.get_balance_allowance()
    except Exception as exc:  # noqa: BLE001
        return {
            "configured": False,
            "wallet_address": config.get("wallet_address"),
            "funder": config.get("funder"),
            "error": str(exc),
        }

    return {
        "configured": True,
        "wallet_address": resolved["wallet_address"],
        "funder": resolved["funder"],
        "signature_type": resolved["signature_type"],
        "balance_allowance": balance,
    }


def get_live_feed(force_refresh: bool = False) -> dict[str, object]:
    now = time.time()
    cached_payload = _live_feed_cache.get("payload")
    fetched_at = float(_live_feed_cache.get("fetched_at") or 0.0)

    if (
        not force_refresh
        and isinstance(cached_payload, dict)
        and now - fetched_at < LIVE_FEED_TTL_SECONDS
    ):
        payload = dict(cached_payload)
        meta = dict(payload.get("meta") or {})
        meta.update(
            {
                "live": True,
                "cache_age_seconds": round(now - fetched_at, 1),
                "cached": True,
            }
        )
        payload["meta"] = meta
        return payload

    with _live_feed_lock:
        now = time.time()
        cached_payload = _live_feed_cache.get("payload")
        fetched_at = float(_live_feed_cache.get("fetched_at") or 0.0)
        if (
            not force_refresh
            and isinstance(cached_payload, dict)
            and now - fetched_at < LIVE_FEED_TTL_SECONDS
        ):
            payload = dict(cached_payload)
            meta = dict(payload.get("meta") or {})
            meta.update(
                {
                    "live": True,
                    "cache_age_seconds": round(now - fetched_at, 1),
                    "cached": True,
                }
            )
            payload["meta"] = meta
            return payload

        try:
            payload = build_feed_payload(write_output=True)
        except (PolymarketAPIError, RuntimeError) as exc:
            if isinstance(cached_payload, dict):
                payload = dict(cached_payload)
                meta = dict(payload.get("meta") or {})
                meta.update(
                    {
                        "live": True,
                        "cached": True,
                        "stale": True,
                        "cache_age_seconds": round(now - fetched_at, 1),
                        "warning": f"Using stale live feed after refresh failed: {exc}",
                    }
                )
                payload["meta"] = meta
                return payload
            raise RuntimeError(f"Live feed refresh failed: {exc}") from exc

        _live_feed_cache["payload"] = payload
        _live_feed_cache["fetched_at"] = now
        fresh_payload = dict(payload)
        meta = dict(fresh_payload.get("meta") or {})
        meta.update(
            {
                "live": True,
                "cached": False,
                "cache_age_seconds": 0,
            }
        )
        fresh_payload["meta"] = meta
        return fresh_payload


def place_polymarket_order(payload: dict) -> dict[str, object]:
    token_id = str(payload.get("token_id", "")).strip()
    side = str(payload.get("side", "")).strip().upper()
    price_raw = payload.get("price")
    size_raw = payload.get("size")

    if not token_id:
        raise RuntimeError("token_id is required.")
    if side not in {"BUY", "SELL"}:
        raise RuntimeError("side must be BUY or SELL.")

    try:
        price = float(price_raw)
        size = float(size_raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("price and size must be numbers.") from exc

    if not 0.0 < price < 1.0:
        raise RuntimeError("price must be between 0 and 1, e.g. 0.52 for 52c.")
    if size <= 0:
        raise RuntimeError("size must be greater than 0.")

    client, config = get_polymarket_client()
    order = client.create_and_post_order(
        OrderArgs(
            token_id=token_id,
            price=price,
            size=size,
            side=side,
        )
    )

    return {
        "ok": True,
        "wallet_address": config["wallet_address"],
        "funder": config["funder"],
        "order": order,
    }


class AppHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/api/live-feed":
            try:
                self._send_json(get_live_feed())
            except RuntimeError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_GATEWAY)
            return
        if self.path == "/api/polymarket-status":
            self._send_json(get_polymarket_status())
            return
        if self.path in {"/", "/index.html"}:
            self._serve_file("news_feed.html")
            return

        relative_path = self.path.lstrip("/")
        file_path = (BASE_DIR / relative_path).resolve()
        if not str(file_path).startswith(str(BASE_DIR)) or not file_path.exists() or not file_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return

        self._serve_file(relative_path)

    def do_POST(self) -> None:
        if self.path not in {"/api/trade-desk", "/api/place-order"}:
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body."}, status=HTTPStatus.BAD_REQUEST)
            return

        if self.path == "/api/trade-desk":
            prompt = str(payload.get("message", "")).strip()
            story = payload.get("story") or {}
            if not prompt:
                self._send_json({"error": "Message is required."}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                reply = call_claude_trade_desk(prompt, story)
            except RuntimeError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_GATEWAY)
                return

            self._send_json({"reply": reply})
            return

        try:
            result = place_polymarket_order(payload)
        except RuntimeError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": f"Order failed: {exc}"}, status=HTTPStatus.BAD_GATEWAY)
            return

        self._send_json(result)

    def log_message(self, format: str, *args) -> None:
        return

    def _serve_file(self, relative_path: str) -> None:
        file_path = BASE_DIR / relative_path
        mime_type, _ = mimetypes.guess_type(str(file_path))
        if mime_type is None:
            mime_type = "application/octet-stream"

        content = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), AppHandler)
    print(f"Serving on http://{HOST}:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
