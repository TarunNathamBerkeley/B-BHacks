import json
import os
import re
import ssl
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


MARKET_DISCOVERY_LIMIT = 80
TOP_RESULTS = 20
PRICE_HISTORY_INTERVAL = "1d"
PRICE_HISTORY_FIDELITY = 60
TOPIC_CAP = 5
MAX_HISTORY_LOOKUPS = 40
OUTPUT_JSON_PATH = Path("news_feed_data.json")
PRIORITY_TOPICS = ("politics", "world", "finance", "crypto", "tech")
TOPIC_CAPS = {
    "politics": 6,
    "world": 5,
    "finance": 4,
    "crypto": 3,
    "tech": 3,
    "culture": 2,
    "sports": 2,
    "other": 1,
}
MIN_NEWS_EVENT_VOLUME = 50000
MIN_ARTICLE_EVENT_VOLUME = 10000
CLAUDE_ARTICLE_MODEL = "claude-sonnet-4-20250514"
PRESSING_CRYPTO_KEYWORDS = {
    "bitcoin",
    "ethereum",
    "etf",
    "sec",
    "stablecoin",
    "coinbase",
    "solana",
    "fed",
    "treasury",
    "regulation",
}
PRESSING_TECH_KEYWORDS = {
    "openai",
    "anthropic",
    "claude",
    "deepseek",
    "frontiermath",
    "ai",
    "artificial intelligence",
    "nvidia",
    "chip",
    "semiconductor",
    "launch",
    "release",
}
LOW_SIGNAL_EXCLUSIONS = {
    "counter-strike",
    "cs2",
    "(bo3)",
    "group stage",
    "coach of the year",
    "mavericks vs.",
    "vs. bucks",
    "fdv above",
    "one day after launch",
    "who will perform",
    "festival",
    "concert",
    "o/u",
    "over/under",
    "spread:",
    "moneyline",
}


class PolymarketAPIError(RuntimeError):
    pass


class PolymarketClient:
    GAMMA_BASE_URL = "https://gamma-api.polymarket.com"
    CLOB_BASE_URL = "https://clob.polymarket.com"
    TOPIC_KEYWORDS = {
        "sports": {
            "nfl",
            "nba",
            "mlb",
            "nhl",
            "soccer",
            "football",
            "basketball",
            "baseball",
            "tennis",
            "golf",
            "ufc",
            "fight",
            "goal scorer",
            "ligue 1",
            "premier league",
            "la liga",
            "serie a",
            "bundesliga",
            "champions league",
            "world cup",
            "super bowl",
            "playoffs",
            "championship",
            "coach of the year",
            "moneyline",
            "spread:",
            "o/u",
            "over/under",
            "points o/u",
            " rebounds",
            " assists",
            " vs ",
            " vs. ",
            " fc ",
            " cf ",
            " athletic",
        },
        "politics": {
            "election",
            "primary",
            "senate",
            "house",
            "speaker",
            "governor",
            "president",
            "presidential",
            "parliament",
            "minister",
            "vote",
            "congress",
            "supreme court",
            "fed",
            "federal reserve",
            "tariff",
        },
        "crypto": {
            "bitcoin",
            "ethereum",
            "solana",
            "crypto",
            "coinbase",
            "token",
            "stablecoin",
            "btc",
            "eth",
        },
        "tech": {
            "ai",
            "artificial intelligence",
            "openai",
            "anthropic",
            "claude",
            "deepseek",
            "frontiermath",
            "benchmark",
            "model",
            "llm",
            "chatgpt",
            "grok",
            "gemini",
            "release",
            "launch",
            "hardware",
            "chip",
            "semiconductor",
            "nvidia",
        },
        "finance": {
            "ipo",
            "stock",
            "stocks",
            "s&p",
            "nasdaq",
            "dow",
            "recession",
            "inflation",
            "interest rate",
            "earnings",
            "fed",
        },
        "culture": {
            "movie",
            "album",
            "song",
            "oscar",
            "emmy",
            "grammy",
            "celebrity",
            "perform",
            "festival",
            "concert",
            "tour",
            "rio",
            "gta",
            "tv",
        },
        "world": {
            "ukraine",
            "russia",
            "nato",
            "israel",
            "gaza",
            "iran",
            "china",
            "taiwan",
            "syria",
            "war",
        },
    }

    def __init__(self, timeout: int = 20) -> None:
        self.timeout = timeout
        self.ssl_context = ssl.create_default_context()

    def _request_json(
        self,
        base_url: str,
        path: str,
        params: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{base_url}{path}"
        if params:
            query = urlencode(
                {key: value for key, value in params.items() if value is not None},
                doseq=True,
            )
            if query:
                url = f"{url}?{query}"

        request = Request(
            url,
            headers={
                "Accept": "application/json",
                "User-Agent": "Mozilla/5.0 (compatible; PolymarketBreakingNews/1.0)",
            },
            method="GET",
        )

        try:
            with urlopen(
                request,
                timeout=self.timeout,
                context=self.ssl_context,
            ) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise PolymarketAPIError(
                f"HTTP {exc.code} calling {url}: {error_body or exc.reason}"
            ) from exc
        except URLError as exc:
            raise PolymarketAPIError(f"Network error calling {url}: {exc.reason}") from exc

    def _request_anthropic_json(self, body: dict[str, Any]) -> dict[str, Any]:
        anthropic_api_key = (os.environ.get("ANTHROPIC_API_KEY") or "").strip()
        if not anthropic_api_key:
            raise PolymarketAPIError("ANTHROPIC_API_KEY is not set.")

        request = Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "x-api-key": anthropic_api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(
                request,
                timeout=max(self.timeout, 60),
                context=self.ssl_context,
            ) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise PolymarketAPIError(
                f"Anthropic HTTP {exc.code}: {error_body or exc.reason}"
            ) from exc
        except URLError as exc:
            raise PolymarketAPIError(f"Anthropic network error: {exc.reason}") from exc

    @staticmethod
    def _parse_maybe_json(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        stripped = value.strip()
        if not stripped or stripped[0] not in "[{":
            return value
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return value

    @staticmethod
    def _coerce_float(value: Any) -> float | None:
        if value is None or value == "":
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _first_non_empty(*values: Any) -> str | None:
        for value in values:
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    @staticmethod
    def _keyword_in_text(keyword: str, text: str) -> bool:
        escaped = re.escape(keyword.lower())
        if any(character.isalnum() for character in keyword):
            pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
            return re.search(pattern, text) is not None
        return keyword.lower() in text

    def list_markets(
        self,
        *,
        active: bool = True,
        closed: bool = False,
        order: str = "oneDayPriceChange",
        ascending: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        return self._request_json(
            self.GAMMA_BASE_URL,
            "/markets",
            params={
                "active": str(active).lower(),
                "closed": str(closed).lower(),
                "order": order,
                "ascending": str(ascending).lower(),
                "limit": limit,
                "offset": offset,
            },
        )

    def get_price_history(
        self,
        token_id: str,
        *,
        interval: str = PRICE_HISTORY_INTERVAL,
        fidelity: int = PRICE_HISTORY_FIDELITY,
    ) -> dict[str, Any]:
        return self._request_json(
            self.CLOB_BASE_URL,
            "/prices-history",
            params={
                "market": token_id,
                "interval": interval,
                "fidelity": fidelity,
            },
        )

    def extract_primary_token_id(self, market: dict[str, Any]) -> str | None:
        token_ids = self._parse_maybe_json(market.get("clobTokenIds")) or []
        outcomes = self._parse_maybe_json(market.get("outcomes")) or []

        if len(token_ids) == 2 and len(outcomes) == 2:
            for index, outcome in enumerate(outcomes):
                if str(outcome).strip().lower() == "yes":
                    return str(token_ids[index])

        if token_ids:
            return str(token_ids[0])
        return None

    def compute_market_move(self, market: dict[str, Any]) -> dict[str, Any] | None:
        token_id = self.extract_primary_token_id(market)
        if token_id is None:
            return None

        history = self.get_price_history(token_id)
        points = history.get("history") or history.get("points") or []
        if len(points) < 2:
            return None

        first = points[0]
        last = points[-1]
        start_price = self._coerce_float(first.get("p") or first.get("price"))
        end_price = self._coerce_float(last.get("p") or last.get("price"))
        if start_price is None or end_price is None:
            return None

        change_points = (end_price - start_price) * 100
        change_percent = None
        if start_price != 0:
            change_percent = ((end_price - start_price) / start_price) * 100

        return {
            "token_id": token_id,
            "start_probability": round(start_price * 100, 2),
            "current_probability": round(end_price * 100, 2),
            "change_points": round(change_points, 2),
            "change_percent": None if change_percent is None else round(change_percent, 2),
        }

    def extract_current_probability(self, market: dict[str, Any]) -> float | None:
        outcomes = self._parse_maybe_json(market.get("outcomes")) or []
        outcome_prices = self._parse_maybe_json(market.get("outcomePrices")) or []

        if isinstance(outcome_prices, list) and outcome_prices:
            if len(outcomes) == len(outcome_prices):
                for index, outcome in enumerate(outcomes):
                    if str(outcome).strip().lower() == "yes":
                        price = self._coerce_float(outcome_prices[index])
                        if price is not None:
                            return round(price * 100, 2)
            first_price = self._coerce_float(outcome_prices[0])
            if first_price is not None:
                return round(first_price * 100, 2)

        return None

    def extract_one_day_change_points(self, market: dict[str, Any]) -> float | None:
        raw_value = self._coerce_float(
            market.get("oneDayPriceChange")
            or market.get("one_day_price_change")
            or market.get("oneDayPriceChangePercent")
        )
        if raw_value is None:
            return None
        if abs(raw_value) <= 1:
            raw_value *= 100
        return round(raw_value, 2)

    def build_market_signal(
        self,
        market: dict[str, Any],
        *,
        use_history_fallback: bool = False,
    ) -> dict[str, Any] | None:
        token_id = self.extract_primary_token_id(market)
        if token_id is None:
            return None

        current_probability = self.extract_current_probability(market)
        change_points = self.extract_one_day_change_points(market)

        if current_probability is not None and change_points is not None:
            start_probability = round(current_probability - change_points, 2)
            if not 0 <= start_probability <= 100:
                start_probability = None
            change_percent = None
            if start_probability not in (None, 0):
                change_percent = round((change_points / start_probability) * 100, 2)

            return {
                "token_id": token_id,
                "start_probability": start_probability,
                "current_probability": current_probability,
                "change_points": change_points,
                "change_percent": change_percent,
            }

        if not use_history_fallback:
            return None

        return self.compute_market_move(market)

    def infer_topic(self, market: dict[str, Any]) -> str:
        text_parts = [
            market.get("question", ""),
            market.get("description", ""),
            market.get("category", ""),
            market.get("subcategory", ""),
        ]
        for event in market.get("events") or []:
            if isinstance(event, dict):
                text_parts.extend(
                    [
                        event.get("title", ""),
                        event.get("category", ""),
                        event.get("subcategory", ""),
                    ]
                )
        haystack = " ".join(str(part).lower() for part in text_parts if part)
        topic_scores: dict[str, int] = {}
        for topic, keywords in self.TOPIC_KEYWORDS.items():
            score = sum(1 for keyword in keywords if self._keyword_in_text(keyword, haystack))
            if score:
                topic_scores[topic] = score

        if topic_scores:
            return max(
                topic_scores.items(),
                key=lambda item: (item[1], -self.topic_priority_rank(item[0])),
            )[0]
        return "other"

    @staticmethod
    def topic_cap(topic: str) -> int:
        return TOPIC_CAPS.get(topic, TOPIC_CAP)

    @staticmethod
    def topic_priority_rank(topic: str) -> int:
        try:
            return PRIORITY_TOPICS.index(topic)
        except ValueError:
            return len(PRIORITY_TOPICS) + 1

    def is_pressing_issue(self, mover: dict[str, Any]) -> bool:
        topic = mover["topic"]
        text = " ".join(
            part.lower()
            for part in [
                mover.get("event") or "",
                mover.get("question") or "",
            ]
            if part
        )

        if any(term in text for term in LOW_SIGNAL_EXCLUSIONS):
            return False

        event_volume = mover.get("eventVolume") or 0.0
        if topic in {"politics", "world", "finance"}:
            return event_volume >= MIN_NEWS_EVENT_VOLUME

        if topic == "tech":
            return event_volume >= MIN_NEWS_EVENT_VOLUME and any(
                term in text for term in PRESSING_TECH_KEYWORDS
            )

        if topic == "crypto":
            return event_volume >= MIN_NEWS_EVENT_VOLUME and any(
                term in text for term in PRESSING_CRYPTO_KEYWORDS
            )

        return False

    def is_article_candidate(self, mover: dict[str, Any]) -> bool:
        topic = mover["topic"]
        text = " ".join(
            part.lower()
            for part in [
                mover.get("event") or "",
                mover.get("question") or "",
            ]
            if part
        )

        if any(term in text for term in LOW_SIGNAL_EXCLUSIONS):
            return False

        if topic == "sports":
            return False

        event_volume = mover.get("eventVolume") or 0.0
        if topic in {"politics", "world", "finance", "crypto", "tech"}:
            return event_volume >= MIN_ARTICLE_EVENT_VOLUME

        if topic == "culture":
            return event_volume >= MIN_ARTICLE_EVENT_VOLUME and not any(
                term in text for term in {"performer of the match", "group stage", "(bo3)"}
            )

        return event_volume >= MIN_ARTICLE_EVENT_VOLUME and abs(mover.get("change_points") or 0.0) >= 5

    def select_article_movers(self, movers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        topic_counts: dict[str, int] = {}
        selected: list[dict[str, Any]] = []

        def try_add(mover: dict[str, Any]) -> bool:
            topic = mover["topic"]
            if topic_counts.get(topic, 0) >= self.topic_cap(topic):
                return False
            topic_counts[topic] = topic_counts.get(topic, 0) + 1
            selected.append(mover)
            return True

        pressing_movers = [mover for mover in movers if self.is_pressing_issue(mover)]
        article_candidates = [mover for mover in movers if self.is_article_candidate(mover)]

        source_movers = list(pressing_movers)
        for mover in article_candidates:
            if mover not in source_movers:
                source_movers.append(mover)

        if not source_movers:
            source_movers = [mover for mover in movers if mover["topic"] in PRIORITY_TOPICS]

        prioritized = sorted(
            source_movers,
            key=lambda item: (
                self.topic_priority_rank(item["topic"]),
                -1 if (item["topic"] in PRIORITY_TOPICS and (item.get("eventVolume") or 0) >= MIN_NEWS_EVENT_VOLUME) else 0,
                -(item.get("eventVolume") or 0.0),
                -abs(item["change_points"]),
            ),
        )
        for mover in prioritized:
            if mover["topic"] not in PRIORITY_TOPICS:
                continue
            try_add(mover)
            if len(selected) >= TOP_RESULTS:
                return selected

        for mover in source_movers:
            if mover in selected:
                continue
            try_add(mover)
            if len(selected) >= TOP_RESULTS:
                break

        # If the stricter editorial pass comes up short, widen carefully so the
        # live feed still feels populated and responsive to current Polymarket moves.
        if len(selected) < TOP_RESULTS:
            broad_candidates = [
                mover
                for mover in movers
                if mover not in selected
                and not any(
                    term in " ".join(
                        part.lower()
                        for part in [mover.get("event") or "", mover.get("question") or ""]
                        if part
                    )
                    for term in LOW_SIGNAL_EXCLUSIONS
                )
            ]
            for mover in broad_candidates:
                try_add(mover)
                if len(selected) >= TOP_RESULTS:
                    break

        if len(selected) < TOP_RESULTS:
            for mover in movers:
                if mover in selected:
                    continue
                selected.append(mover)
                if len(selected) >= TOP_RESULTS:
                    break

        return selected

    @staticmethod
    def movement_word(change_points: float) -> str:
        return "increase" if change_points >= 0 else "decrease"

    @staticmethod
    def likely_word(current_probability: float) -> str:
        return "likely" if current_probability >= 50 else "unlikely"

    def generate_article(self, mover: dict[str, Any], timeframe: str = "24 hours") -> dict[str, str]:
        event_text = mover.get("event") or mover.get("question") or "This market"
        question = mover.get("question") or event_text
        current_probability = float(mover.get("current_probability") or 0.0)
        start_probability = float(mover.get("start_probability") or 0.0)
        change_points = float(mover.get("change_points") or 0.0)
        current_display = f"{current_probability:.0f}%"
        start_display = f"{start_probability:.0f}%"
        abs_change_display = f"{abs(change_points):.0f}"
        direction = self.movement_word(change_points)
        topic = str(mover.get("topic") or "markets").lower()

        context_map = {
            "politics": (
                "Prediction markets are often used by traders and political observers as a live gauge of changing expectations "
                "around elections, legislative fights, and other high-stakes public decisions."
            ),
            "world": (
                "In geopolitics and conflict-related markets, sharp moves can reflect shifting expectations about escalation, "
                "diplomacy, or military developments."
            ),
            "finance": (
                "For macro and market-sensitive questions, these contracts can serve as a real-time signal for how traders are "
                "reassessing the odds of major economic or corporate outcomes."
            ),
            "crypto": (
                "In crypto-related markets, repricing often reflects a mix of sentiment, regulation expectations, and broader "
                "risk appetite across digital assets."
            ),
            "tech": (
                "For technology and AI markets, large moves can signal that traders are rapidly updating expectations around product launches, "
                "benchmarks, or competitive positioning."
            ),
            "culture": (
                "Entertainment and culture markets can move quickly when public attention shifts and traders reassess the odds of a headline-grabbing outcome."
            ),
            "sports": (
                "In sports markets, rapid repricing typically reflects changing expectations around game conditions, player availability, or matchup dynamics."
            ),
        }
        context_sentence = context_map.get(
            topic,
            "Prediction markets can offer a fast-moving picture of how traders are reassessing the odds of a public outcome."
        )

        headline = f"{event_text} now seen as {self.likely_word(current_probability)}"
        body = (
            f"Prediction markets now give {question} a {current_display} probability, "
            f"{'up' if change_points >= 0 else 'down'} from {start_display} {timeframe} ago. "
            f"That marks a {direction} of {abs_change_display} percentage points over the period.\n\n"
            f"{context_sentence} In this case, the move suggests traders are reassessing the likelihood of {question.lower()}.\n\n"
            "The market move does not by itself explain why sentiment changed, but it does show where probability is shifting in real time. "
            "For readers, the key takeaway is not just the latest price, but the speed and scale of the repricing."
        )

        return {
            "headline": headline,
            "body": body,
        }

    def generate_articles_with_claude(
        self,
        movers: list[dict[str, Any]],
        timeframe: str = "24 hours",
    ) -> list[dict[str, str]]:
        story_inputs = []
        for index, mover in enumerate(movers, start=1):
            story_inputs.append(
                {
                    "id": index,
                    "topic": mover.get("topic"),
                    "event": mover.get("event"),
                    "question": mover.get("question"),
                    "current_probability": mover.get("current_probability"),
                    "start_probability": mover.get("start_probability"),
                    "change_points": mover.get("change_points"),
                    "change_percent": mover.get("change_percent"),
                    "event_volume": mover.get("eventVolume"),
                }
            )

        body = {
            "model": CLAUDE_ARTICLE_MODEL,
            "max_tokens": 3200,
            "system": (
                "You are a sharp news editor writing concise prediction-market stories in the style of a clean digital news report. "
                "Write clean, readable article copy in plain markdown. "
                "Focus on what happened in the market, why it matters, and what context a general reader needs. "
                "Do not mention that you are an AI. "
                "Do not invent factual causes beyond cautious market framing. "
                "If context is thin, say the move suggests traders are reassessing odds. "
                "The result should feel like a short reported article, not a template or analyst memo."
            ),
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write article copy for these prediction-market movers.\n"
                        f"Timeframe: {timeframe}\n\n"
                        "Return ONLY valid JSON in this exact shape:\n"
                        '[{"id":1,"headline":"...","body":"..."}]\n\n'
                        "Body requirements:\n"
                        "- 3 short paragraphs\n"
                        "- plain markdown only\n"
                        "- no markdown heading markers\n"
                        "- no bullet list\n"
                        "- paragraph 1 should report the move with the latest and prior probabilities\n"
                        "- paragraph 2 should add neutral context explaining why this market matters in the real world\n"
                        "- paragraph 3 should explain what the repricing signals without overstating certainty\n"
                        "- mention the probabilities and move in natural prose\n"
                        "- explain why the market could matter to a general reader\n"
                        "- write like a news article, not a trading note or template\n\n"
                        f"Stories:\n{json.dumps(story_inputs, indent=2)}"
                    ),
                }
            ],
        }

        payload = self._request_anthropic_json(body)
        text_parts = [part.get("text", "") for part in payload.get("content", []) if part.get("text")]
        if not text_parts:
            raise PolymarketAPIError("Anthropic returned no article text.")

        raw_text = "\n".join(text_parts).strip()
        articles = self._parse_maybe_json(raw_text)
        if not isinstance(articles, list):
            raise PolymarketAPIError("Anthropic article response was not valid JSON.")

        by_id: dict[int, dict[str, str]] = {}
        for article in articles:
            if not isinstance(article, dict):
                continue
            article_id = article.get("id")
            if isinstance(article_id, int):
                by_id[article_id] = {
                    "headline": str(article.get("headline") or ""),
                    "body": str(article.get("body") or ""),
                }

        output: list[dict[str, str]] = []
        for index, mover in enumerate(movers, start=1):
            article = by_id.get(index)
            if article and article["headline"] and article["body"]:
                output.append(article)
            else:
                output.append(self.generate_article(mover, timeframe=timeframe))

        return output

    def extract_story_visuals(self, market: dict[str, Any]) -> dict[str, str | None]:
        events = market.get("events") or []
        primary_event = events[0] if events and isinstance(events[0], dict) else {}
        return {
            "image": self._first_non_empty(
                market.get("image"),
                market.get("icon"),
                primary_event.get("image"),
                primary_event.get("icon"),
            ),
            "icon": self._first_non_empty(
                market.get("icon"),
                primary_event.get("icon"),
                market.get("image"),
                primary_event.get("image"),
            ),
        }


def build_feed_payload(*, write_output: bool = False) -> dict[str, Any]:
    client = PolymarketClient()
    candidate_markets = client.list_markets(
        active=True,
        closed=False,
        order="oneDayPriceChange",
        ascending=False,
        limit=MARKET_DISCOVERY_LIMIT,
    )

    movers = []
    history_lookups = 0
    for market in candidate_markets:
        if not market.get("question"):
            continue
        movement = client.build_market_signal(market, use_history_fallback=False)
        if movement is None and history_lookups < MAX_HISTORY_LOOKUPS:
            movement = client.build_market_signal(market, use_history_fallback=True)
            if movement is not None:
                history_lookups += 1
        if movement is None:
            continue
        events = market.get("events") or []
        primary_event = events[0] if events and isinstance(events[0], dict) else {}
        movers.append(
            {
                "topic": client.infer_topic(market),
                "event": primary_event.get("title"),
                "eventSlug": primary_event.get("slug"),
                "eventVolume": client._coerce_float(primary_event.get("volume")),
                "question": market.get("question"),
                **client.extract_story_visuals(market),
                **movement,
            }
        )

    movers.sort(
        key=lambda item: abs(item["change_points"]),
        reverse=True,
    )
    diversified = client.select_article_movers(movers)

    try:
        articles = client.generate_articles_with_claude(diversified)
    except PolymarketAPIError:
        articles = [client.generate_article(mover) for mover in diversified]
    stories = []
    for index, mover in enumerate(diversified):
        article = articles[index]
        stories.append(
            {
                "id": index + 1,
                "topic": mover["topic"],
                "event": mover["event"],
                "eventSlug": mover["eventSlug"],
                "eventVolume": mover["eventVolume"],
                "question": mover["question"],
                "image": mover["image"],
                "icon": mover["icon"],
                "token_id": mover["token_id"],
                "start_probability": mover["start_probability"],
                "current_probability": mover["current_probability"],
                "change_points": mover["change_points"],
                "change_percent": mover["change_percent"],
                "headline": article["headline"],
                "body": article["body"],
            }
        )

    payload = {
        "stories": stories,
        "meta": {
            "story_count": len(stories),
            "market_discovery_limit": MARKET_DISCOVERY_LIMIT,
            "history_lookups_used": history_lookups,
            "top_results": TOP_RESULTS,
            "source": "polymarket-live",
        },
    }
    if write_output:
        OUTPUT_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    payload = build_feed_payload(write_output=True)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
