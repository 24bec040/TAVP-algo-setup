"""
News & Macro Economic Volatility Filter.
Aggregates breaking global crypto and macroeconomic news from live feeds (CoinDesk, Decrypt, CryptoPanic),
analyzes headline severity and keywords (SEC, Fed, CPI, Hacks, Bankruptcies, Liquidations),
and triggers a Volatility Freeze to protect capital during major market-moving news events.
"""

import asyncio
import datetime
import email.utils
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Set, Tuple
import requests
import xml.etree.ElementTree as ET


@dataclass
class NewsEvent:
    title: str
    source: str
    pub_date: datetime.datetime
    severity: str        # "HIGH", "MEDIUM", "LOW"
    category: str        # "SECURITY", "MACRO_ECONOMIC", "REGULATORY", "GENERAL"
    matched_keyword: str
    url: str


class NewsFilter:
    # High-impact keywords that trigger a Volatility Freeze (30-min pause on new entries)
    HIGH_IMPACT_KEYWORDS = {
        "SECURITY": [
            "hack", "hacked", "exploit", "exploited", "data breach", "stolen", "vulnerability",
            "drained", "compromised", "insolvent", "bankruptcy", "freeze withdrawals"
        ],
        "REGULATORY": [
            "sec lawsuit", "sec sues", "sec charges", "indictment", "arrested", "subpoena",
            "doj", "treasury ban", "banned", "criminal charges", "securities fraud"
        ],
        "MACRO_ECONOMIC": [
            "cpi", "inflation prints", "fomc", "fed rate", "rate hike", "rate cut",
            "jerome powell", "powell speech", "interest rate decision", "tariff", "recession"
        ],
        "MARKET_CRASH": [
            "flash crash", "liquidation cascade", "depeg", "depegged", "death spiral"
        ],
    }

    FEED_URLS = [
        ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
        ("Decrypt", "https://decrypt.co/feed"),
    ]

    def __init__(
        self,
        freeze_duration_minutes: int = 30,
        cryptopanic_api_key: Optional[str] = None,
        poll_interval_seconds: int = 180,  # Check news every 3 minutes
    ):
        self.freeze_duration_minutes = freeze_duration_minutes
        self.cryptopanic_api_key = cryptopanic_api_key or os.getenv("CRYPTOPANIC_API_KEY", "")
        self.poll_interval_seconds = poll_interval_seconds

        self.last_freeze_time: Optional[datetime.datetime] = None
        self.freeze_reason: str = ""
        self.last_alert_time: Optional[datetime.datetime] = None
        self.seen_titles: Set[str] = set()
        self.recent_events: List[NewsEvent] = []
        self.is_running = False
        self._initial_poll_done = False

    def is_freeze_active(self) -> Tuple[bool, str]:
        """Returns (is_active, reason). If True, trading should be paused."""
        if not self.last_freeze_time:
            return False, ""

        now = datetime.datetime.now(datetime.timezone.utc)
        elapsed_min = (now - self.last_freeze_time).total_seconds() / 60.0

        if elapsed_min < self.freeze_duration_minutes:
            remaining = int(self.freeze_duration_minutes - elapsed_min)
            return True, f"{self.freeze_reason} ({remaining}m remaining in freeze)"
        else:
            self.last_freeze_time = None
            self.freeze_reason = ""
            return False, ""

    def trigger_manual_freeze(self, reason: str, duration_minutes: Optional[int] = None) -> None:
        """Manually trigger or extend a freeze (e.g. before FOMC)."""
        duration = duration_minutes or self.freeze_duration_minutes
        self.last_freeze_time = datetime.datetime.now(datetime.timezone.utc)
        self.freeze_reason = f"Manual Freeze: {reason}"

    def check_news_sync(self, max_article_age_minutes: int = 30) -> List[NewsEvent]:
        """Polls live RSS feeds and scans for high-severity breaking headlines.

        Only headlines published within `max_article_age_minutes` (default 30 min)
        trigger an active volatility freeze. Duplicate notifications within an
        active freeze cooldown are suppressed so Telegram isn't spammed 2-3 times
        for the same news cycle.
        """
        new_high_impact: List[NewsEvent] = []
        now = datetime.datetime.now(datetime.timezone.utc)
        already_frozen, _ = self.is_freeze_active()

        for source_name, feed_url in self.FEED_URLS:
            try:
                resp = requests.get(
                    feed_url,
                    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                    timeout=6,
                )
                if resp.status_code != 200:
                    continue

                root = ET.fromstring(resp.content)
                items = root.findall(".//item")

                for it in items[:15]:
                    title_elem = it.find("title")
                    link_elem = it.find("link")
                    pub_elem = it.find("pubDate")

                    title = title_elem.text.strip() if title_elem is not None and title_elem.text else ""
                    link = link_elem.text.strip() if link_elem is not None and link_elem.text else ""
                    pub_str = pub_elem.text.strip() if pub_elem is not None and pub_elem.text else ""

                    norm_title = " ".join(title.lower().split())
                    if not title or norm_title in self.seen_titles:
                        continue

                    self.seen_titles.add(norm_title)

                    # Check publication timestamp
                    article_pub_date = now
                    if pub_str:
                        try:
                            parsed_dt = email.utils.parsedate_to_datetime(pub_str)
                            if parsed_dt.tzinfo is None:
                                article_pub_date = parsed_dt.replace(tzinfo=datetime.timezone.utc)
                            else:
                                article_pub_date = parsed_dt.astimezone(datetime.timezone.utc)
                        except Exception:
                            article_pub_date = now

                    age_minutes = (now - article_pub_date).total_seconds() / 60.0

                    # Classify keywords
                    matched_cat, matched_kw = self._match_headline(title)
                    if matched_cat and matched_kw:
                        event = NewsEvent(
                            title=title,
                            source=source_name,
                            pub_date=article_pub_date,
                            severity="HIGH",
                            category=matched_cat,
                            matched_keyword=matched_kw,
                            url=link,
                        )
                        self.recent_events.append(event)

                        if age_minutes <= max_article_age_minutes:
                            self.last_freeze_time = now
                            self.freeze_reason = f"[{matched_cat}] {title[:60]}..."
                            cooldown_elapsed = (
                                self.last_alert_time is None
                                or (now - self.last_alert_time).total_seconds() / 60.0 >= self.freeze_duration_minutes
                            )
                            if not already_frozen and cooldown_elapsed:
                                new_high_impact.append(event)
                                self.last_alert_time = now
                                already_frozen = True
                                print(f"\n🚨 [BREAKING NEWS FREEZE] {source_name} ({age_minutes:.0f}m ago): {title}")
                                print(f"   Keyword: '{matched_kw}' | Freezing entries for {self.freeze_duration_minutes} minutes.\n")
                            else:
                                print(f"[News Filter] Freeze extended silently ({source_name}, {age_minutes:.0f}m ago): {title[:60]}...")
                        else:
                            print(f"[News Filter] Historical headline noted ({age_minutes:.0f}m old, no freeze): {title[:60]}...")

            except Exception:
                # Silently skip feed blips
                pass

        self._initial_poll_done = True
        return new_high_impact

    def _match_headline(self, title: str) -> Tuple[Optional[str], Optional[str]]:
        """Matches title against high-impact keyword dictionaries."""
        lower_title = title.lower()
        for cat, keywords in self.HIGH_IMPACT_KEYWORDS.items():
            for kw in keywords:
                if kw in lower_title:
                    return cat, kw
        return None, None
