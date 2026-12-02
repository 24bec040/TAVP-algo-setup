"""
Unit Tests for News & Macro Economic Volatility Filter.
"""

import datetime
from src.news.news_filter import NewsFilter, NewsEvent


def test_news_keyword_matching():
    filter_engine = NewsFilter()

    # Security hack
    cat, kw = filter_engine._match_headline("Major DeFi protocol exploited for $50M in flash loan hack")
    assert cat == "SECURITY"
    assert kw in ["exploit", "exploited", "hack"]

    # Regulatory lawsuit
    cat, kw = filter_engine._match_headline("Breaking: SEC lawsuit against leading crypto exchange announced")
    assert cat == "REGULATORY"
    assert kw == "sec lawsuit"

    # Macro CPI / Fed
    cat, kw = filter_engine._match_headline("US CPI inflation prints higher than expected ahead of FOMC meeting")
    assert cat == "MACRO_ECONOMIC"
    assert kw in ["cpi", "fomc"]

    # General noise headline (should not match)
    cat, kw = filter_engine._match_headline("Bitcoin daily price analysis: Traders look at chart patterns")
    assert cat is None
    assert kw is None


def test_news_volatility_freeze_lifecycle():
    filter_engine = NewsFilter(freeze_duration_minutes=30)

    # Initial state: no freeze
    is_frozen, reason = filter_engine.is_freeze_active()
    assert is_frozen is False

    # Simulate triggering freeze
    filter_engine.last_freeze_time = datetime.datetime.now(datetime.timezone.utc)
    filter_engine.freeze_reason = "[SECURITY] Major exchange breach"

    is_frozen, reason = filter_engine.is_freeze_active()
    assert is_frozen is True
    assert "remaining in freeze" in reason

    # Simulate expiration (35 minutes later)
    filter_engine.last_freeze_time = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=35)
    is_frozen, reason = filter_engine.is_freeze_active()
    assert is_frozen is False


def test_news_duplicate_alert_suppression(monkeypatch):
    """Multiple breaking news headlines in the same freeze window should only emit 1 alert."""
    filter_engine = NewsFilter(freeze_duration_minutes=30)
    now_rfc = datetime.datetime.now(datetime.timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
    rss_xml = f"""<?xml version="1.0" encoding="UTF-8" ?>
    <rss version="2.0"><channel>
        <item><title>Major Exchange Hack Reported</title><link>https://example.com/1</link><pubDate>{now_rfc}</pubDate></item>
        <item><title>Fed Rate Hike Fears Hit Crypto</title><link>https://example.com/2</link><pubDate>{now_rfc}</pubDate></item>
    </channel></rss>""".encode("utf-8")

    class FakeResp:
        status_code = 200
        content = rss_xml

    monkeypatch.setattr("src.news.news_filter.requests.get", lambda *a, **kw: FakeResp())
    events = filter_engine.check_news_sync()

    assert len(events) == 1
    assert len(filter_engine.recent_events) >= 2
    assert filter_engine.is_freeze_active()[0] is True
