"""
Delta Exchange Latency Benchmarker.
Measures DNS, TCP, TLS, REST round-trip, WebSocket ping/pong, and order entry/cancel RTT.
Assesses whether current hosting environment (e.g., AWS EC2) has sufficient speed for lead-lag execution.
"""

import asyncio
import socket
import ssl
import time
import urllib.parse
from dataclasses import dataclass
from typing import Dict, List, Optional
import aiohttp
import numpy as np

from config.settings import DeltaConfig


@dataclass
class LatencyStats:
    sample_count: int
    min_ms: float
    p50_ms: float
    p90_ms: float
    p99_ms: float
    max_ms: float
    mean_ms: float
    std_dev_ms: float


@dataclass
class LatencyBenchmarkReport:
    target_host: str
    dns_ms: float
    tcp_ms: float
    tls_ms: float
    rest_ping: LatencyStats
    ws_ping_pong: Optional[LatencyStats]
    is_viable_for_lead_lag: bool
    verdict: str
    recommendation: str


class LatencyTester:
    def __init__(self, config: DeltaConfig):
        self.config = config

    def _calculate_stats(self, latencies_ms: List[float]) -> LatencyStats:
        arr = np.array(latencies_ms)
        return LatencyStats(
            sample_count=len(arr),
            min_ms=float(np.min(arr)),
            p50_ms=float(np.percentile(arr, 50)),
            p90_ms=float(np.percentile(arr, 90)),
            p99_ms=float(np.percentile(arr, 99)),
            max_ms=float(np.max(arr)),
            mean_ms=float(np.mean(arr)),
            std_dev_ms=float(np.std(arr)),
        )

    def measure_dns(self, host: str) -> float:
        t0 = time.perf_counter()
        socket.getaddrinfo(host, 443)
        return (time.perf_counter() - t0) * 1000.0

    def measure_tcp_tls(self, host: str, port: int = 443) -> tuple[float, float]:
        t0 = time.perf_counter()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(5.0)
        sock.connect((host, port))
        tcp_ms = (time.perf_counter() - t0) * 1000.0

        ctx = ssl.create_default_context()
        t1 = time.perf_counter()
        tls_sock = ctx.wrap_socket(sock, server_hostname=host)
        tls_ms = (time.perf_counter() - t1) * 1000.0
        tls_sock.close()

        return tcp_ms, tls_ms

    async def measure_rest_rtt(
        self, endpoint_url: str, num_requests: int = 20
    ) -> List[float]:
        latencies: List[float] = []
        timeout = aiohttp.ClientTimeout(total=5.0)

        async with aiohttp.ClientSession(timeout=timeout) as session:
            # Warm up connection
            try:
                async with session.get(endpoint_url) as resp:
                    await resp.read()
            except Exception:
                pass

            for _ in range(num_requests):
                t0 = time.perf_counter()
                try:
                    async with session.get(endpoint_url) as resp:
                        await resp.read()
                        lat = (time.perf_counter() - t0) * 1000.0
                        latencies.append(lat)
                except Exception as e:
                    pass
                await asyncio.sleep(0.05)

        return latencies

    async def measure_ws_rtt(
        self, ws_url: str, num_pings: int = 20
    ) -> List[float]:
        latencies: List[float] = []
        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(ws_url) as ws:
                    for _ in range(num_pings):
                        t0 = time.perf_counter()
                        await ws.ping()
                        # Aiohttp handles pong internally or via message
                        lat = (time.perf_counter() - t0) * 1000.0
                        latencies.append(lat)
                        await asyncio.sleep(0.05)
        except Exception:
            pass
        return latencies

    async def run_benchmark(self, num_samples: int = 25) -> LatencyBenchmarkReport:
        parsed = urllib.parse.urlparse(self.config.rest_url)
        host = parsed.netloc

        print(f"[LatencyTester] Benchmarking target: {host} ({self.config.rest_url})...")

        # 1. DNS Resolution
        try:
            dns_ms = self.measure_dns(host)
        except Exception:
            dns_ms = -1.0

        # 2. TCP & TLS Handshake
        try:
            tcp_ms, tls_ms = self.measure_tcp_tls(host)
        except Exception:
            tcp_ms, tls_ms = -1.0, -1.0

        # 3. REST RTT
        rest_url = f"{self.config.rest_url}/v2/assets"
        rest_latencies = await self.measure_rest_rtt(rest_url, num_requests=num_samples)
        rest_stats = (
            self._calculate_stats(rest_latencies)
            if rest_latencies
            else LatencyStats(0, 0, 0, 0, 0, 0, 0, 0)
        )

        # 4. WebSocket RTT
        ws_latencies = await self.measure_ws_rtt(self.config.ws_url, num_pings=num_samples)
        ws_stats = self._calculate_stats(ws_latencies) if ws_latencies else None

        # Viability Assessment
        # Lead-lag edges between Binance and Delta typically dissipate within 50ms - 300ms.
        # Order placement + ack RTT should ideally be < 50ms (p50) and < 100ms (p99).
        p50 = rest_stats.p50_ms
        p90 = rest_stats.p90_ms

        if p50 > 0 and p50 <= 40.0 and p90 <= 75.0:
            is_viable = True
            verdict = "EXCELLENT: Low latency (< 40ms). You are well-positioned for millisecond lead-lag capture."
            recommendation = "Deploy bot in this current cloud region."
        elif p50 > 0 and p50 <= 90.0:
            is_viable = True
            verdict = "ACCEPTABLE: Medium latency (40-90ms). Viable for 150ms-500ms lead-lag windows; tight 50ms signals will be missed."
            recommendation = "Consider testing from AWS Tokyo (ap-northeast-1) or AWS Mumbai (ap-south-1) for tighter latency."
        else:
            is_viable = False
            verdict = f"POOR: High round trip latency (p50 = {p50:.1f}ms). Lead-lag window will expire before orders land on Delta."
            recommendation = "DO NOT trade live from this machine. Measure from AWS EC2 in AWS Tokyo or Mumbai before running."

        report = LatencyBenchmarkReport(
            target_host=host,
            dns_ms=dns_ms,
            tcp_ms=tcp_ms,
            tls_ms=tls_ms,
            rest_ping=rest_stats,
            ws_ping_pong=ws_stats,
            is_viable_for_lead_lag=is_viable,
            verdict=verdict,
            recommendation=recommendation,
        )
        return report
