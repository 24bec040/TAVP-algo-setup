"""
CLI Script: Run Latency Benchmark against Delta Exchange.
Measures DNS, TCP, TLS, REST RTT, and WebSocket latency.
Evaluates whether current AWS / cloud instance has sufficient speed for lead-lag maker execution.
"""

import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.settings import DeltaConfig
from src.benchmarks.latency_tester import LatencyTester


def main():
    parser = argparse.ArgumentParser(description="Delta Exchange Latency Benchmark")
    parser.add_argument("--use-india", action="store_true", help="Benchmark Delta India endpoint (default: Global)")
    parser.add_argument("--samples", type=int, default=30, help="Number of latency samples to probe (default: 30)")

    args = parser.parse_args()
    cfg = DeltaConfig(use_india=args.use_india)
    tester = LatencyTester(cfg)

    report = asyncio.run(tester.run_benchmark(num_samples=args.samples))

    print("\n" + "=" * 65)
    print("        DELTA EXCHANGE LATENCY BENCHMARK REPORT")
    print("=" * 65)
    print(f"Target Host:       {report.target_host}")
    print(f"DNS Resolution:    {report.dns_ms:.2f} ms")
    print(f"TCP Handshake:     {report.tcp_ms:.2f} ms")
    print(f"TLS Negotiation:   {report.tls_ms:.2f} ms")
    print("-" * 65)
    print("REST Round-Trip Time (RTT):")
    print(f"  Samples:         {report.rest_ping.sample_count}")
    print(f"  Min:             {report.rest_ping.min_ms:.2f} ms")
    print(f"  p50 (Median):    {report.rest_ping.p50_ms:.2f} ms")
    print(f"  p90:             {report.rest_ping.p90_ms:.2f} ms")
    print(f"  p99:             {report.rest_ping.p99_ms:.2f} ms")
    print(f"  Mean +/- Std:    {report.rest_ping.mean_ms:.2f} +/- {report.rest_ping.std_dev_ms:.2f} ms")
    print("-" * 65)
    print(f"Lead-Lag Viable:   {'YES' if report.is_viable_for_lead_lag else 'NO'}")
    print(f"Verdict:           {report.verdict}")
    print(f"Recommendation:    {report.recommendation}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
