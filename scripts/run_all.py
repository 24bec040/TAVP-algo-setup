"""
Unified CLI Launcher for the Order Flow & Volume Profile Trading System.
Provides a simple entry point to run backtests, live paper trading, analysis, or test suites.
"""

import argparse
import os
import subprocess
import sys

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))


def run_command(cmd_args):
    """Executes a command within the python environment."""
    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT_DIR
    print(f"\n[Launcher] Running: {' '.join(cmd_args)}\n")
    try:
        subprocess.run(cmd_args, env=env, check=True)
    except KeyboardInterrupt:
        print("\n[Launcher] Process stopped by user.")
    except subprocess.CalledProcessError as e:
        print(f"\n[Launcher] Error: process exited with code {e.returncode}")


def main():
    parser = argparse.ArgumentParser(
        description="Unified System Launcher: Order Flow & Volume Profile Trading System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_all.py vasr-backtest --symbol ALL --days 45
  python scripts/run_all.py vasr-paper --symbols ETHUSDT,BTCUSDT
  python scripts/run_all.py leadlag-paper --duration 120
  python scripts/run_all.py leadlag-analyze
  python scripts/run_all.py test
        """,
    )

    subparsers = parser.add_subparsers(dest="mode", help="Execution mode")

    # 1. VASR Backtest
    p_backtest = subparsers.add_parser("vasr-backtest", help="Run historical VASR backtest")
    p_backtest.add_argument("--symbol", default="ALL", help="Symbol: BTCUSDT, ETHUSDT, SOLUSDT, or ALL")
    p_backtest.add_argument("--days", type=int, default=45, help="Number of historical days (default: 45)")
    p_backtest.add_argument("--min-score", type=int, default=5, help="Minimum setup score (default: 5)")
    p_backtest.add_argument("--capital", type=float, default=100.0, help="Initial capital in USD (default: 100.0)")

    # 1B. TAVP 79% Win-Rate Backtest
    p_tavp_bt = subparsers.add_parser("tavp-backtest", help="Run 79% Win-Rate TAVP backtest")
    p_tavp_bt.add_argument("--symbol", default="ALL", help="Symbol: BTCUSDT, ETHUSDT, SOLUSDT, or ALL")
    p_tavp_bt.add_argument("--days", type=int, default=45, help="Historical days (default: 45)")
    p_tavp_bt.add_argument("--capital", type=float, default=100.0, help="Capital (default: 100.0)")

    # 2. TAVP Live Paper Trader (79.2% WR)
    p_tavp_paper = subparsers.add_parser("tavp-paper", help="Run live 79% Win-Rate TAVP scanner and paper trader")
    p_tavp_paper.add_argument("--symbols", default="BTCUSDT,ETHUSDT,SOLUSDT", help="Comma-separated symbols")
    p_tavp_paper.add_argument("--capital", type=float, default=100.0, help="Account capital (default: 100.0)")
    p_tavp_paper.add_argument("--duration", type=float, default=None, help="Auto-stop duration in seconds (optional)")

    # 2B. VASR Live Paper Trader
    p_vasr_paper = subparsers.add_parser("vasr-paper", help="Run live VASR scanner and paper trader")
    p_vasr_paper.add_argument("--symbols", default="ETHUSDT,BTCUSDT,SOLUSDT", help="Comma-separated symbols")
    p_vasr_paper.add_argument("--capital", type=float, default=100.0, help="Account capital (default: 100.0)")
    p_vasr_paper.add_argument("--min-score", type=int, default=5, help="Min score points (default: 5)")
    p_vasr_paper.add_argument("--duration", type=float, default=None, help="Auto-stop duration in seconds (optional)")

    # 3. Lead-Lag Live Paper Trader
    p_leadlag_paper = subparsers.add_parser("leadlag-paper", help="Run live Lead-Lag Microprice maker paper trader")
    p_leadlag_paper.add_argument("--duration", type=float, default=None, help="Run duration in seconds (default: unlimited)")
    p_leadlag_paper.add_argument("--use-india", action="store_true", help="Connect to Delta Exchange India")

    # 4. Lead-Lag Analysis
    p_leadlag_ana = subparsers.add_parser("leadlag-analyze", help="Run lead-lag cross-correlation and fee gate analysis")

    # 5. Tests
    p_test = subparsers.add_parser("test", help="Run the full automated pytest suite")

    args = parser.parse_args()

    if not args.mode:
        parser.print_help()
        sys.exit(0)

    py_exe = sys.executable

    if args.mode == "vasr-backtest":
        cmd = [
            py_exe,
            os.path.join(SCRIPTS_DIR, "run_vasr_backtest.py"),
            "--symbol", args.symbol,
            "--days", str(args.days),
            "--min-score", str(args.min_score),
            "--capital", str(args.capital),
        ]
        run_command(cmd)

    elif args.mode == "tavp-backtest":
        cmd = [
            py_exe,
            os.path.join(SCRIPTS_DIR, "run_tavp_backtest.py"),
            "--symbol", args.symbol,
            "--days", str(args.days),
            "--capital", str(args.capital),
        ]
        run_command(cmd)

    elif args.mode == "tavp-paper":
        cmd = [
            py_exe,
            os.path.join(SCRIPTS_DIR, "run_tavp_paper_trader.py"),
            "--symbols", args.symbols,
            "--capital", str(args.capital),
        ]
        if args.duration:
            cmd.extend(["--duration-sec", str(args.duration)])
        run_command(cmd)

    elif args.mode == "vasr-paper":
        cmd = [
            py_exe,
            os.path.join(SCRIPTS_DIR, "run_vasr_paper_trader.py"),
            "--symbols", args.symbols,
            "--capital", str(args.capital),
            "--min-score", str(args.min_score),
        ]
        if args.duration:
            cmd.extend(["--duration-sec", str(args.duration)])
        run_command(cmd)

    elif args.mode == "leadlag-paper":
        cmd = [
            py_exe,
            os.path.join(SCRIPTS_DIR, "run_paper_trader.py"),
        ]
        if args.duration:
            cmd.extend(["--duration-sec", str(args.duration)])
        if args.use_india:
            cmd.append("--use-india")
        run_command(cmd)

    elif args.mode == "leadlag-analyze":
        cmd = [py_exe, os.path.join(SCRIPTS_DIR, "run_lead_lag_analysis.py")]
        run_command(cmd)

    elif args.mode == "test":
        cmd = [py_exe, "-m", "pytest", "-v"]
        run_command(cmd)


if __name__ == "__main__":
    main()
