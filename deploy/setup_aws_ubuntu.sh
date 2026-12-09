#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CURRENT_USER="$(whoami)"

echo "=== 1. Installing Python & system prerequisites ==="
sudo apt-get update -y
sudo apt-get install -y python3-venv python3-pip

echo "=== 2. Creating virtual environment & installing requirements ==="
cd "$APP_DIR"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo "=== 3. Checking .env & running quick unit tests ==="
if [ ! -f "$APP_DIR/.env" ]; then
    echo "ERROR: .env file not found in $APP_DIR! Upload .env before starting the service."
    exit 1
fi
pytest

echo "=== 4. Installing systemd service (tavp-bot) ==="
sudo tee /etc/systemd/system/tavp-bot.service >/dev/null <<EOF
[Unit]
Description=TAVP 79.2% Win-Rate Live Paper Trading Bot
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$CURRENT_USER
WorkingDirectory=$APP_DIR
Environment="PYTHONUNBUFFERED=1"
ExecStart=$APP_DIR/.venv/bin/python $APP_DIR/scripts/run_tavp_paper_trader.py --symbols BTCUSDT,ETHUSDT,SOLUSDT --capital 100
Restart=always
RestartSec=10
StandardOutput=append:$APP_DIR/data/bot.log
StandardError=append:$APP_DIR/data/bot.log

[Install]
WantedBy=multi-user.target
EOF

mkdir -p "$APP_DIR/data"
sudo systemctl daemon-reload
sudo systemctl enable tavp-bot
sudo systemctl restart tavp-bot

echo "=== 5. Done! Checking live service status ==="
sleep 3
sudo systemctl status tavp-bot --no-pager
echo ""
echo "View live logs anytime with: tail -f $APP_DIR/data/bot.log"
