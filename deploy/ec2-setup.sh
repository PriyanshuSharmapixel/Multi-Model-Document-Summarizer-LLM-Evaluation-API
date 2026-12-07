#!/usr/bin/env bash
set -euo pipefail

echo "=== Bootstrapping Ubuntu EC2 host for Multi-Model Summarizer API ==="

sudo apt-get update -y
sudo apt-get install -y ca-certificates curl gnupg lsb-release git ufw

# Install Docker Engine + Compose plugin if missing
if ! command -v docker &> /dev/null; then
  sudo install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
  sudo chmod a+r /etc/apt/keyrings/docker.gpg
  echo \
    "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
    $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
    sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
  sudo apt-get update -y
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
  sudo usermod -aG docker "$USER"
fi

# Configure basic firewall
sudo ufw allow OpenSSH
sudo ufw allow 80/tcp
sudo ufw allow 8000/tcp
sudo ufw --force enable

mkdir -p logs reports .cache/huggingface

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example — remember to add your API keys before starting."
fi

echo "Setup complete! Start the stack with:"
echo "  docker compose -f deploy/docker-compose.prod.yml up -d --build"
