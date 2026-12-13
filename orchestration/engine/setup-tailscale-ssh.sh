#!/usr/bin/env bash
# One-time, inside the engine laptop's Ubuntu. Installs Tailscale there so the
# VPS can SSH in and run docker compose. Leave the Windows Tailscale client in
# place: it still serves https://engine-laptop to the worker port.
set -euo pipefail

if [[ "$(id -u)" -ne 0 ]]; then
  echo "Run as root: sudo bash setup-tailscale-ssh.sh" >&2
  exit 1
fi

if ! command -v tailscale >/dev/null 2>&1; then
  curl -fsSL https://tailscale.com/install.sh | sh
fi

echo "Log this Ubuntu into the same tailnet as the VPS:"
echo "  sudo tailscale up --ssh --hostname=engine-wsl"
echo "From the VPS, after that login succeeds:"
echo "  tailscale ssh <ubuntu-user>@engine-wsl echo ok"
echo "Set Doppler prod ENGINE_LAPTOP_SSH to that same user@engine-wsl."
echo "Docker must run without a password. setup-wsl.sh writes that sudoers rule."
