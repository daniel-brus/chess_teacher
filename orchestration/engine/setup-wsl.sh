#!/usr/bin/env bash
# Run inside Ubuntu, from this directory, after it lives on the WSL disk.
# Example: sudo bash setup-wsl.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ "$ROOT" == /mnt/* ]]; then
  echo "This directory is on the Windows drive. Copy it to /opt/chess-teacher/engine and run it there." >&2
  exit 1
fi

if [[ ! -f /etc/wsl.conf ]] || ! grep -q 'systemd=true' /etc/wsl.conf; then
  echo "systemd is not enabled. Add this to /etc/wsl.conf, then run: wsl --shutdown" >&2
  echo "[boot]" >&2
  echo "systemd=true" >&2
  exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "Installing Docker engine..."
  curl -fsSL https://get.docker.com | sh
fi
systemctl enable --now docker

if [[ -n "${SUDO_USER:-}" && "$SUDO_USER" != root ]]; then
  sudoers=/etc/sudoers.d/chess-teacher-engine
  printf '%s ALL=(root) NOPASSWD: /usr/bin/docker\n' "$SUDO_USER" > "$sudoers"
  chmod 440 "$sudoers"
  visudo -cf "$sudoers" >/dev/null
fi

if [[ ! -f engine.env ]]; then
  cp engine.env.example engine.env
  chmod 600 engine.env
  echo "Wrote engine.env from the example. Put the real token in it, then run this script again." >&2
  exit 1
fi
chmod 600 engine.env

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "Wrote .env. Set CHESS_TEACHER_TAG to the prod image tag, then run this script again." >&2
  exit 1
fi

docker compose pull
docker compose up -d
docker compose ps
