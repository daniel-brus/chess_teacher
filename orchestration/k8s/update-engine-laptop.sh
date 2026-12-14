#!/usr/bin/env bash
# Point the engine laptop at the image this deploy just rolled, then pull it.
# Runs on the VPS. The laptop side is Ubuntu in WSL, reached with Tailscale SSH.
# Windows Tailscale cannot host that SSH server, and Windows 10 cannot mirror
# the tailnet address into WSL. One-time setup is orchestration/engine/setup-tailscale-ssh.sh.
set -euo pipefail

target="${ENGINE_LAPTOP_SSH:-}"
if [[ -z "$target" ]]; then
  echo "==> Engine laptop update skipped (ENGINE_LAPTOP_SSH unset)"
  exit 0
fi

image="${IMAGE:?IMAGE is required}"
tag="${image##*:}"
if [[ ! "$tag" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$ ]]; then
  echo "ERROR: refusing engine image tag: $tag" >&2
  exit 1
fi
if ! command -v tailscale >/dev/null 2>&1; then
  echo "ERROR: tailscale is not installed on the VPS" >&2
  exit 1
fi

remote=$(cat <<EOF
set -euo pipefail
cd /opt/chess-teacher/engine
tmp=\$(mktemp)
if [[ -f .env ]]; then
  grep -v '^CHESS_TEACHER_TAG=' .env > "\$tmp" || true
else
  : > "\$tmp"
fi
printf 'CHESS_TEACHER_TAG=%s\n' '$tag' >> "\$tmp"
mv "\$tmp" .env
sudo -n docker compose pull
sudo -n docker compose up -d
sudo -n docker compose ps
EOF
)
payload=$(printf '%s\n' "$remote" | base64 -w 0)
echo "==> Engine laptop $target -> CHESS_TEACHER_TAG=$tag"
tailscale ssh "$target" -- bash -lc "echo $payload | base64 -d | bash"
