"""Listen for the VPS. The image command is overridden to this module."""

from __future__ import annotations

import sys

from chess_teacher.utils.env_utils import get_optional_env_variable


def main() -> None:
    token = get_optional_env_variable("ENGINE_WORKER_TOKEN").strip()
    if not token:
        print("ENGINE_WORKER_TOKEN is empty", file=sys.stderr)
        raise SystemExit(1)
    host = get_optional_env_variable("ENGINE_WORKER_BIND", "0.0.0.0").strip() or "0.0.0.0"
    raw_port = get_optional_env_variable("ENGINE_WORKER_PORT", "8080").strip() or "8080"
    from chess_teacher.pipelines.neural_network.engine_worker_app import serve

    serve(token, host, int(raw_port))


if __name__ == "__main__":
    main()
