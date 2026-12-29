"""Listen for the VPS. The image command is overridden to this module."""

from __future__ import annotations

import sys

from chess_teacher.utils.env_utils import get_optional_env_variable


def main() -> None:
    token = get_optional_env_variable("ENGINE_WORKER_TOKEN").strip()
    if not token:
        print("ENGINE_WORKER_TOKEN is empty", file=sys.stderr)
        raise SystemExit(1)
    # Inside the container. Compose publishes 127.0.0.1:8080 on the host.
    container_bind = "0.0.0.0"  # nosec B104
    host = get_optional_env_variable("ENGINE_WORKER_BIND", container_bind).strip() or container_bind
    raw_port = get_optional_env_variable("ENGINE_WORKER_PORT", "8080").strip() or "8080"
    from chess_teacher.pipelines.neural_network.worker.engine_worker_app import serve

    serve(token, host, int(raw_port))


if __name__ == "__main__":
    from chess_teacher.utils.process_utils import run_script_main

    run_script_main(main)
