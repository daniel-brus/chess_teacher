# Remote TensorFlow and Stockfish worker

**Status:** plan. No code yet. The laptop setup in section 6 can start before any of this code exists.

**Branch:** `feature/remote-engine-worker` (from `develop`)

**Last updated:** 2026-12-06

## Problem

Prod is one 4 GB Hetzner node (`ubuntu-4gb-nbg1-1`, about 3815 MB). Streamlit, k3s, and host Postgres (`shared_buffers` 256 MB) already leave roughly 1400–1500 MB free before a job allocates anything. Training refuses to start below 1500 MB free, because loading the hybrid model drops MemAvailable by about 500 MB and the fit floor stays at 1000 MB.

Since the 2 Dec deploy (`main-589919a`) that gate has been skipping fits. Completed models fell from 21 to 4 over equal 3.6-day windows, and nothing has been saved since 3 Dec 03:22 UTC. Pipeline rows still say success, because a memory skip returns normally.

Keras and Stockfish are already isolated in child processes (`StepProcess` / `tf_worker`, `PlayWorker`, and `StockfishEngine` inside `PositionEvalService`). Those children are local subprocesses, so they still consume the VPS. The laptop should run them. Postgres stays on the VPS. Object storage stays on Backblaze.

## Decision

One always-on engine worker on the home laptop, reachable only over Tailscale. It runs the existing `chess_teacher` image (`dockerfile` already installs Stockfish at `/usr/games/stockfish` and TensorFlow via `requirements.txt`) with a different command.

The VPS sends a whole unit of work. The laptop talks to Stockfish and Keras on localhost. A live move is one round trip. An enrichment batch is one round trip. A strength match is one round trip.

The wire format is JSON over HTTPS, with a bearer token. It is not the pickle protocol in `step_process.py`. Pickle is fine for a local stdin pipe and a bad fit for a socket, even on a private tailnet.

When the laptop is unreachable or busy past the timeout, the training pipeline stores `partial` and continues. A skipped fit must show up as an unhealthy run.

## What stays where

| Stay on the VPS | Move to the laptop |
|---|---|
| Streamlit, ingestion, cheap preprocess, Postgres, Redis if used | Keras fit and score (`tf_worker.fit_model`, `score_model`) |
| Backblaze (bucket `chess-teacher`) | Stockfish eval and candidate MultiPV (`PositionEvalService`) |
| FEN eval cache rows in Postgres | Neural play move (`PlayWorker.load` / `choose_move`) |
| Log ingest, maintenance | Strength matches that load `NeuralBaselineBot` (`strength_steps.open_subject`) |
| The 1500 MB gate, until a fit no longer runs here | One Stockfish process for the opponent in those matches |

Stockfish's own footprint is one thread and a 32 MB hash (`STOCKFISH_HASH_MB`). The reason to move it is that play and strength already need it beside the model, and depth-12 enrichment is the long CPU job on the same two VPS cores.

Expected extra delay, laptop doing the whole unit locally, Hetzner Nuremberg to a home connection in the Netherlands:

| Work | Added wait | Why |
|---|---|---|
| One play move | about 20–50 ms, up to about 150 ms on poor Wi-Fi | One tailnet round trip. The 1,000-node search plus Keras is the longer part. |
| Enrichment batch (up to 2000 positions, depth 12 and 50,000-node candidates) | a couple of seconds | One POST of FENs. The searches are minutes. A round trip per FEN would add on the order of a minute per batch. A round trip per legal move would add tens of minutes. |
| Strength match (up to 100 games) | the time to start the job | Games run on the laptop. A round trip per ply would add several minutes of waiting. |

The search time follows the laptop CPU. A recent laptop will often beat this 2-vCPU box. A throttled laptop will not.

## Work units

Version 1 runs one operation at a time. Keras is exclusive: a fit holds the model until it finishes, and play waits or gets a clear `busy` response. Stockfish-only enrichment waits during a fit so the fit does not share RAM with another engine. A later version can overlap a stockfish-only batch with an idle play model. Not in the first cut.

| Op | Caller today | Request | Reply |
|---|---|---|---|
| `health` | any | empty | version, stockfish path, whether a job is running |
| `evaluate_positions` | `PositionEvalService.evaluate_many` | list of `{fen, ply, eval_depth, candidate_nodes}` | same order, eval pawns plus candidate payload. Cache hits never leave the VPS. |
| `fit` | `TrainModelStep` via `tf_worker.fit_model` | presigned GET for parent `.keras` (optional), training batch locator, fit params | metrics JSON, presigned PUT already consumed by the worker for the new `.keras` |
| `score` | score step via `tf_worker` | presigned GET for weights, eval batch locator | metrics JSON |
| `load_model` / `choose_move` / `unload_model` | `ProcessNeuralBot` | model URI as presigned GET on load; FEN plus move stack on each move | UCI and `last_move_analysis`. The model stays loaded until `unload_model` or an idle timeout (30 minutes). |
| `strength_match` | `run_baseline_strength_pipeline` | subject spec, anchor Elo, `n_games`, seed, presigned GET for weights | games and the rating row fields the VPS already writes |

The worker does not get Postgres credentials and does not get a long-lived Backblaze key. The VPS, which already holds those secrets, mints short-lived presigned GET and PUT URLs. Training rows in `ml.baseline_models` / `ml.personal_models` are still inserted by the VPS after the worker returns.

`PositionEvalService` keeps the FEN cache in Postgres. Only cache misses are posted.

## Protocol

- Base URL from `ENGINE_WORKER_URL` (example `https://engine-laptop.tailnet.ts.net`). Empty means local subprocesses, which is the dev default and the test default.
- `ENGINE_WORKER_TOKEN` is a bearer token. The worker rejects any other caller with 401. Generate it once and store it in Doppler `prod` and in the laptop env file. Do not commit it.
- Timeouts: `health` 3 s, `choose_move` 30 s, `evaluate_positions` 30 min, `fit` and `strength_match` 6 h. The training lock is already 6 h.
- Body limit: a batch of FENs is small. Model bytes go to Backblaze, not through this HTTP body.
- One in-flight op. A second call gets `429` with `Retry-After` while the first runs. Callers that can wait (enrichment, training) retry. Play surfaces "engine is busy".
- Logs from the worker stay on the laptop (container stdout). The VPS logs the op name, duration, and error class, not the position list.

## Code layout

The import DAG in `.agents/skills/import-dag/SKILL.md` still applies. The HTTP client must not import TensorFlow or Stockfish.

| Piece | Where | Imports |
|---|---|---|
| Client | `src/chess_teacher/utils/engine_worker/client.py` | stdlib HTTP only. `utils` must not import `pipelines` or `bots`. |
| Server app | `src/chess_teacher/pipelines/neural_network/engine_worker_app.py` | fit, score, and the position-eval implementation. This module is the top of the worker process. |
| Play and strength handlers | called from the server app into `bots` | `pipelines` must not be imported by `bots` in a cycle. `bots` may import `pipelines`. The server lives in `pipelines` and calls `bots`, which is an upward edge. Put the server entry in `scripts/entrypoints/engine_worker.py` instead, and keep route handlers next to the code they call: fit/score under `pipelines/neural_network`, play under `bots`. The script is the only module that imports both. |
| Entrypoint | `scripts/entrypoints/engine_worker.py` | Binds the token and the listen address. Command in the container: `python scripts/entrypoints/engine_worker.py`. |
| Call sites | `scheme_steps.py` (`StepProcess` for `tf_worker`), `fen_eval_cache/service.py`, `bots/process_bot.py`, `bots/strength_steps.py` | If `ENGINE_WORKER_URL` is set, call the client. Otherwise keep today's local child. |

Do not teach `StepProcess` to speak to a socket. Leave the pickle child for local dev.

## Failure looks unhealthy

`WaitForTrainingSlot` currently sets `SKIP_KEY` and returns, and `PipelineStep.execute` records success. For a worker that is down, busy past the timeout, or returns an error:

- Raise a dedicated error from the training step (same family as `FitMemoryError`: non-retryable).
- The training step stays non-critical **or** the pipeline treats this error as partial and still runs `ReleaseTrainingSlot` (`run_if_earlier_step_failed=True` on the release step).
- The pipeline result stored in `platform.pipeline_runs` is `partial`, with the error on the step row.
- Enrichment is different: a down worker fails that preprocess step the way a Stockfish crash does today. Do not silently skip evals.
- Play shows a short message and does not start a local Keras process on the VPS as a fallback. Falling back would put the 500 MB spike back on the node.

A memory skip on the VPS, if the local path is still used in dev, should use this same partial result. Prod with `ENGINE_WORKER_URL` set does not need the 1500 MB pre-check before calling `fit`. Leave the check in place for the local path.

## Laptop, from scratch

The machine is a Windows laptop on the home network. It has to stay awake with the lid closed. Nothing here opens a port on the router.

1. **Power.** Plug it in. Set the power plan so sleep and hibernate are off on AC, and closing the lid does nothing. Windows Update can reboot; that is an outage, and the VPS treats it as `partial`. Pick a weekly window rather than surprise reboots.
2. **Tailscale on Windows.** Install Tailscale, sign in to a tailnet you control, and name the node `engine-laptop`. Disable key expiry for this node, or calendar a reminder. MagicDNS on. Confirm `tailscale ip -4` is a `100.x` address.
3. **WSL2 Ubuntu.** `wsl --install`. Turn on systemd in `/etc/wsl.conf` (`[boot] systemd=true`). In `%UserProfile%\.wslconfig`, give WSL most of the RAM and leave about 2 GB for Windows (`memory=`). This worker is why the laptop exists. Docker Desktop is optional; the engine service should run under WSL systemd so it comes up when nobody is logged into the Windows desktop.
4. **Docker engine inside WSL.** Install Docker engine (not a second Kubernetes). `systemctl enable --now docker`.
5. **The compose file** lives at something like `/opt/chess-teacher/engine/docker-compose.yml` on the WSL filesystem, not under `/mnt/c`, so the image and volumes stay on the Linux disk.

   One service, `engine-worker`:

   - Image: `danielbrus/chess_teacher:<same tag as prod>`. Do not build a second image. Override the command to `python scripts/entrypoints/engine_worker.py`.
   - Env file, mode `0600`, not in git: `ENGINE_WORKER_TOKEN`, `STOCKFISH_PATH=/usr/games/stockfish`, `STOCKFISH_THREADS_PER_ENGINE=1`, `STOCKFISH_HASH_MB=32`. No `POSTGRES_*`, no `S3_*`.
   - Publish `127.0.0.1:8080:8080` only. The container is not on `0.0.0.0`.
   - Restart policy `unless-stopped`.
   - A named volume for `/tmp` weights downloads is enough. No database volume.

6. **Expose it only on the tailnet.** On the Windows Tailscale install: `tailscale serve --bg https / http://127.0.0.1:8080`. `tailscale serve` terminates HTTPS for the tailnet name and does not listen on the LAN. From another tailnet device, `https://engine-laptop.<tailnet>.ts.net/health` answers. From the home Wi-Fi without Tailscale, it does not.
7. **Smoke test before any VPS change.** `health` returns 200 with the token and 401 without it. Then stop the container and confirm the URL fails closed.

The worker code does not have to exist for steps 1–4. Step 5 needs the entrypoint, so bring the laptop up through Tailscale and Docker first, and point compose at the image only once that command is on `develop`.

## VPS networking

Pods already reach Postgres via the node IP. They do not automatically see the host's Tailscale interface.

1. Install Tailscale on the VPS host (the k3s node, not a pod). Name it `chess-teacher-vps`. Same tailnet. `tailscale up` with no subnet routes and no exit node.
2. From the host, `curl` the laptop `health` URL. That proves the tailnet before k3s is involved.
3. From a short-lived pod (`kubectl exec` into `deploy/streamlit` is enough), `curl` the same URL. On single-node k3s this often fails until forwarding accepts the tailscale device:

   - `sysctl net.ipv4.ip_forward=1` (k3s usually sets this).
   - Loose reverse-path filtering on `tailscale0` (`rp_filter=2`). Strict filtering drops the reply to a pod.
   - `iptables` FORWARD accept for input and output on `tailscale0`.

   Persist those in a small systemd unit so a reboot does not silently restore the 1500 MB gate. If the pod still cannot route to `100.x`, do not switch prod to the laptop. A host-local proxy on the node IP is the fallback: pods already use that IP for Postgres, and the proxy dials the laptop over Tailscale. Prefer the direct route. Add the proxy only if step 3 fails.
4. Put `ENGINE_WORKER_URL` and `ENGINE_WORKER_TOKEN` in Doppler `prod` and re-apply the cluster so both Streamlit and the job pods receive them. Until the URL is set, behavior stays local.
5. Confirm with one personal training run and one play move before leaving it on overnight. Watch `MemAvailable` on the VPS during the fit: it should not drop by the Keras 500 MB.

## Phases

Each phase is mergeable on its own. Do not start a phase until the previous one's smoke test has passed.

1. **Client and server skeleton.** `health`, token check, `ENGINE_WORKER_URL` unset in tests. No call site changes.
2. **`evaluate_positions`.** `PositionEvalService` sends cache misses. Enrichment of one account on prod. Roll back by unsetting the URL.
3. **`fit` and `score`.** Presigned GET/PUT. Training step returns `partial` when the worker errors. Prod URL on. Confirm a model row appears and the VPS RSS does not grow by the Keras load.
4. **Play and strength.** `load_model` / `choose_move` / `unload_model`, then `strength_match`. Play must not fall back to an in-pod Keras process.
5. **Laptop runbook.** The steps in section 6, copied into a short comment at the top of the compose file that gets added under `orchestration/` as a template (tokens as placeholders only).

## Out of scope

- The log-ingest changes on `fix/stream-log-ingest`.
- Moving Postgres or Backblaze to the laptop.
- A GPU build of TensorFlow.
- More than one laptop, or a public port forward.
- Lowering `PIPELINE_MIN_FIT_MEM_AVAILABLE_MB`.
