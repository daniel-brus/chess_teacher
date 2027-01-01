# Remote TensorFlow and Stockfish worker

**Status:** code on `feature/remote-engine-worker`. The laptop steps are still manual. Prod stays on local engines until `ENGINE_WORKER_URL` is set.

**Branch:** `feature/remote-engine-worker` (from `develop`)

**Last updated:** 2026-12-06

## Problem

Prod is one 4 GB Hetzner node (`ubuntu-4gb-nbg1-1`, about 3815 MB). Streamlit, k3s, and host Postgres (`shared_buffers` 256 MB) already leave roughly 1400–1500 MB free before a job allocates anything. Training refuses to start below 1500 MB free, because loading the hybrid model drops MemAvailable by about 500 MB and the fit floor stays at 1000 MB.

Since the 2 Dec deploy (`main-589919a`) that gate has been skipping fits. Completed models fell from 21 to 4 over equal 3.6-day windows, and nothing has been saved since 3 Dec 03:22 UTC. Pipeline rows still say success, because a memory skip returns normally.

Keras and Stockfish are already isolated in child processes (`StepProcess` / `tf_worker`, `PlayWorker`, and `StockfishEngine` inside `PositionEvalService`). Those children are local subprocesses, so they still consume the VPS. The laptop should run them. Postgres stays on the VPS. Object storage stays on Backblaze.

## Decision

One always-on engine worker on the home laptop, reachable only over Tailscale. It runs the existing `chess_teacher` image (`dockerfile` already installs Stockfish at `/usr/games/stockfish` and TensorFlow via `requirements.txt`) with a different command.

The VPS sends a whole unit of work. The laptop talks to Stockfish and Keras on localhost. A live move is one round trip. A long job (an enrichment chunk, a fit, a score, a strength match) is a short submit plus polls, not one HTTP response held open for the whole search. A home NAT drops a silent TCP flow after a few minutes, including a WireGuard mapping with no packets. Polls every 15 seconds keep that mapping warm, and they are how a lost response is recovered.

The control messages are JSON over HTTPS, with a bearer token. That is not the pickle protocol in `step_process.py`. Pickle stays off the socket. The training batch is still a pickle blob, written by the VPS to Backblaze and read back by the worker. That is the same trust as the local stdin pipe: the VPS produced the bytes, the worker consumes them. `TrainingDatum` is too wide for a JSON schema in this project. Metrics in the job result are JSON.

When a fit was warranted and did not finish, the training pipeline stores `partial` and continues. A skipped fit must show up as an unhealthy run. "Not enough new moves" stays a normal success.

## What stays where

| Stay on the VPS | Move to the laptop |
|---|---|
| Streamlit, ingestion, cheap preprocess, Postgres, Redis if used | Keras fit and score (`tf_worker.fit_model`, `score_model`) |
| Backblaze (bucket `chess-teacher`) | Stockfish eval and candidate MultiPV (`PositionEvalService`) |
| FEN eval cache rows in Postgres | Neural play move (`PlayWorker.load` / `choose_move`) |
| Log ingest, maintenance | Strength matches that load `NeuralBaselineBot` (`strength_steps.open_subject`) |
| The Postgres training slot, on every path | One Stockfish process for the opponent in those matches |
| The 1500 MB gate, on the local path only | |

The training slot still serializes fits. The worker refusing a second fit is a backstop, not a replacement. Two pipeline runs must not both upload a batch and poll for an hour. When `ENGINE_WORKER_URL` is set, skip the MemAvailable pre-check. Leave the check in place for the local path.

Stockfish's own footprint is one thread and a 32 MB hash (`STOCKFISH_HASH_MB`). The reason to move it is that play and strength already need it beside the model, and depth-12 enrichment is the long CPU job on the same two VPS cores. `NeuralBaselineBot` already holds its own Stockfish for the whole game, so a loaded play session is a Keras model plus one engine, even between moves.

Expected extra delay, laptop doing the compute locally, Hetzner Nuremberg to a home connection in the Netherlands:

| Work | Added wait | Why |
|---|---|---|
| One play move | about 20–50 ms, up to about 150 ms on poor Wi-Fi | One tailnet round trip. The 1,000-node search plus Keras is the longer part. |
| Enrichment chunk (200 to 2000 positions, depth 12 and 50,000-node candidates) | a few seconds per chunk | One submit, then polls every 5 s. A round trip per FEN would add on the order of a minute per batch. A round trip per legal move would add tens of minutes. |
| Strength match (up to 100 games) | the time to start the job, then 15-second polls | Games run on the laptop. A round trip per ply would add several minutes of waiting. |

The search time follows the laptop CPU. A recent laptop will often beat this 2-vCPU box. A throttled laptop will not.

## How many requests

Any number of HTTP requests from the VPS. The bearer token and the tailnet are the trust boundary. A second connection does not widen it. Health checks and job polls are always accepted. Callers do not share a global "one request at a time" lock, and they do not retry on `429`.

What is limited is which child processes may run. The HTTP process loads neither TensorFlow nor a long-lived engine. It admits work from one hardcoded list. Handlers do not grow their own locks.

Strength is its own lane. A live game holds one model and answers one move at a time. A fit updates weights and does not play. A strength match does neither of those: `run_baseline_strength_pipeline` plays up to 100 games of one subject (often `NeuralBaselineBot`) against a Stockfish anchor and returns the games for the VPS to store. One model stays loaded for the whole match. That is a third caller, with its own child, spawned by module name so `pipelines` does not import `bots`.

`fit`, `score`, and `score_weights` share the train lane. They already share one child and the Postgres slot. `score_weights` is the parent-baseline score. Leaving it in the pod would load Keras on the VPS during promotion. `load_model` takes the play lane. `choose_move` and `unload_model` use that held child. They do not ask for a second one. `evaluate_positions` is Stockfish only.

| Lane | Ops | Cap | Child | When the cap is full |
|---|---|---|---|---|
| `play` | `load_model`, `choose_move`, `unload_model` | 1 | Keras + Stockfish | `busy` |
| `train` | `fit`, `score`, `score_weights` | 1 | Keras | queue |
| `strength` | `strength_match` | 1 | Keras + Stockfish | queue |
| `evaluate` | `evaluate_positions` | 1 | Stockfish | queue |

Admission checks that lane's cap and nothing else. A fit, a strength match, a live game, and one enrichment chunk may all run. A second job of the same lane waits or, for play, gets `busy`. There is no shared Keras budget. Lanes would only compete if one existed.

One process hosts one lane. One process hosts one model. Keras is a poor fit for two threads in one interpreter, and the memory comes back to the OS only when that process exits. Raising a cap is a one-line change in this list. Version 1 does not.

All four at once is about 3 GB. The play model and the strength model are about 500 MB each, each with a 32 MB Stockfish. The fit is the heavy child: loading it drops MemAvailable by about 500 MB, and the fit step used to require another 1000 MB free. Enrichment adds one more Stockfish thread. WSL is given most of the laptop for that sum. The 4 GB VPS cannot hold one fit beside a model, which is why the work moved. The lanes still share the CPU. A live move can get slower while a fit, a 100-game match, and a depth-12 chunk are all running. That is a timeout risk on a throttled laptop, and it is not a reason to make the lanes wait on each other. The one-chunk cap on `evaluate` is what keeps a move from competing with several of those searches.

The eval child keeps its Stockfish engines warm between chunks. Engines stop after 2 idle minutes and the child exits after 5. A failed engine is replaced and its position retried once.

Each `evaluate_positions` request names the expected engine version (`STOCKFISH_ENGINE_NAME`, for example `stockfish-19`), and the reply reports the version that ran. A mismatch, or an older worker that reports none, fails the enrichment step. Pull the matching laptop image to recover.

Unload the play model when the game ends. The 30-minute idle timeout is only the backstop for a session that never calls `unload_model`. An abandoned game blocks the next play session. It does not block a fit, a strength match, or enrichment.

## Work units

| Op | Caller today | Request | Reply |
|---|---|---|---|
| `health` | any | empty | build id, stockfish path, which slots are held |
| `evaluate_positions` | `PositionEvalService.evaluate_many` | a chunk of 200 to 2000 `{fen, ply, eval_depth, candidate_nodes}` | job id, then eval pawns plus candidate payload. Cache hits never leave the VPS. |
| `fit` | `TrainModelStep` via `tf_worker.fit_model` | presigned GET for parent `.keras` (optional), presigned GET for the training-batch pickle, presigned PUT for the new `.keras`, fit params | job id, then metrics JSON. The worker consumes the PUT itself. |
| `score` / `score_weights` | score steps via `tf_worker` | presigned GET for weights, presigned GET for the eval-batch pickle | job id, then metrics JSON |
| `load_model` / `choose_move` / `unload_model` | `ProcessNeuralBot` | presigned GET on load; FEN plus move stack on each move | synchronous. UCI and `last_move_analysis`. The model stays loaded until `unload_model` or the idle timeout. |
| `strength_match` | `run_baseline_strength_pipeline` | subject spec, anchor Elo, `n_games`, seed, presigned GET for weights | job id, then games and the rating row fields the VPS already writes |

The worker does not get Postgres credentials and does not get a long-lived Backblaze key. The VPS, which already holds those secrets, mints short-lived presigned GET and PUT URLs. The PUT key includes the pipeline run id, so a retry after a lost poll finds the object that already landed instead of fitting again. Submit takes the same run id as an idempotency key and returns the existing job. Training rows in `ml.baseline_models` / `ml.personal_models` are still inserted by the VPS after the job succeeds.

`PositionEvalService` keeps the FEN cache in Postgres. Only cache misses are posted. Chunks start at 200 positions and adapt toward about two minutes of search, up to 2000 positions and 1.5 MB of request body. That keeps a dropped job to minutes of search on a slow worker.

## Protocol

- Base URL from `ENGINE_WORKER_URL` (example `https://engine-laptop.tailnet.ts.net`, or the host proxy URL in the VPS section). Empty means local subprocesses, which is the dev default and the test default.
- `ENGINE_WORKER_TOKEN` is a bearer token. The worker rejects any other caller with 401. Generate it once and store it in Doppler `prod` and in the laptop env file. Do not commit it.
- `health` returns the build id baked into the image. The client refuses a `fit` or `score` when that id differs from its own. A stale laptop image would otherwise look like a down worker and mark every run `partial`.
- Synchronous timeouts: `health` 3 s, `choose_move` / `load_model` / `unload_model` 30 s. Long ops return a job id immediately. The client polls every 5 s for `evaluate_positions` and every 15 s otherwise. The client waits up to 30 min for one enrichment chunk and the worker stops it after 28 min. Deadlines stay 6 h for `fit` and `strength_match`. The pipeline lock is already 6 h. The training slot goes stale after 3 h and the wait limit is 4 h.
- Body limit: control JSON only. Model bytes and batch pickles go to Backblaze. Presigned GET and PUT URLs must outlive the worker deadline. The worker downloads at the start and uploads at the end, and it has no Backblaze credentials to mint a fresh URL. A one-hour URL expires during a long fit.
- `busy` is a fast response when a second play session wants a model, or when the worker is down. A fit does not produce it. It is not a timeout and not a `429` for the caller to sleep through.
- Logs from the worker stay on the laptop (container stdout). The VPS logs the op name, duration, and error class, not the position list.

## Code layout

The import DAG in `.agents/skills/import-dag/SKILL.md` still applies. The HTTP client must not import TensorFlow or Stockfish.

| Piece | Where | Imports |
|---|---|---|
| Client | `src/chess_teacher/utils/engine_worker/client.py` | stdlib HTTP only. `utils` must not import `pipelines` or `bots`. |
| Lane table | next to the server app | The list above: lane name, ops, cap, child kind, `busy` or queue. Admission is one function over that list. |
| Server app | `src/chess_teacher/pipelines/neural_network/engine_worker_app.py` | HTTP, the job table, and the `evaluate` lane. It does not import TensorFlow. |
| Keras children | spawned by module name, same as `StepProcess` today | `tf_worker` for the `train` lane. `play_worker` for the `play` lane. A strength module for the `strength` lane. The server starts one when the lane admits it. |
| Entrypoint | `scripts/entrypoints/engine_worker.py` | Binds the token and the listen address. Command in the container: `python scripts/entrypoints/engine_worker.py`. It does not import `bots` and `pipelines` together. |
| Call sites | `scheme_steps.py` (`StepProcess` for `tf_worker`), `fen_eval_cache/service.py`, `bots/process_bot.py`, `bots/strength_steps.py` | If `ENGINE_WORKER_URL` is set, call the client. Otherwise keep today's local child. |

Do not teach `StepProcess` to speak to a socket. Leave the pickle child for local dev.

## Failure looks unhealthy

`WaitForTrainingSlot` currently sets `SKIP_KEY` and returns, and `PipelineStep.execute` records success. Keep that path for "not enough new moves" and for an empty batch. Those rounds did not owe a fit.

When a fit was warranted and did not finish (local memory gate, slot wait exceeded, worker down, build-id mismatch, `busy` is not used for training, worker error, lost job after the deadline):

- Do not record a candidate and do not advance the training cursor.
- Release the training slot. `ReleaseTrainingSlot` already has `run_if_earlier_step_failed=True`.
- `TrainModel` stays critical, so `skip_until_flagged` still skips `RecordCandidate` and `AdvanceTrainingCursor`. A non-critical `TrainModel` would fall through into those steps.
- Store the pipeline result as `partial`, with the error on the step row. Today a critical failure is stored as `failure`. This error family (`FitMemoryError` and a sibling for the worker) is the exception: non-retryable, and the run result is `partial`.
- Stockfish-only work falls back to the VPS when the worker is unreachable. Keras work does not fall back, even if MemAvailable looks fine that day.
- `evaluate_positions` is the Stockfish case. An unreachable worker computes that chunk with local Stockfish and writes the cache. Log the fallback. A reachable worker that crashes or returns an error still fails the step, and that chunk is not cached. `busy` is not a fallback either. The laptop lane is full, so the chunk waits there.
- Play's candidate engine and the strength-match opponent stay inside their Keras child. They are not split onto the VPS. When the play lane is unreachable, a new game can start as `StockfishBot`. A game already in progress stops, instead of changing opponent on the next move. `busy` is still a short message. Strength, `fit`, `score`, and `score_weights` have no fallback.

There is no fallback from a set `ENGINE_WORKER_URL` to a local fit. A broken route is `partial`, not a return to the memory skip.

## Laptop, from scratch

The machine is a Windows laptop on the home network. It has to stay awake with the lid closed. Nothing here opens a port on the router.

1. **Power.** Plug it in. Set the power plan so sleep and hibernate are off on AC, and closing the lid does nothing. Windows Update can reboot; that is an outage, and the VPS treats it as `partial`. Pick a weekly window rather than surprise reboots.
2. **Tailscale on Windows.** Install Tailscale, sign in to a tailnet you control, and name the node `engine-laptop`. Disable key expiry for this node, or calendar a reminder. MagicDNS on. Confirm `tailscale ip -4` is a `100.x` address.
3. **WSL2 Ubuntu.** `wsl --install`. Turn on systemd in `/etc/wsl.conf` (`[boot] systemd=true`). On Windows 10, do not set `networkingMode=mirrored` (it falls back to NAT) and set `guiApplications=false` (WSLg otherwise loops on a missing DLL). `orchestration/engine/setup-windows.ps1` writes `%UserProfile%\.wslconfig` with `memory=6GB` for an 8 GB machine. Windows `127.0.0.1:8080` still reaches a container published on WSL `127.0.0.1` once the container is up.
4. **Start WSL at logon.** Windows 10 cannot keep WSL running from a session-0 startup task. `setup-windows.ps1` registers an interactive logon task: `wsl.exe -d Ubuntu --exec sleep infinity`. The console window is that process. Closing it stops Ubuntu.
5. **Docker engine inside WSL.** Install Docker engine (not a second Kubernetes). `systemctl enable --now docker`.
6. **The compose file** lives at something like `/opt/chess-teacher/engine/docker-compose.yml` on the WSL filesystem, not under `/mnt/c`, so the image and volumes stay on the Linux disk.

   One service, `engine-worker`:

   - Image: `danielbrus/chess_teacher:<same tag as prod>`. Do not build a second image. Override the command to `python scripts/entrypoints/engine_worker.py`. When prod moves tags, pull that tag on the laptop before the VPS rolls. The client refuses a build-id mismatch, so the laptop has to be on the new image first.
   - `engine.env`, mode `0600`, not in git. Copy `engine.env.example`. No `POSTGRES_*`, no `S3_*`. The image tag is not in this file.
   - `.env`, next to the compose file, sets `CHESS_TEACHER_TAG` to the prod tag (`vX.Y.Z`). Compose does not read `engine.env` for that substitution. `setup-wsl.sh` pulls and starts the container.
   - Publish `127.0.0.1:8080:8080` only. The container is not on `0.0.0.0`.
   - Restart policy `unless-stopped`.
   - A named volume for `/tmp` weights downloads is enough. No database volume.

7. **Expose it only on the tailnet.** From Windows, `curl http://127.0.0.1:8080/health` must succeed before Tailscale is pointed at it. Then, on the Windows Tailscale install: `tailscale serve --bg https / http://127.0.0.1:8080`. `tailscale serve` terminates HTTPS for the tailnet name and does not listen on the LAN. From another tailnet device, `https://engine-laptop.<tailnet>.ts.net/health` answers. From the home Wi-Fi without Tailscale, it does not.
8. **Smoke test before any VPS change.** `health` returns 200 with the token and 401 without it, and the body includes the build id. Then stop the container and confirm the URL fails closed.

The worker code does not have to exist for steps 1–5. Step 6 needs the entrypoint, so bring the laptop up through Tailscale and Docker first, and point compose at the image only once that command is on `develop`.

## VPS networking

Pods already reach Postgres via the node IP. They do not automatically see the host's Tailscale interface. k3s rewrites iptables on restart, so a hand-written FORWARD rule on `tailscale0` is the path that disappears. Use a host-local proxy instead. Pods already use the node IP for Postgres. The proxy dials the laptop over Tailscale.

1. Install Tailscale on the VPS host (the k3s node, not a pod). Name it `chess-teacher-vps`. Same tailnet. `tailscale up` with no subnet routes and no exit node.
2. From the host, `curl` the laptop `health` URL. That proves the tailnet before k3s is involved.
3. Set Doppler `prod` `ENGINE_WORKER_UPSTREAM` to `https://engine-laptop.<tailnet>.ts.net` and deploy. `apply.sh` installs `engine-worker-proxy.service`, bound to `POSTGRES_HOST:18080`, forwarding to that URL. It does not set `ENGINE_WORKER_URL`. The bearer token is still checked by the worker. The proxy does not add an auth bypass. Do not open port 18080 in the Hetzner firewall.
4. From a short-lived pod (`kubectl exec` into `deploy/streamlit` is enough), `curl` the proxy `health` URL. Do not switch prod until that succeeds. Direct pod routing to `100.x` (`rp_filter=2`, FORWARD on `tailscale0`) is optional and is not the setup this plan depends on.
5. Put `ENGINE_WORKER_URL` and `ENGINE_WORKER_TOKEN` in Doppler `prod` and re-apply the cluster so both Streamlit and the job pods receive them. Until the URL is set, behavior stays local.
6. Confirm with one personal training run and one play move before leaving it on overnight. Watch `MemAvailable` on the VPS during the fit: it should not drop by the Keras 500 MB.

## Phases

Each phase is mergeable on its own. Do not start a phase until the previous one's smoke test has passed.

1. **Client and server skeleton.** `health` with build id, token check, submit and poll with no real ops. `ENGINE_WORKER_URL` unset in tests. No call site changes.
2. **`evaluate_positions`.** `PositionEvalService` sends cache misses in chunks of 200 to 2000, as jobs. An unreachable worker falls back to local Stockfish for that chunk. Enrichment of one account on prod. Roll back by unsetting the URL.
3. **`fit` and `score`.** Presigned GET/PUT, batch pickle, PUT key and submit idempotency from the pipeline run id. Client refuses a build-id mismatch. `TrainModel` errors in this family store `partial` and still release the slot. Remote path skips the 1500 MB pre-check and keeps the slot. Prod URL on, after the laptop image is pulled. Confirm a model row appears and the VPS RSS does not grow by the Keras load.
4. **Play and strength.** The `play` and `strength` lanes. A game, a fit, and a strength match may all run. A second play session gets `busy`. An unreachable worker can start a new game as Stockfish. It does not load Keras in the pod, and it does not switch an in-progress neural game. Strength has no fallback. Unload on game end.
5. **Laptop runbook.** The laptop and VPS-proxy steps, copied into a short comment at the top of the compose file that gets added under `orchestration/` as a template (tokens as placeholders only).

## Out of scope

- The log-ingest changes on `fix/stream-log-ingest`.
- Moving Postgres or Backblaze to the laptop.
- A GPU build of TensorFlow.
- More than one laptop, or a public port forward.
- Lowering `PIPELINE_MIN_FIT_MEM_AVAILABLE_MB`.
- Raising a lane cap above 1.
- A JSON schema for `TrainingDatum`.
