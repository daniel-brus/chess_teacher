# ML training roadmap — baseline + personalized bots

**Status:** Phases 1–5 play selection are on `develop`. Phase 4 wires one baseline train-and-promote into the nightly job and one personal train-and-promote into the daily user pipeline. `AssignGameSplitsStep` is the last step of preprocessing. E16 and E18 are still open. **Maia board path CLOSED** (shallow hybrid wins). **Next:** Phase 5 Slice A — hybrid update rule.

**Audience:** humans and coding agents working on `src/chess_teacher/pipelines/neural_network/`

**Last updated:** 2026-11-04 (Maia closed; Phase 5 update-rule kickoff)

---

## North star — production-ready orchestrated training

Phases 1–3 are **offline proof**. Phase 4 is the **deliverable you orchestrate** on the platform (same shape as today: train entrypoint → promote entrypoint → catch-up ops).

**End state (Phase 4+):**

| Job | Orchestrated entrypoint | Behaviour |
|-----|-------------------------|-----------|
| Incremental baseline train | `scripts/entrypoints/baseline_training.py` | Next **unprocessed registry-train** batch; exclude val/test; finetune parent; log stratified metrics to MLflow |
| Promote candidate | `scripts/entrypoints/baseline_promotion.py` | Score on **fixed registry val**; disagree guardrail; replace random eval |
| Catch up backlog | `scripts/ops/baseline_train_until_caught_up.py` | Same train/promote logic as above (registry-train queue) |
| User finetune (later) | new entrypoint / pipeline step | Same hash registry: user∩train / user∩val; optional recency **weights**; parent baseline |

Offline **ops siblings** (`offline_baseline_*`, `offline_user_*`) must behave like production **before** Phase 4 wires them in — Phase 4 is a port, not a redesign.

```mermaid
flowchart LR
  P1["Phases 1–3\nlibrary + tools/ops + notebook"] --> P2["Phase 4\nentrypoints + orchestration"]
  P2 --> P3["Phase 5\nproduct polish"]
```

---

## Design assumptions (agreed)

These choices simplify the roadmap; revisit only if metrics or product needs change.

| Topic | Assumption |
|-------|------------|
| **User overlap train/val** | Acceptable for platform baseline. A few moves per user in val do not reveal full style; signal comes from aggregate volume. |
| **Game-level split** | Required — never split moves within the same game. |
| **Offline sample size** | Small `--limit` runs are smoke tests only. Serious comparisons need **≥10k moves** (preferably more val games, e.g. hundreds). |
| **Incremental production training** | Consume **unprocessed registry-train** batches (processed-flag queue), not a time-based train/val design. |
| **Recency (baseline)** | Optional **sample weights** within each new **registry-train** batch; never redefine train/val by time. |
| **Recency (user bots)** | Optional strong recency **sample weights** on that user's **registry-train** moves only. Val = hash-registry val for that account. |
| **Baseline capacity** | Shared trunk must grow as platform user diversity grows — enables effective per-user finetune later (wider/deeper ≠ per-user input dims). |
| **Input features** | Separate hypothesis: richer **cues** per position (phase-specific structure, etc.) — investigate before feat version bump. |
| **Existing `baseline_models` (v50 / v51, ~2026-08)** | **POC only.** Deletable. Do **not** spend on `--full-val` or artifact archaeology vs those URIs. Optional cheap `--train-inline` vs production on the same `--limit` slice is nice-to-have, never a gate. New work is ranked on **registry val vs itself**. Phase 4 starts a **fresh** train/promote chain. |

---

## Incremental training vs held-out eval (important)

**Train/val/test partition is always the hash registry.** Catch-up / incremental learning advances work on **registry-train** only (e.g. `already_processed_*` queue, `fetch_unprocessed_train_batch`). Never redefine buckets by `end_time`.

```
unprocessed registry-train moves >= MIN_NEW_MOVES
  → fetch next train batch (cap MAX_MOVES)
  → finetune from parent weights
  → mark those train games processed
```

Frozen **registry val** scores every candidate the same way (promotion-quality metric). Optional recency is **sample weight** inside a train batch only.

| Concern | Mechanism | Purpose |
|---------|-----------|---------|
| **Incremental learning** | Unprocessed **registry-train** queue + parent weights | Model adapts as new train games arrive |
| **Honest offline metrics** | Persistent game hash → val / test | Generalization to held-out games never trained on |
| **Emphasize latest within a batch** | Optional recency sample weights | Within one train batch, weight newer `end_time` higher — does **not** choose val |

**Offline experiments** should mirror that: fixed registry val; catch-up rounds = successive registry-train batches; eval val each round.

Do **not** conflate “val must be future games” with “training must be incremental.” Hash registry owns the former; processed-train queue owns the latter.

---
## Purpose

This document captures the agreed phased plan for:

1. Fixing train / validation / test hygiene as baseline training matures
2. Improving baseline model quality (features, capacity) with honest metrics
3. Building **personalized user bots** on top of baseline models
4. Adding **recency bias** for user finetune (not baseline)
5. Delivering a **production-ready, orchestratable** training + promotion routine (Phase 4)

During **Phases 1–3**, implement **library code** under `pipelines/neural_network/` plus **thin scripts** under `scripts/tools/` and `scripts/ops/`. Do **not** wire new logic into `run_baseline_training_pipeline()` / `run_baseline_promotion_pipeline()` until Phase 4.

**Split assignment:** `AssignGameSplitsStep` is the last step of `run_preprocessing_pipeline()`. There is no standalone split pipeline. See [Pipeline consolidation](#pipeline-consolidation-phase-4).

---

## Experimental questions (what each phase must answer)

Use **registry val** + stratified metrics unless noted. Primary success metric for style work: **`top1_sf_disagree`**.

### Baseline — measurement & splits (Phase 1 / 1b) ✅

| # | Question | How we know |
|---|----------|-------------|
| E1 | Do game-level splits give stable, reproducible val sets? | Same `split_version` → same val games across runs |
| E2 | Are stratified metrics computable and sensible? | agree_t1 ≥ disagree_t1 typically; counts in split summary |

**Reference run (trusted for relative compares, not locked HPs):** `--limit 10000`, cold 128/64, 3 epochs, registry val `disagree_t1≈0.20`.

### Baseline — tuning & comparison (Phase 2a)

| # | Question | How we know |
|---|----------|-------------|
| E3 | What epoch count minimizes val loss without overfitting train? | **Justified pick `20`.** Grid 3–20 on `--limit 10000` (32 val games): `disagree_t1` still climbing (3: 0.20 → 20: 0.265); va_loss still falling; train–val top1 gap modest (0.008 at 20). No plateau. Revisit in 2b if larger val or replay disagrees. |
| E4 | *(optional)* Cheap sanity: new cold train vs POC production URI on the **same `--limit` val slice** | Done informational: inline@20 vs v50, `disagree_t1 +0.057` on 32-game slice. **Not a gate.** Skip `--full-val` vs v50/v51. |
| E5 | Do defaults hold at `--limit 10000+`? | 10k sample only so far; val games=32 ≪ registry val (1311). 2b replay / larger sample can revisit. |

### Baseline — capacity, features, incremental (Phase 2b)

| # | Question | How we know |
|---|----------|-------------|
| E6 | As user diversity in DB grows, does **disagree_t1 plateau** at current capacity? | First 10k arch sweep: **256-wide lost** on disagree vs 128. Capacity not the bottleneck on this sample. Revisit when val games >> 32. |
| E7 | Does **wider/deeper** trunk improve val **disagree** more than agree? | **No on this grid.** 128/128 `disagree_t1=0.2653` vs 128/64 `0.2639` (noise). 256/128 `0.2553`, 256/64 `0.2454`. Keep **`DEFAULT_HIDDEN=128` / `DEFAULT_SCORE_HIDDEN=64`**. |
| E8 | Are **missing position cues** (not capacity) the bottleneck? | Arch: width did not help. Phase slice: **opening** is weakest `disagree_t1` (0.22), **endgame strongest** (0.37). Do **not** ship endgame-only feat v4 from this sample. |
| E9 | Does incremental replay (catch-up shape) keep val stable or improving? | 3 rounds `--val-limit 10000` `--epochs 20` `--max-rounds 3` (exit 3 = more data left, ~361k eligible). Frozen val 32 games. `disagree_t1`: 0.2525 → 0.2611 → 0.2454. **Wiggles, not monotone.** Sibling works; do not treat as a lock that replay always helps. |

### Baseline — feature investigation (Phase 2b, before feat v4)

| # | Question | How we know |
|---|----------|-------------|
| E10 | Which **game-phase slices** hurt most today? | Catch-up round-2 model, same 10k val slice: opening `disagree_t1=0.2186` (n=384), middle `0.2552` (n=523), endgame `0.3675` (n=257). **Opening weakest; endgame strongest.** |
| E11 | Do candidate features (e.g. **passed pawns**, rook on 7th, king activity) correlate with errors in endgame disagree positions? | Shortlist of 30 endgame SF-disagree top1-miss FENs exists (rook endings / pawn races / N vs pawns). **Not enough to justify feat v4:** endgame is already the best slice. |
| E12 | Does adding a small feat set improve **endgame disagree_t1** without hurting opening/middle? | **Skipped.** Investigation did not support an endgame-cue bump. Revisit if targeting **opening** disagree, on a larger val. |

**Feat investigation process (lightweight):**

1. **Audit** — cues already in state/move feats (`is_end_game` in state today; no passed-pawn count yet). See `create_training_set.py`, `candidate_eval.py`, `fen_metrics.py`.
2. **Error analysis** — on registry val, find failures where phase = endgame (middlegame if needed).
3. **Shortlist** — e.g. passed pawn count (user/opponent), protected passed, pawn race flags — derive from FEN at pack time.
4. **Prototype** — add to move or state vector; bump `CANDIDATE_MOVE_FEAT_VERSION` only when A/B on val shows gain (disagree + endgame slice).
5. **Separate from capacity** — never change hidden size and feat layout in the same experiment.

### User bots (Phase 3)

| # | Question | How we know |
|---|----------|-------------|
| E13 | Does user finetune beat baseline on **that user's registry-val disagree**? | `offline_user_finetune_eval.py` |
| E14 | Do optional recency **sample weights** help (still registry val)? | Ablate λ; optional opening-family weight slice |
| E15 | Is a **wider baseline parent** required for user lift? | 2b 10k: **no** (keep 128/64). User finetune vs that parent first; only re-open width if user lift saturates. |

### Production readiness (Phase 4)

| # | Question | How we know |
|---|----------|-------------|
| E16 | Does orchestrated train **never** leak val/test into batches? | Integration test / DB query: no val `game_id` in training batch |
| E17 | Does promotion on registry val match offline promotion sibling? | Same candidate URI → same metrics ± float tolerance |
| E18 | Does catch-up on platform match offline catch-up behaviour? | One develop run: round-by-round val parity |

---

## Experiment surfaces (scripts + notebook)

Same capabilities should be reachable from three places — **one library, many thin wrappers**:

| Surface | Role | Persists to pipeline DB? | When |
|---------|------|--------------------------|------|
| **`scripts/tools/`** | Single-shot experiments, sweeps, backfill | Usually no (terminal metrics) | Phases 1–3 |
| **`scripts/ops/`** | Sibling loops mimicking platform ops (catch-up, promote) | Optional MLflow later; not `baseline_models` until Phase 4 | Phase 2–3 |
| **`scripts/entrypoints/`** | Production-style jobs (orchestrated on platform) | Yes — candidates, registry train/promote | Phase 4+ |
| **`training_develop.ipynb`** | Interactive develop — inspect, train, compare, plot | Same as whichever cell you run (often pipeline today) | All phases — extend over time |

**Rule:** put logic in `splits.py`, `eval_metrics.py`, `split_registry.py`, trainers, etc. Scripts and notebook cells **call libraries** — do not duplicate training/eval logic in the notebook only.

### Baseline: script siblings vs production entrypoints

| Production (today) | Split-based sibling (offline) | Phase |
|--------------------|----------------------------------|-------|
| `scripts/entrypoints/baseline_training.py` | `scripts/tools/offline_baseline_train_eval.py` ✅ | 1 |
| `scripts/entrypoints/baseline_promotion.py` | `scripts/ops/offline_baseline_promotion.py` ✅ | **2a** |
| `scripts/ops/baseline_train_until_caught_up.py` | `scripts/ops/offline_baseline_catch_up.py` ✅ | **2b** |

Siblings use **registry val** + **stratified metrics**; exclude val/test from train. They do **not** replace entrypoints until Phase 4 merges the same eval/split logic inward.

### User bots: same pattern (Phase 3+)

| Future production (Phase 4) | Offline sibling | Phase |
|-----------------------------|-----------------|-------|
| `run_user_finetune_pipeline()` | `scripts/tools/offline_user_finetune_eval.py` | **3a** |
| User model promotion / A-B vs baseline | `scripts/ops/offline_user_promotion.py` (proposed) | **3b** |
| User retrain loop (new **registry-train** games for that account) | `scripts/ops/offline_user_catch_up.py` (proposed) | **3b** |

**Splits (non-negotiable):** same persistent **hash registry** as platform (`ml.game_split_assignments` / `baseline-v1`). For one `account_id`: train = that user's moves whose `game_id` is **train**; val = that user's moves whose `game_id` is **val**. No per-account time split. No alternate registry. Shared: `eval_metrics.py`, weight helpers, hybrid/MLP trainers, `sf_mix`@α=0.

### Notebook (`training_develop.ipynb`)

Root notebook for interactive baseline work on develop. Extend incrementally — **do not fork** a second training notebook unless scope diverges sharply.

| Phase | Notebook additions (proposed) |
|-------|-------------------------------|
| **1 / 1b** ✅ | Cells: backfill status, registry split summary, call `evaluate_datums` on a loaded model URI |
| **2a** ✅ (local notebook; file is gitignored) | Promotion-style compare on registry val; epoch sweep via `experiment_baseline_epochs.py` |
| **2b** | Mini catch-up replay (1–3 batches) with val curve plot; **feat error analysis** (E10–E11) on endgame val failures |
| **3** | User section: pick `account_id`, registry train/val for that account, finetune, disagree metric vs baseline on user registry-val |
| **4+** | Optional cells mirroring production promotion gates (read-only inspect before wiring) |

Notebook may call pipeline functions **or** offline library helpers — prefer **offline helpers** for split-based experiments so cells match `scripts/tools/` behaviour.

---

## Current state (baseline)

| Area | Today |
|------|--------|
| Model | Candidate-style: state tower `128→128`, per-move scorer `64`, up to 128 candidates × 55 move feats (**~30–40k params** — `hidden`/`score_hidden` are layer widths, not param count) |
| Training | Incremental batches via `main.py` pipeline; trains on all fetched moves |
| Promotion | `RandomEvalSetProvider` — random 2k moves, may overlap training |
| Offline sweep | `scripts/tools/experiment_baseline_epochs.py` — registry split + stratified val (Phase 2a) |
| Develop notebook | `training_develop.ipynb` — interactive baseline train/inspect (pipeline today; extend for split eval) |
| Personalization | Not implemented; `fetch_for_account()` and `training_state.scope = user:{id}` exist as scaffolding |
| Style weighting | `ply_weights.py` — ply reweight + SF-disagree boost (default max 2×) |
| Split registry | `AssignGameSplitsStep` is the last step of preprocessing |

Key files:

- `src/chess_teacher/pipelines/neural_network/train.py` — architecture + training
- `src/chess_teacher/pipelines/neural_network/promotion.py` — eval + promotion
- `src/chess_teacher/pipelines/neural_network/create_training_set.py` — data loading
- `src/chess_teacher/pipelines/neural_network/ply_weights.py` — sample weights
- `src/chess_teacher/pipelines/neural_network/training/main.py` — production entrypoints
- `src/chess_teacher/pipelines/neural_network/offline_eval.py` — shared offline split/URI helpers
- `src/chess_teacher/pipelines/neural_network/split_steps.py` — `AssignGameSplitsStep` (last preprocessing step)

---

## Two problems, two models

| Model | Question it answers | Training data | Style / recency |
|-------|---------------------|---------------|-----------------|
| **Baseline** | “What would a typical platform user play?” | All users, incremental | Moderate SF-disagree boost (~1.5–2×); **no** heavy recency |
| **User bot** | “What would *this user* play — especially when they deviate from the engine?” | One `account_id` | High SF-disagree boost (3–5×); **recency bias**; regularize toward baseline |

Personalization quality is measured mainly on **SF-disagree** positions (user did not play engine-best). Baseline already does well on SF-agree lines; user bots must win on disagree subset without collapsing on agree.

---

## Glossary

| Term | Meaning |
|------|---------|
| **Train set** | Moves/games the model learns from |
| **Validation (val)** | Held-out games for epoch choice, model comparison, promotion |
| **Test set** | Frozen set for rare release checks — never tune on it |
| **Game-level split** | Entire games in one bucket only (never split moves from same game) |
| **SF-agree** | User move ≈ Stockfish best |
| **SF-disagree** | User move worse than SF-best — “style” signal |
| **Sample weight** | Per-example importance in loss (ply, disagree, recency) |
| **Recency bias** | Recent games weighted higher in loss — strong for **user finetune**; optional/light within baseline batches |
| **Split version (`salt`)** | Label for a frozen assignment policy, e.g. `baseline-v1` — bump when intentionally rotating val/test |
| **Split registry** | DB table mapping `(split_version, game_id) → bucket` — auditable, excludable from training queries |

---

## Architecture diagram

```mermaid
flowchart TB
  subgraph today ["Production user pipeline"]
    U1[ingestion]
    U2[preprocessing]
    U3[AssignGameSplits]
    U1 --> U2 --> U3
  end

  subgraph train ["Production train/promote (unchanged until Phase 4)"]
    P1[baseline_training pipeline]
    P2[baseline_promotion pipeline]
  end

  subgraph dev ["Offline dev tooling"]
    S1[game-level splits + registry]
    S2[tools: train / eval / sweep]
    S3[ops: offline promote / catch-up]
    S4[user finetune + user ops siblings]
    NB[training_develop.ipynb]
  end

  DB[(Postgres)]
  U3 --> DB
  DB --> P1
  DB --> dev
  dev --> NB
  NB --> dev
  dev -->|"Phase 4+"| P1
  dev -->|"Phase 4+"| P2
```

**Phase 4 orchestration:** `AssignGameSplits` merges into preprocessing (not a separate user-pipeline stage). Platform baseline train/promote/catch-up consolidate into ≤2 NN pipelines — see [Pipeline consolidation](#pipeline-consolidation-phase-4).

---

## Phase 1 — Trustworthy evaluation (offline)

**Goal:** Honest metrics on data the model never trained on.

**Problem:** Random or move-level splits leak information from the same game into train and val.

### Deliverables (done on `feature/ml-phase1-eval-splits`)

| Item | Path | Notes |
|------|------|-------|
| Game split module | `splits.py` | Hash `game_id` + salt → train 85% / val 10% / test 5% |
| Stratified metrics | `eval_metrics.py` | `top1_overall`, `top3_overall`, `top1_sf_agree`, `top1_sf_disagree` |
| Offline train+eval | `scripts/tools/offline_baseline_train_eval.py` | Train on train split; report val (+ optional `--eval-test`) |

### Split rule (baseline)

Deterministic per game:

```
bucket = hash(game_id + salt) % 100
  0–84  → train
  85–94 → val
  95–99 → test
```

Log per-split: game counts, move counts, SF-disagree fraction.

**Minimum sample guidance:** treat `--limit 2000` as dev smoke test; for decisions use `--limit 10000+` and check val has enough games (target **≥100 val games** when data allows).

### Exit criteria (Phase 1)

- One command produces stratified val metrics you trust for comparing runs
- **No changes** to `main.py` pipelines

---

## Phase 1b — Persistent split registry (offline infra)

**Goal:** Same hash rules as Phase 1, but assignments stored and reusable — ready for Phase 4 train exclusion without recomputing or drifting.

**Why now (same feature branch or follow-up):** In-memory hash in `splits.py` is correct but not auditable. Production needs “this `game_id` is val for `baseline-v1` forever” in one place.

### Deliverables

| Item | Path / location | Notes |
|------|-----------------|-------|
| Schema | `metadata.yml` → `ml.game_split_assignments` | PK `(split_version, game_id)`; columns `bucket`, `assigned_at` |
| Registry module | `split_registry.py` | `get_bucket(game_id)`, `ensure_assigned(game_id)`, bulk backfill, SQL exclude clause for val/test |
| Backfill script | `scripts/tools/backfill_game_splits.py` | One-shot assign all known games; idempotent. Daily catch-up is the user-pipeline step |
| User pipeline step | `AssignGameSplitsStep` last in `run_preprocessing_pipeline` | Account-scoped; ≤1 day lag for new games |
| Wire offline tools | `offline_baseline_train_eval.py`, later epoch sweep | Filter datums via registry (or assign-on-read) instead of only in-memory split |
| Tests | `test_split_registry.py` | Deterministic assign; idempotent backfill; exclude filter |

### Table sketch

```yaml
game_split_assignments:
  schema: ml
  primary_key: [split_version, game_id]
  columns:
    - split_version   # e.g. baseline-v1 (= DEFAULT_SPLIT_SALT)
    - game_id
    - bucket          # train | val | test
    - assigned_at
```

**Assign rule:** same as `game_split_bucket()` — registry is the persistence layer, not a new policy.

**Production assignment (user pipeline):** after cheap + expensive move-characteristics enrichment, preprocessing runs `AssignGameSplitsStep` for that account. New eligible games enter the registry on the next user-pipeline run (cron / Streamlit; typically ≤1 day). `--full-val` is the official frozen val set plus that lag. One-shot `backfill_game_splits.py` remains for empty environments.

**Phase 1b does not wire production training or promotion** — no `fetch_since` exclusion, no registry eval in `baseline_promotion`. Phase 4 adds those.

### Exit criteria (Phase 1b)

- Backfill populates assignments for develop DB
- Daily user pipeline assigns new eligible games per account (`AssignGameSplitsStep`)
- Offline train+eval uses registry; val game set stable across runs
- Documented `split_version` logged in script output (prep for MLflow in Phase 2+)

## Phase 2 — Baseline hyperparameters + ops siblings (offline)

Split into **2a** (compare / tune on fixed val) then **2b** (incremental replay). Still **no** production pipeline wiring.

### Phase 2a — Promotion sibling + sweeps

**Goal:** Pick epoch (then later arch) defaults on **honest registry val**. Rank candidate vs candidate, not vs POC production.

**Prerequisite:** Phase 1 terminal experiments trusted (`--limit 10000+`).

| Item | Path | Notes |
|------|------|-------|
| Epoch sweep | Upgrade `experiment_baseline_epochs.py` | Registry split + stratified val (not move-level 80/20) ✅ |
| **Promotion sibling** | `scripts/ops/offline_baseline_promotion.py` | Mimics `baseline_promotion.py`: score model A vs B on **registry val**; stratified metrics; **no** `ApplyPromotionStep` / no DB promote ✅ |
| Arch sweep | `scripts/tools/offline_baseline_arch_sweep.py` | hidden 128 vs 256, score_hidden 64 vs 128 — **Phase 2b** ✅ keep 128/64 |
| Notebook | `training_develop.ipynb` | Cells: val compare two URIs ✅; sweep via CLI |

**Promotion sibling behaviour (sketch):**

```
--split-version baseline-v1
--candidate-uri <mlflow or local .keras>   # or train inline
--baseline-uri <production .keras>         # optional; default fetch production
→ print stratified val for both; print delta; exit (no promote)
```

**Exit criteria (2a):** Documented `epochs` default from the registry-val sweep (plateau or justified pick). ✅ `BaselineTrainer.DEFAULT_EPOCHS = 20` — peak on 3–20, still climbing, 32-game val; justified not plateaued. Arch / `style_disagree_boost` stay 2b. **Beating v50/v51 is not an exit criterion.** Promotion sibling stays for Phase 4 ports and optional cheap `--train-inline` deltas.

### Phase 2b — Catch-up sibling + batch replay

**Goal:** Stress-test **incremental finetuning** with split hygiene (exclude val/test from each batch).

**Prerequisite:** Phase 2a defaults locked.

| Item | Path | Notes |
|------|------|-------|
| **Catch-up sibling** | `scripts/ops/offline_baseline_catch_up.py` | ✅ Registry-train catch-up rounds + frozen registry val. (Older runs may still say `fetch_since` in logs — product direction is registry-train queue.) |
| **Arch sweep** | `scripts/tools/offline_baseline_arch_sweep.py` | ✅ Keep **128/64**. 256 lost on `disagree_t1`. |
| **Feat investigation** | notebook + `scripts/tools/analyze_val_errors_by_phase.py` | ✅ E10–E11: opening weakest disagree, not endgame. |
| **Feat v4 A/B** (only if investigation positive) | `candidate_eval.py` + version bump | **Not this PR.** Opening-weak, not endgame-weak. |
| Recency in batch (optional) | `ply_weights.py` | Light baseline batch recency — tune on val disagree |
| Phase-stratified eval (optional) | extend `eval_metrics.py` | ✅ `phase_from_features` / `slice_datums_by_phase` |
| Notebook | `training_develop.ipynb` | Cells: 2–3 batch replay + val curve; feat error analysis |

**Capacity vs features (design principle):** grow baseline **capacity** as platform user diversity grows so per-user finetune has a rich shared trunk. **Input dims** are for better **cues** (e.g. endgame structure) — investigate separately; do not use feat expansion as a substitute for capacity.

**Model size targets (parameter count, not layer width):**

| Tier | `hidden` / `score_hidden` | ~Params | Role |
|------|---------------------------|---------|------|
| **Today (keep)** | 128 / 64 | ~31k | 2b 10k sweep: best disagree among sizes that beat 256; 128/128 +0.0014 = noise |
| **Rejected (this sample)** | **256 / 128** | ~111k | Worse `disagree_t1` (0.255 vs 0.264). Do not promote. |
| **Second target** | 512 / 256 | ~400k–1M | Only if 128 plateaus with **more val games**, not this 32-game slice |
| **Beyond** | attention over candidates, etc. | 1M+ | Only if wide MLP plateaus on registry val |

Context: this model **ranks ~128 legal moves** with SF + hand-crafted feats — not a raw-board Leela-scale net (10⁷+ params). The 10k / 32-game 2b sweep did **not** support a width bump; revisit capacity when val is larger.

Log `hidden`, `score_hidden`, and approximate param count in every offline run and MLflow (Phase 2+).

**Exit criteria (2b):** Catch-up sibling exists; 3-round replay val **wiggles** (not monotone). Arch default **kept 128/64** (256 lost). Feat v4 **not** promoted (opening is the weak slice). Ready to port eval + exclusion into Phase 4 when you choose; larger val still needed before locking HPs.

### Phase 2b experiment outcomes (2026-09-03)

All runs: `--limit` / `--val-limit 10000`, `epochs=20`, `feat_version=3`, registry `baseline-v1`. **Val = 32 games / 1164 moves** (official registry val ~1311 games). Relative ranks only; not locked HPs.

**Arch sweep** (cold start each cell, same split):

| hidden / score_hidden | params | val disagree_t1 | val top1 |
|-----------------------|--------|-----------------|----------|
| 128 / 128 | 42881 | 0.2653 | 0.4373 |
| **128 / 64 (keep)** | 31041 | 0.2639 | 0.4313 |
| 256 / 128 | 111233 | 0.2553 | 0.4364 |
| 256 / 64 | 91201 | 0.2454 | 0.4313 |

Decision: keep `DEFAULT_HIDDEN=128` / `DEFAULT_SCORE_HIDDEN=64`. 128/128 +0.0014 is cold-start noise. 256 lost on disagree.

**Catch-up replay** (`--max-rounds 3`, exclude holdout, frozen val; exit 3 = more eligible, ~361k left, batches still 2021):

| round | cutoff | train_n | disagree_t1 | top1 |
|-------|--------|---------|-------------|------|
| 1 cold | 2021-08-25 | 10032 | 0.2525 | 0.4510 |
| 2 finetune | 2021-11-23 | 10032 | 0.2611 | 0.4381 |
| 3 finetune | 2021-12-29 | 10022 | 0.2454 | 0.4424 |

Decision: sibling works. Val **wiggles**, not monotone. Do not treat replay as a free win.

**Phase errors** (round-2 keras, same val slice):

| slice | n | disagree_t1 | top1 |
|-------|---|-------------|------|
| opening | 384 | 0.2186 (weakest) | 0.3906 |
| middle | 523 | 0.2552 | 0.4168 |
| endgame | 257 | 0.3675 (strongest) | 0.5525 |

Decision: **no feat v4**. Opening is the weak disagree slice, not endgame. If cues later, target opening.

**2a leftover (same sample, for the record):** `DEFAULT_EPOCHS=20` justified (grid 3-20 still climbing). Cheap inline@20 vs POC v50: `disagree_t1 +0.057` informational, not a gate.

---

## Phase 2c — Board encoder + training signal ✅

Detail: `.agents/docs/ml-phase2c-board-encoder.md`.

| Locked | Choice |
|--------|--------|
| Encoder | Hybrid board + state (offline); MLP control / sunset candidate |
| Loss default | `sf_mix` with `sf_mix_alpha=0` (user-only CE); `α>0` later for platform baselines only |
| Soft CE | Rejected for style (E22) |
| Prod wire | Phase 4; sandbox A/B cleanup before/with merge |

---

## Phase 3 — Personal bot experiments (offline)

**Goal:** User finetune beats baseline on **that user's registry-val disagree** positions. Same **tools → ops → entrypoint** progression as baseline.

### Split rule (locked — do not reopen)

**Always** the platform hash registry (`split_version`, e.g. `baseline-v1`). Same `game_id` → same bucket for every experiment and every account.

| Scope | Train | Val |
|-------|-------|-----|
| Platform baseline | All accounts, registry **train** | Registry **val** (all accounts) |
| User bot | One `account_id`, only games in registry **train** | Same account, only games in registry **val** |

**Forbidden:** time-ordered user splits (last N% games), per-account alternate salts, cutoff/`end_time` as the train/val partition, or any parallel “user registry.” Catch-up advances **unprocessed registry-train** work for that account (processed flags / queue) — not “games since cutoff” as a split.

### Phase 3a — Single-user train + eval

| Item | Path | Notes |
|------|------|-------|
| Account × registry loaders | extend `TrainingDataStore` / `offline_eval` | Filter `fetch_for_account` (or equivalent) by registry bucket |
| Optional recency **weights** | `ply_weights.py` | Sample weights only; does **not** choose val |
| **Train+eval tool** | `scripts/tools/offline_user_finetune_eval.py` | Parent = baseline; train registry-train∩user; eval registry-val∩user |
| Notebook | `training_develop.ipynb` | Account picker, registry counts for that user, finetune, stratified metrics |

CLI sketch:

```text
--account-id <uuid>
--split-version baseline-v1
--style-disagree-boost 4.0
# optional: --recency-lambda …  (weights only)
```

**Exit criteria (3a):** For 2–3 accounts with enough **registry-train** moves: user bot beats parent on that user's **registry-val** `top1_sf_disagree` without large drop on `top1_sf_agree`. Min-data gate ~300 train moves → skip / serve baseline.

### Phase 3b — User ops siblings

| Item | Path | Notes |
|------|------|-------|
| **User promotion sibling** | `scripts/ops/offline_user_promotion.py` | User model vs baseline on **user ∩ registry val** (disagree primary) |
| **User catch-up sibling** | `scripts/ops/offline_user_catch_up.py` | Replay **unprocessed registry-train** games for that account (queue / processed flag); re-eval user∩registry-val each round |
| Notebook | `training_develop.ipynb` | Compare user bot vs baseline; retrain loop demo |

### Training recipe (user scope)

1. Load **chosen baseline** (hybrid preferred) as parent
2. Train on account moves in registry **train** only
3. Sample weights: `ply × style_disagree` (+ optional recency weight)
4. Loss: library default `sf_mix` @ `alpha=0`
5. Eval: account moves in registry **val**; stratified overall / agree / disagree
6. Low game counts: regularize toward baseline (KL / inference blend) — later knob

**Optional later (Phase 3c):** opening-family boost as **sample weights** on registry-train (still not a new split).

---
## Phase 4 — Wire into production (orchestration-ready)

**Only after Phases 2–3 validated on develop data.** Merge proven **library + sibling** behaviour into entrypoints — offline ops siblings remain for sandbox experiments. **This phase delivers what you orchestrate on the platform.**

### Pipeline consolidation (Phase 4)

When wiring neural-network work into orchestration, **collapse today’s fragmented entrypoints** — do not add more one-off pipelines for small operations.

**Intent (owner preference):**

| Today (interim) | Phase 4 target |
|-----------------|----------------|
| `run_assign_game_splits_pipeline()` was a one-step pipeline | **Done.** `AssignGameSplitsStep` is the last step of `run_preprocessing_pipeline()` |
| `run_baseline_training_pipeline()` | Part of **one** platform baseline orchestration surface (see below) |
| `run_baseline_promotion_pipeline()` | Same — not a third scheduled “pipeline” unless ops genuinely need independent cadence |
| `baseline_train_until_caught_up` (ops job) | Same train/promote library; optional loop wrapper in `scripts/ops/` or a single orchestrated job |
| `run_user_finetune_pipeline()` (proposed) | Second surface **only if** per-user finetune is conceptually separate from platform baseline |

**Target shape — at most two orchestrated neural-network pipelines:**

1. **Platform baseline** — train (+ optional promote / catch-up in one job or chained entrypoints sharing one `Pipeline` name). Registry train exclusion, registry val eval, MLflow, processed-queue / catch-up bookkeeping.
2. **User finetune** (Phase 4+) — per-user scope on the **same hash registry** (user∩train / user∩val), optional recency **weights** — **only if** it stays a distinct product operation from platform baseline.

Everything else (`split_registry` assign, metric helpers, split filters) stays **library code** invoked from preprocessing or baseline steps — not its own `Pipeline(name=…)` or cron job.

**Rationale:** `game_split_assignment` is a small, idempotent DB write (hash bucket per eligible `game_id`). Calling it a pipeline overstates the operation and clutters `PipelineRunner` / orchestration. Preprocessing already produces the rows splits depend on; assignment belongs on that tail.

**Non-goals:** Do not merge ingestion/preprocessing into baseline training — data prep and ML train remain separate domains. Consolidation applies to **neural_network entrypoints** and **split assignment**, not the whole user `PipelineRunner` chain.

### Acceptance criteria (production-ready routine)

- [ ] **E16–E18** passed on develop (no val leakage; offline/online metric parity)
- [ ] `baseline_training` → `baseline_promotion` → `baseline_train_until_caught_up` use registry val + train exclusion
- [ ] MLflow logs `split_version`, stratified val metrics, arch + feat version
- [ ] Documented arch/feats/epochs defaults from Phase 2
- [ ] Rollback path: promote previous production; split_version unchanged unless intentional rotation

| Component | Change |
|-----------|--------|
| **Orchestration** | Consolidate NN entrypoints per [Pipeline consolidation](#pipeline-consolidation-phase-4); remove `run_assign_game_splits_pipeline()` as a standalone pipeline |
| `AssignGameSplitsStep` | Move to preprocessing tail (or inline registry call); keep `backfill_game_splits.py` for empty envs only |
| `LoadNewDataStep` | Exclude val/test `game_id`s via **split registry** (`split_version=baseline-v1`) |
| `RandomEvalSetProvider` | Replace with registry-backed val provider (same fixed games every promotion) |
| `DecidePromotionStep` | Primary: val overall top1; guardrail: val disagree top1 must not drop > X |
| `TrainIncrementalStep` | Optional early stopping on registry val; log `split_version` + val metrics to MLflow |
| `baseline_promotion.py` / catch-up ops | Use same scorers/splits as `offline_baseline_*` siblings; prefer one baseline job chain over many pipeline names |
| User finetune | Second orchestrated pipeline **only if** still distinct from platform baseline — port from Phase 3 ops siblings; **same hash registry** |
| Inference | User model if exists, else baseline |
| Notebook | Document production vs offline paths; cells call production pipelines where appropriate |

Test set: manual / release-tag evaluation only — never promotion or epoch tuning.

**Note:** Catch-up consumes **unprocessed registry-train** data (queue / processed flags). Phase 4 hardens registry train exclusion + registry promotion eval. Do **not** reintroduce time-based train/val partitions.

---

## Phase 5 — Product polish + hybrid update quality

**Play selection (done on `develop`):**

- The Play page **Personal bot** category lists this user's promoted and archived personal models (candidate-style weights only). Candidates stay off the page.
- When that user has no promoted personal model, the same category offers the current platform production baseline and says so. That is the fallback, not a second training path.
- Personal and baseline opponents share the temperature slider, the neural loading status, and the candidate panel.
- The nightly job may run several baseline train-and-promote rounds. `BASELINE_NIGHTLY_ROUNDS` defaults to **1** (also set on the nightly CronJob). Round 1 always runs. A later round runs only while unprocessed registry-train moves stay at or above the minimum. A failed round stops the loop.

**Maia board path (closed):** residual trunk, spatial-only, and dual-head mixture all lost mid-size / full A/Bs vs shallow hybrid. Detail: `.agents/docs/maia-style-action-plan.md`. Do not reopen without new evidence.

**Active kickoff:** `.agents/docs/ml-phase5-hybrid-update-rule.md`

| Slice | Work | Status |
|-------|------|--------|
| **A** | Warm-start update rule (Adam ~1e-4, best val, replay) | **REJECTED** — keep `1e-3` last-epoch warm |
| **B** | Baseline disagree-boost ablate 2 vs 1 | **done** — prefer platform boost 1.0; keep high boost on user FT |
| **C** | Personal head (freeze shallow trunk; pin named parent) | **REJECTED** — keep full-layer user FT |
| **D** | Serve parent vs personal FT (user boost + serve gate) | **done** — boost 2 PASS; boost 4 FAIL |
| **E** | Inference logit blend parent↔child (boost-4 child) | **done** — α=0.5 PASS (parked) |
| **Product** | Option B: FT@boost2 + serve gate | **shipped** |

Chosen path: personal boost **2** + serve gate; never pure boost-4. Blend
parked. See phase5 note.

**Still later:**

- Game-count schedule for blend α (optional polish)
- Platform DEFAULT boost → 1.0 (Slice B)
- “Recent opening” messaging when recency + opening **weights** apply (still registry splits)
- E16 (no val/test leakage in orchestrated batches) and E18 (platform catch-up matches the offline sibling round by round)

---

## Implementation checklist

| Step | Task | Surface | Touches production? | Status |
|------|------|---------|---------------------|--------|
| 1 | `splits.py` | library | No | done |
| 2 | `eval_metrics.py` | library | No | done |
| 3 | `offline_baseline_train_eval.py` | tools | No | done |
| 3b | Split registry + backfill | library + tools | No | done |
| 3c | Offline train uses registry | tools | No | done |
| 3d | `AssignGameSplitsStep` in user `PipelineRunner` | entrypoints (assignment only) | **Yes** (registry writes) | done |
| 4a | Upgrade `experiment_baseline_epochs.py` | tools | No | done |
| 4b | `offline_baseline_promotion.py` | **ops** | No | done |
| 4c | Notebook: registry val compare | notebook | No | done |
| 5a | `offline_baseline_catch_up.py` | **ops** | No | done |
| 5b | `offline_baseline_arch_sweep.py` | tools | No | done |
| 5b2 | Feat investigation (phase slices, passed pawn shortlist) | notebook + tools | No | done (opening weakest; no feat v4) |
| 5b3 | Feat v4 A/B (if investigation positive) | library | No | skipped |
| 5c | Phase-stratified eval (optional) | library | No | done |
| 5d | Notebook: batch replay + feat error analysis | notebook | No | |
| 6 | Recency weights (+ optional baseline batch) | library | No | |
| 7a | Account×registry loaders + `offline_user_finetune_eval.py` | library + tools | No | |
| 7b | `offline_user_promotion.py` + `offline_user_catch_up.py` (registry-train queue) | **ops** | No | |
| 7c | Notebook: user finetune section | notebook | No | |
| 8 | Promotion + train exclusion via registry | entrypoints | **Yes** | |
| 8b | Consolidate NN pipelines; fold split assign into preprocess | entrypoints + runner | **Yes** | split assign folded into preprocessing |
| 9 | User finetune pipeline + play selection (personal, else platform baseline) | entrypoints + play | **Yes** | play selection in progress; blend later |
| 10 | Orchestration parity check (E16–E18) | entrypoints + ops | **Yes** | open |

---

## Agent instructions

When asked to implement part of this roadmap:

1. Read this file and the referenced source files under `pipelines/neural_network/`
2. Respect phase boundaries — **Phases 1–3 = library + tools/ops + notebook**, except **split assignment** in the user `PipelineRunner` (interim). Do **not** change `run_baseline_training_pipeline()` / `run_baseline_promotion_pipeline()` until Phase 4. In Phase 4, **consolidate** NN orchestration per [Pipeline consolidation](#pipeline-consolidation-phase-4) — no standalone `game_split_assignment` pipeline
3. Reuse `BaselineTrainer`, `TrainingBatch`, `candidate_style_sample_weights`, `offline_eval` helpers, promotion scorers where possible
4. Split by **`game_id`** via the **persistent hash registry** (`split_version`) — platform **and** user bots. Never time-order games into train/val.
5. User bots: filter that account’s moves by the **same** registry buckets (train / val). No `user_splits`, no last-N%-games val, no per-user salt.
6. Report **stratified** metrics (overall / SF-agree / SF-disagree) in every eval script and notebook cell
7. **Ops siblings** mimic `scripts/entrypoints/` and `scripts/ops/` shape but stay split-based and non-promoting until Phase 4
8. **Notebook:** add cells that call the same library functions as scripts — no notebook-only training logic
9. Run `pytest` / `mypy` / `ruff` via the venv when changing NN code (project rule).
10. Serious offline runs: `--limit 10000+`; small limits are smoke tests only
11. Treat current production/candidate Keras rows as **POC**. Do not plan `--full-val` or S3 archaeology vs v50/v51. Rank new models on registry val. Cheap `--train-inline` vs a still-present URI is optional.

---

## Current workflow (you are here)

1. **Terminal-only** — `backfill_game_splits.py` then `offline_baseline_train_eval.py` ✅
2. **Phase 2a** — epoch sweep + promotion sibling + `DEFAULT_EPOCHS=20` (justified pick) ✅
3. **Phase 2b** — tools + 10k experiments ✅ (keep 128/64; feat v4 skipped)
4. **Phase 2c** — board encoder + training signal ✅ (hybrid preferred; default loss `sf_mix` α=0). Detail: `.agents/docs/ml-phase2c-board-encoder.md`
5. **Phase 3** — user tools + user ops siblings + notebook ✅. Kickoff: `.agents/docs/ml-phase3-user-finetune.md`
6. **Phase 4** — nightly baseline train/promote and daily personal train/promote are on `develop`. Split assignment is the last preprocessing step. E16 and E18 are open.
7. **Maia board A/Bs** — spatial / residual trunk / dual-head — all **REJECTED**. Keep shallow. Detail: `.agents/docs/maia-style-action-plan.md` ✅ closed
8. **Phase 5 Slice A** — hybrid update rule ABCD — **REJECTED** (keep warm `1e-3`). Kickoff: `.agents/docs/ml-phase5-hybrid-update-rule.md`
9. **Phase 5 Slice B** — disagree-boost 2 vs 1 — **done** (platform: prefer 1.0; user FT keeps high boost)
10. **Phase 5 Slice C** — personal head freeze trunk — **REJECTED** (keep full-layer FT)
11. **Phase 5 Slice D** — serve parent vs personal FT — **done** (boost 2 PASS; boost 4 FAIL)
12. **Phase 5 Slice E** — inference logit blend — **done** (α=0.5 PASS; parked)
13. **Product Option B** — FT@boost2 + personal serve gate — **shipped** ← **you are here**

Each phase should close the **experimental questions** (E1–E18) listed above for that scope.

---

## Related conversation

Plan derived from architecture review session (baseline bot maturity, personalization, recency, ops siblings, `training_develop.ipynb`). Production **train/promote** stay unchanged until Phase 4. Game-split assignment is the last step of preprocessing.
