# Rating-band training scheme

**Status:** Design only. No training, ingestion, or play behavior changes in this document.
**Branch:** `cursor/rating-band-training-design-5721`
**Audience:** humans and coding agents changing `src/chess_teacher/pipelines/neural_network/` and play-model selection.
**Supersedes for new work:** the moving platform baseline in `.agents/docs/ml-training-roadmap.md`. That roadmap stays the record of the current scheme until this one is implemented.

## Why change

Play bots sometimes make moves that look wrong, and arena Elo only partly shows it. The current scheme trains one platform model on every linked account, then finetunes each user from a parent baseline that can lag the served model. Training ignores bullet, blitz, and rapid. Personal promotion is strict, so served personal models can sit still while newer candidates keep training.

The replacement keeps a shared starting point, but freezes it. Each baseline is a rating band and a speed, trained once on a large set of outside games. Each user model starts from the baseline that matches that user, then trains on that user's own games.

## Locked decisions

| Topic | Decision |
|---|---|
| Shared models | Frozen rating-band baselines. No nightly platform retrain, and no parent-baseline reset of personal queues. |
| Speeds with a baseline | Blitz and rapid only. |
| Speed mapping for baseline choice | Bullet and ultra-bullet use the blitz baseline. Classical uses the rapid baseline. |
| Rating buckets | Chess.com scale: under 700, 700–1000, 1000–1300, 1300–1600, 1600–1900, 1900–2200, over 2200. |
| Bucket edges | Lower bound inclusive, upper bound exclusive. Under 700 is below 700. Over 2200 is 2200 and above. |
| Models to train | 7 rating buckets × 2 speeds = 14 baselines. |
| Baseline data | Lichess monthly rated-game dumps. Do not harvest other Chess.com users' games to train a model. |
| Rating map | Convert Lichess ratings to Chess.com with a paired-player table, separately for blitz and rapid. No fixed subtraction. |
| User rating | Recent rating for the speed used to choose the baseline, not an all-time average across speeds or years. |
| User speed | All-time most played speed, after mapping bullet to blitz and classical to rapid. |
| Time-control setting | A user may restrict training to one speed. If unset, train on all of that user's games, including bullet and classical. |
| Unconfigured baseline | Still the baseline for the most played mapped speed and that speed's recent rating. |
| Baseline job | One long unscheduled job, started by hand, resumable. Not part of the nightly or daily pipelines. |
| Personal start | Warm-start from the selected frozen baseline. |
| Personal promotion | Keep the current serve gate. The first personal model is judged against the selected baseline. Later models are judged against that user's current personal model. |
| Play test | Automated position suite with rating-dependent bounds, plus a short human game. Elo alone is not the quality check. |
| Version numbers | The new scheme starts at `v1`. Each baseline chain and each user's personal chain has its own counter. Archived models from the old scheme keep their old version labels. |

## Current behavior this replaces

Today `user_id` empty trains the platform model on every account. A user run warm-starts from that user's latest promotion only while it descends from the current parent baseline. Otherwise it restarts from the parent baseline. Production personal promotion uses the serve gate in `serve_gate.py`: disagree top-1 lift at least 1 point, overall top-1 drop at most 1 point, and pawn-gap regression at most 0.20 pawns.

Play chooses among Stockfish candidate moves. Training scores candidates with 50,000 nodes. Live play uses 1,000 nodes. If the candidate list is empty, the bot plays the first legal move.

Those play-path limits stay in scope for the position suite. This design does not by itself raise the live node budget.

## Choosing a user's baseline

1. Read the user's time-control setting. If it is blitz or rapid, that is the baseline speed. If it is unset, use the all-time most played speed.
2. Map bullet and ultra-bullet to blitz, and classical to rapid. Unknown time controls do not vote.
3. Take the user's recent rating for the rating pool that belongs to the original speed when that rating exists. A Chess.com blitz rating stays on the Chess.com blitz scale. A Lichess rating is converted to Chess.com for the same speed.
4. Place that Chess.com rating in one bucket and load the frozen baseline for that bucket and mapped speed.
5. If the user has no usable rating, do not invent one. Leave the choice unresolved and keep the current fallback behavior until a rating exists.

Recent means the latest established rating for that speed, or the average of the latest short run of games in that speed if a single game rating is noisy. It does not mean the average of the whole account history. One current account is about 1520 in recent Chess.com blitz, while thousands of older games on that account are below 1400.

Most played is counted over all stored games, because current training does not prefer recent games. A user who switched speeds can override the choice with the time-control setting.

If the user has linked accounts on both sites, prefer the rating from the account that produced the most games in the chosen speed. Do not average Chess.com and Lichess numbers.

## Rating conversion

Lichess and Chess.com ratings are different pools. The gap depends on rating and on speed. In the July 2026 ChessGoals paired-player table, Lichess blitz 1755 is about Chess.com blitz 1500, Lichess blitz 1950 is about Chess.com blitz 1800, and the two blitz scales meet near 2200. Above that, Chess.com blitz can be the higher number. Rapid needs its own table. About half of paired players sit within roughly 70 points on Lichess blitz and 90 on Lichess rapid, so a conversion is a range of about 100 points, not an exact rating.

Store the table as versioned data next to the baseline build. Interpolate between rows. Convert the Lichess rating of the player whose move is a training label, then assign the Chess.com bucket. Convert a Lichess user's rating the same way before choosing their baseline. Refresh the table when the baselines are rebuilt.

A user's own two accounts can disagree with the table. The table is for users and dump games that have only one site's rating.

## Baseline data

Use the Lichess open database monthly dumps of rated standard games, for example `https://database.lichess.org/standard/`. The files are CC0 and include both ratings, the time control, and the moves. One recent month is on the order of 90 million games, so each bucket can be filled by sampling rather than by picking named users.

Chess.com's user agreement, as published in 2026, does not allow using site content to train a model without written permission. Do not download other Chess.com players' games for these baselines. A signed-in user's own games remain the personal training data, which is the existing product path.

Sampling rules for one baseline:

- Rated standard games only. Skip variants.
- Use Lichess speed labels for dump games: blitz and rapid only. Do not put bullet or classical games into a blitz or rapid baseline.
- Keep a move only when that player's converted rating falls in the bucket.
- Skip bot accounts.
- Cap games, or moves, per player so a few heavy accounts cannot define the band.
- Prefer many players over one huge month of the same players.
- Keep a held-out slice of players or games for the position suite and for baseline scoring. Do not train on that slice.

The under-700 and over-2200 buckets will be thinner. If a bucket cannot reach the move target after the per-player cap, record the shortfall and do not silently borrow the neighboring bucket.

The move target is intentionally large: enough games that the band reflects many players, not a handful of regulars. The exact count is set when the first dump sample is measured, and then written into the job config. It should be far above the current 10,000-move platform batch.

Candidate features still come from the existing Stockfish candidate pipeline. Dump games do not include those features, so the one-time job must score the sampled positions before fitting.

## One-time baseline job

Baseline training is a long unscheduled job, started by hand, in the same style as the existing manual cluster jobs. It is not a CronJob.

The job must:

- Build or refresh the 14 baselines, or a named subset.
- Run a dump ingestion pipeline: stream the monthly Lichess dump, sample every requested bucket in that one pass, write the sampled games as JSONL into the ingested folder, then load them with the existing ingestion load step into `baseline_dump.raw_games`. The compressed dump is not saved. The job does not take a local dump path.
- Convert ratings, filter, and cap per player inside that ingestion pipeline.
- Preprocess those games with the existing pipeline steps, pointed at the dump row classes.
- Train each bucket with the existing training steps and dump settings: a larger move batch, more epochs, and a cold start. Buckets train one after another, because the app allows only one neural fit at a time.
- Register the trained model as that bucket's baseline in `baseline_dump.bucket_baselines`. Live play does not read this table in the first pull request.
- Checkpoint so a stopped run can resume without rescoring finished positions.
- Run the position suite before a baseline is marked usable.
- Score the trained bucket in the Elo arena against Stockfish, starting from that bucket's rating, clamped to Stockfish's `UCI_Elo` range.
- Leave personal models untouched.

Re-running the job is allowed when the dump sample, rating table, or model code changes. A successful run replaces the frozen set only after the new models pass the suite. Personal models keep the baseline id they started from until a later personal retrain is explicitly requested.

## Personal models

A personal run trains only on that user's games.

- If the user set blitz or rapid, use only games of that speed. Bullet stays out of a blitz-only setting. Classical stays out of a rapid-only setting.
- If the setting is unset, use all of that user's games, including bullet and classical.
- Warm-start from the baseline selected above.
- Keep the hash-registry train/val split. Do not switch personal validation to a time split.
- Keep the current personal serve gate. Compare the first personal candidate with the selected baseline. Compare a later candidate with the user's current personal model.
- Do not reset a personal model just because a newer baseline build exists.

Users with too few games still need the minimum-data rule. Below that floor, serve the selected baseline.

## Automated position suite

Use about 100 fixed positions, not a handful. Split them between positions where a blunder is available and positions where one difficult move is clearly best. Keep every suite position out of baseline training and out of personal training.

A blunder is a move with a clear engine loss, such as hanging a piece or missing a mate. A nice move counts only when one move is clearly best. Score the model's chosen move, using the same short candidate search that play uses.

Bounds depend on rating. A lower band may miss more tactics than a higher band. Set the bounds from held-out games of real players in that band, not from engine-perfect play. A personal model is judged against the user's rating band, not against a master.

The suite can block a baseline from becoming usable, and it can block a personal model that newly fails a check the previous served model passed. It does not replace the style serve gate. Elo matches can still run, but they are not sufficient: a bot can hold its rating and still hang a piece.

A short human game remains the check for whether the bot feels like that rating.

## Out of scope

- Changing the live candidate node budget.
- A mixture model that takes time control as an input.
- Training separate bullet or classical baselines.
- Harvesting Chess.com games from players who are not app users.
- Automatically retraining baselines on a schedule.
- Using this document as approval to start the dump download or the training job.

## Rollout

Ship this as two pull requests. Do not start the second until the first job has finished and every required baseline has passed the position suite.

### Pull request 1: baseline job, live training unchanged

Deploy the rating table, dump sampling, the resumable one-time job, artifact storage for the 14 models, the position suite, and the arena score for each trained bucket. Leave the current nightly baseline train and daily personal train running as they are. The job writes the new models beside the live models. It does not promote them, play does not serve them, and the live trainer ignores them.

Run the job by hand after that pull request is deployed. If a bucket fails the suite, fix and rerun that bucket. Do not reset live models while any required baseline is missing or failing.

The first model in each new baseline chain is `v1`.

### Pull request 2: soft reset and switch

After the job is complete and the suite has passed, merge the cutover. Pause the training slot, then:

1. Stop starting new baseline and personal fits.
2. Soft-reset the current training tree with the existing nuclear reset: archive every current baseline and personal model, clear the parent-baseline pointer, reset both training queues, and hide pre-cutoff lineage on the Training page. Archived models stay playable. Games, split assignments, and stored weights are kept.
3. Turn on the new scheme. Serve the matching frozen baseline for each user. Do not restart the old platform baseline train.
4. Let personal training start again from those baselines, with the current serve gate.

Each user's first personal model in the new scheme is `v1`, even if that user already has older archived versions. Version numbering ignores the archived old tree.

Until a user has a newly promoted personal model, play uses the selected baseline. The old personal models remain available as archived play choices, but they are no longer the training parents.

## Open measurements

These are measurements, not undecided product rules:

- The move target per baseline, after seeing how many distinct players each bucket has in the sampled months.
- The numeric suite bounds, after scoring held-out human games in each band.
- Whether the first dump sample needs more than one month for the thin edge buckets.
