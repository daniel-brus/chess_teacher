"""Neural-network pipelines (hybrid board-state baseline and personal train/promote).

POC package — disposable until Phase 4 greenfield lands
=======================================================
Almost every class/module under ``chess_teacher.pipelines.neural_network`` is
**proof-of-concept**. Keras artifacts in ``ml.baseline_models``, flat-state
``BaselineTrainer`` (deprecated), promotion/random-eval paths, and the active
hybrid board-state encoder are all replaceable. Production baseline and
personal models are currently trained with ``HybridBoardTrainer``; the
state-vector-only trainer remains for offline comparisons and older artifacts.
Prefer deleting / rewriting over preserving APIs.

Keep (data, not NN code): preprocessing move characteristics + candidate SF
evals in Postgres. Those feed whatever greenfield trainer wins Phase 2c+.

See ``.agents/docs/ml-training-roadmap.md`` (greenfield / POC assumptions) and
``.agents/docs/ml-phase2c-board-encoder.md``.

Submodules: ``data`` (training rows and splits), ``model`` (encoder and Keras),
``training`` (schemes and pipeline entry points), ``worker`` (engine worker),
``offline`` (experiment scripts).

Keep this package init free of eager imports from ``training.main`` / ``promotion``:
leaf modules (e.g. ``model.candidate_eval``) must stay importable from ``bots``
without pulling the full train/promote graph (and without cycling through
``pipelines.runner``).
"""
