"""Dump baseline job wiring: download, dump classes, suite gate, arena anchor."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from chess_teacher.bots.dump_baseline_score import (
    arena_anchor_for_bucket,
    dump_subject_spec,
    parse_dump_subject,
)
from chess_teacher.pipelines.baseline_dump.pipeline import (
    build_dump_load_pipeline,
    build_dump_sample_pipeline,
)
from chess_teacher.pipelines.baseline_dump.pipeline_steps import (
    StreamSampleDumpStep,
    open_month_dump_text,
    validate_dump_month,
)
from chess_teacher.pipelines.baseline_dump.tables import (
    DumpAccount,
    DumpGame,
    DumpMove,
    DumpRawGame,
)
from chess_teacher.pipelines.baseline_dump.training import (
    DUMP_BATCH_SIZE,
    DUMP_EPOCHS,
    DUMP_MAX_MOVES_PER_BATCH,
    DumpBaselineTraining,
)
from chess_teacher.pipelines.ingestion.pipeline_steps import LoadIngestedFilesToDB
from chess_teacher.pipelines.neural_network.training.pipeline_steps import (
    MAX_MOVES_PER_BASELINE_BATCH,
)
from chess_teacher.pipelines.preprocessing.games import Game
from chess_teacher.pipelines.preprocessing.pipeline_steps import RawGamesToGamesStep
from chess_teacher.utils.chess_utils.rating_bands import bucket_arena_rating
from chess_teacher.utils.pipeline_utils.transformations import JoinWithTableTransformation


def test_stream_rejects_a_bad_month() -> None:
    with pytest.raises(ValueError, match="YYYY-MM"):
        validate_dump_month("2026/11")


def test_dump_sample_pipeline_streams_then_loads_raw_games(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "chess_teacher.utils.pipeline_utils.pipeline_base.get_db_client",
        lambda: MagicMock(),
    )
    monkeypatch.setattr(
        "chess_teacher.utils.pipeline_utils.transformations.get_db_client",
        lambda: MagicMock(),
    )
    sample = build_dump_sample_pipeline(
        month="2026-11",
        chains=(("blitz", "1300_1600"), ("rapid", "1600_1900")),
    )
    assert [step.name for step in sample.steps] == ["StreamSampleDump"]
    load = build_dump_load_pipeline(speed="blitz", bucket="1300_1600")
    assert [step.name for step in load.steps] == ["LoadIngestedFilesToDB"]
    load_step = load.steps[0]
    assert isinstance(load_step, LoadIngestedFilesToDB)
    assert load_step.table_metadata.schema_name == "baseline_dump"
    assert load_step.table_metadata.table_name == "raw_games"


def test_month_dump_stream_decompresses_without_saving_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if shutil.which("zstd") is None:
        pytest.skip("zstd is required to stream a .zst dump")
    source = Path(__file__).parent / "neural_network" / "fixtures" / "lichess_dump_sample.pgn"
    compressed = tmp_path / "sample.pgn.zst"
    subprocess.run(["zstd", "-q", "-o", str(compressed), str(source)], check=True)
    payload = compressed.read_bytes()

    class _Response:
        def __init__(self) -> None:
            self.status_code = 200
            self.headers = {"Content-Length": str(len(payload))}

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, chunk_size: int):
            del chunk_size
            yield payload

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        "chess_teacher.pipelines.baseline_dump.pipeline_steps.requests.get",
        lambda *args, **kwargs: _Response(),
    )
    with open_month_dump_text("2026-11") as stream:
        text = stream.read()
    assert "keepboth" in text
    assert list(tmp_path.glob("*.pgn")) == []


def test_month_dump_stream_resumes_from_the_next_zstd_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if shutil.which("zstd") is None:
        pytest.skip("zstd is required to stream a .zst dump")
    source = Path(__file__).parent / "neural_network" / "fixtures" / "lichess_dump_sample.pgn"
    first = tmp_path / "first.pgn.zst"
    second = tmp_path / "second.pgn.zst"
    subprocess.run(["zstd", "-q", "-o", str(first), str(source)], check=True)
    subprocess.run(["zstd", "-q", "-o", str(second), str(source)], check=True)
    first_frame = first.read_bytes()
    payload = first_frame + second.read_bytes()
    calls: list[int] = []

    class _Response:
        def __init__(self, body: bytes, *, status_code: int, fail_after: int | None = None) -> None:
            self.status_code = status_code
            self.headers = {"Content-Length": str(len(body))}
            self._body = body
            self._fail_after = fail_after

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, chunk_size: int):
            del chunk_size
            if self._fail_after is None:
                yield self._body
                return
            yield self._body[: self._fail_after]
            raise ConnectionError("dropped dump stream")

        def close(self) -> None:
            return None

    def _get(url: str, headers=None, timeout=None, stream=None):
        del url, timeout, stream
        offset = 0
        if headers and "Range" in headers:
            offset = int(headers["Range"].removeprefix("bytes=").removesuffix("-"))
        calls.append(offset)
        body = payload[offset:]
        if offset == 0:
            return _Response(body, status_code=200, fail_after=len(first_frame))
        return _Response(body, status_code=206)

    monkeypatch.setattr(
        "chess_teacher.pipelines.baseline_dump.pipeline_steps.requests.get",
        _get,
    )
    with open_month_dump_text("2026-11") as stream:
        text = stream.read()
    assert text.count("keepboth") == 2
    assert calls[0] == 0
    assert calls[1] == len(first_frame)


def test_month_dump_stream_reads_a_large_frame_line_by_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if shutil.which("zstd") is None:
        pytest.skip("zstd is required to stream a .zst dump")
    source = tmp_path / "large.pgn"
    source.write_text(
        ('[Event "Rated Blitz game"]\n' + ("1. e4 e5\n" * 20) + "\n") * 4000, encoding="utf-8"
    )
    compressed = tmp_path / "large.pgn.zst"
    subprocess.run(["zstd", "-q", "-o", str(compressed), str(source)], check=True)
    payload = compressed.read_bytes()

    class _Response:
        def __init__(self) -> None:
            self.status_code = 200
            self.headers = {"Content-Length": str(len(payload))}

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, chunk_size: int):
            del chunk_size
            yield payload

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        "chess_teacher.pipelines.baseline_dump.pipeline_steps.requests.get",
        lambda *args, **kwargs: _Response(),
    )
    started = time.perf_counter()
    lines = 0
    with open_month_dump_text("2026-11") as stream:
        for _line in stream:
            lines += 1
    elapsed_s = time.perf_counter() - started
    assert lines == 4000 * 22
    assert elapsed_s < 2.0


def test_failed_stream_writes_no_sample_files(monkeypatch: pytest.MonkeyPatch) -> None:
    storage = MagicMock()

    def _boom(month: str):
        del month
        raise RuntimeError("stream failed")

    monkeypatch.setattr(
        "chess_teacher.pipelines.baseline_dump.pipeline_steps.open_month_dump_text",
        _boom,
    )
    step = StreamSampleDumpStep(
        month="2026-11",
        chains=(("blitz", "1300_1600"),),
        storage=storage,
    )
    with pytest.raises(RuntimeError, match="stream failed"):
        step.run(MagicMock(), MagicMock())
    storage.write_text_atomic.assert_not_called()
    storage.delete_keys.assert_not_called()


def test_dump_preprocess_step_reads_the_dump_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "chess_teacher.utils.pipeline_utils.transformations.get_db_client",
        lambda: MagicMock(),
    )
    step = RawGamesToGamesStep(
        raw_games_class=DumpRawGame,
        games_class=DumpGame,
        accounts_class=DumpAccount,
    )
    join = next(
        item for item in step.transformations if isinstance(item, JoinWithTableTransformation)
    )
    assert step.source_table_metadata.schema_name == "baseline_dump"
    assert step.table_metadata.schema_name == "baseline_dump"
    assert join.with_table_metadata.schema_name == "baseline_dump"
    assert Game.get_metadata().schema_name == "games"


def test_dump_training_uses_larger_batches_and_more_epochs() -> None:
    scheme = DumpBaselineTraining(
        speed="blitz",
        bucket="1300_1600",
        account_id="acct",
        artifact_dir=Path("storage/rating-baselines/blitz/1300_1600"),
    )
    assert scheme.epochs == DUMP_EPOCHS
    assert scheme.batch_size == DUMP_BATCH_SIZE
    assert DUMP_MAX_MOVES_PER_BATCH > MAX_MOVES_PER_BASELINE_BATCH
    assert scheme.min_new_moves == 1
    assert DumpMove.get_metadata().schema_name == "baseline_dump"


def test_arena_anchor_stays_inside_stockfish_uci_elo() -> None:
    assert bucket_arena_rating("1300_1600") == 1450
    assert arena_anchor_for_bucket("under_700") == 1320
    assert arena_anchor_for_bucket("1300_1600") == 1450
    assert arena_anchor_for_bucket("over_2200") == 2350


def test_dump_subject_round_trip() -> None:
    spec = dump_subject_spec("rapid", "1600_1900")
    assert spec == "dump:rapid:1600_1900"
    assert parse_dump_subject(spec) == ("rapid", "1600_1900")
