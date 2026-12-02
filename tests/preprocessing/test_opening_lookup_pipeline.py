"""Opening lookup fetches the lichess TSV files and then refreshes Chess.com titles."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import requests

from chess_teacher.pipelines.preprocessing.chess_com_openings import SlugLookupRefreshResult
from chess_teacher.pipelines.preprocessing.opening_lookup_pipeline import (
    LoadLichessEcoCodesStep,
    RefreshChessComOpeningSlugsStep,
    run_update_opening_lookup_tables_pipeline,
)


class _Response:
    text = "eco\tpgn\nA00\t1. a3\n"

    def raise_for_status(self) -> None:
        return None


def test_lichess_step_fetches_each_eco_file(monkeypatch: pytest.MonkeyPatch) -> None:
    urls: list[str] = []

    def get(url: str, timeout: int = 0) -> _Response:
        del timeout
        urls.append(url)
        return _Response()

    monkeypatch.setattr(
        "chess_teacher.pipelines.preprocessing.opening_lookup_pipeline.requests.get",
        get,
    )
    sources = LoadLichessEcoCodesStep()._resolve_streams(MagicMock(), MagicMock())
    assert [url.rsplit("/", 1)[-1] for url in urls] == ["a.tsv", "b.tsv", "c.tsv", "d.tsv", "e.tsv"]
    assert len(sources) == 5
    assert "A00" in sources[0].stream.getvalue()


def test_lichess_step_surfaces_a_failed_download(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Bad(_Response):
        def raise_for_status(self) -> None:
            raise requests.HTTPError("no")

    monkeypatch.setattr(
        "chess_teacher.pipelines.preprocessing.opening_lookup_pipeline.requests.get",
        lambda *_args, **_kwargs: _Bad(),
    )
    with pytest.raises(requests.HTTPError):
        LoadLichessEcoCodesStep()._resolve_streams(MagicMock(), MagicMock())


def test_refresh_step_reports_the_slug_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "chess_teacher.pipelines.preprocessing.opening_lookup_pipeline.refresh_slug_title_lookup_from_database",
        lambda *_args, **_kwargs: SlugLookupRefreshResult(4, 1, 2, 3),
    )
    context = MagicMock()
    RefreshChessComOpeningSlugsStep(request_delay_s=0).run(MagicMock(), context)
    message = context.progress_success.call_args.args[0]
    assert "2 fetched" in message
    assert "3 unresolved" in message
    assert "4 distinct" in message


def test_pipeline_runs_both_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def run(self):
        seen.extend(step.name for step in self.steps)
        return MagicMock()

    monkeypatch.setattr(
        "chess_teacher.utils.pipeline_utils.pipeline_base.get_db_client",
        lambda: MagicMock(),
    )
    monkeypatch.setattr(
        "chess_teacher.pipelines.preprocessing.opening_lookup_pipeline.Pipeline.run",
        run,
    )
    run_update_opening_lookup_tables_pipeline()
    assert seen == ["LoadLichessEcoCodes", "RefreshChessComOpeningSlugs"]
