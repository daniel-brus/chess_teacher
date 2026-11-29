"""Chess.com opening slugs are parsed locally. Titles are parsed from HTML, not the network."""

import polars as pl
import requests

from chess_teacher.pipelines.preprocessing.chess_com_openings import (
    chess_com_opening_slug_from_eco_url,
    chess_com_opening_slug_from_pgn,
    collect_distinct_slugs_from_database,
    fetch_chess_com_opening_title,
    refresh_missing_slug_titles,
    refresh_slug_title_lookup_from_database,
)


def test_slug_comes_from_a_chess_com_openings_url() -> None:
    url = "https://www.chess.com/openings/Italian-Game/"
    assert chess_com_opening_slug_from_eco_url(url) == "Italian-Game"
    assert chess_com_opening_slug_from_eco_url(None) is None
    assert chess_com_opening_slug_from_eco_url("https://lichess.org/opening/Italian") is None
    assert chess_com_opening_slug_from_eco_url("https://www.chess.com/openings/") is None


def test_pgn_without_an_eco_url_has_no_slug() -> None:
    assert chess_com_opening_slug_from_pgn(None) is None
    assert chess_com_opening_slug_from_pgn("1. e4 e5") is None
    pgn = '[ECOUrl "https://www.chess.com/openings/Italian-Game"]\n\n1. e4'
    assert chess_com_opening_slug_from_pgn(pgn) == "Italian-Game"


class _Response:
    def __init__(self, text: str, *, ok: bool = True) -> None:
        self.text = text
        self._ok = ok

    def raise_for_status(self) -> None:
        if not self._ok:
            raise requests.HTTPError("missing")


class _Session:
    def __init__(self, response: _Response) -> None:
        self._response = response

    def get(self, *_args: object, **_kwargs: object) -> _Response:
        return self._response


def test_opening_title_strips_the_site_suffix() -> None:
    page = '<meta property="og:title" content="Italian Game &amp; Evans - Chess Openings">'
    title = fetch_chess_com_opening_title("Italian-Game", session=_Session(_Response(page)))
    assert title == "Italian Game & Evans"


class _LookupDb:
    def __init__(self) -> None:
        self.merged: list[list[dict[str, str]]] = []

    def ensure_metadata(self, _metadata: object) -> None:
        return None

    def read(
        self,
        _metadata: object,
        *,
        columns: list[str],
        where: str | None = None,
        as_polars: bool = False,
    ):
        del where
        if columns == ["slug", "name"]:
            return [
                {"slug": "Italian-Game", "name": "Italian Game"},
                {"slug": "Blank", "name": ""},
            ]
        if as_polars and columns == ["chess_com_opening_slug"]:
            return pl.DataFrame({"chess_com_opening_slug": ["Italian-Game", None]})
        if as_polars and columns == ["raw_pgn"]:
            return pl.DataFrame({
                "raw_pgn": [
                    '[ECOUrl "https://www.chess.com/openings/French-Defense"]\n\n1. e4',
                    "1. e4 e5",
                ]
            })
        raise AssertionError(columns)

    def merge(self, records: list[dict[str, str]], _metadata: object) -> None:
        self.merged.append(records)


def test_games_contribute_stored_slugs_and_slugs_hidden_in_pgn() -> None:
    slugs = collect_distinct_slugs_from_database(_LookupDb())  # type: ignore[arg-type]
    assert slugs == {"Italian-Game", "French-Defense"}


def test_refresh_fetches_only_slugs_without_a_cached_title(monkeypatch) -> None:
    fetched: list[str] = []

    def title(slug: str, *, session: object) -> str | None:
        del session
        fetched.append(slug)
        if slug == "Missing":
            return None
        return slug.replace("-", " ")

    monkeypatch.setattr(
        "chess_teacher.pipelines.preprocessing.chess_com_openings.fetch_chess_com_opening_title",
        title,
    )
    monkeypatch.setattr(
        "chess_teacher.pipelines.preprocessing.chess_com_openings.time.sleep",
        lambda _delay: None,
    )
    db = _LookupDb()
    result = refresh_missing_slug_titles(
        db,  # type: ignore[arg-type]
        {"Italian-Game", "Blank", "French-Defense", "Missing"},
        request_delay_s=0,
    )
    assert fetched == ["Blank", "French-Defense", "Missing"]
    assert result.already_cached == 1
    assert result.fetched == 2
    assert result.unresolved == 1
    saved = {(row["slug"], row["name"]) for row in db.merged[0]}
    assert saved == {("Blank", "Blank"), ("French-Defense", "French Defense")}


def test_refresh_from_the_database_does_nothing_when_no_slug_exists(monkeypatch) -> None:
    monkeypatch.setattr(
        "chess_teacher.pipelines.preprocessing.chess_com_openings.collect_distinct_slugs_from_database",
        lambda _db: set(),
    )
    result = refresh_slug_title_lookup_from_database(_LookupDb())  # type: ignore[arg-type]
    assert result.distinct_slugs == 0
    assert result.fetched == 0


def test_opening_title_is_missing_when_the_page_has_no_name() -> None:
    empty = _Session(_Response("<html></html>"))
    assert fetch_chess_com_opening_title("nope", session=empty) is None
    generic = _Session(_Response('<meta property="og:title" content="Chess Openings">'))
    assert fetch_chess_com_opening_title("nope", session=generic) is None
    broken = _Session(_Response("", ok=False))
    assert fetch_chess_com_opening_title("nope", session=broken) is None
