"""Chess.com opening slugs are parsed locally. Titles are parsed from HTML, not the network."""

import requests

from chess_teacher.pipelines.preprocessing.chess_com_openings import (
    chess_com_opening_slug_from_eco_url,
    chess_com_opening_slug_from_pgn,
    fetch_chess_com_opening_title,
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


def test_opening_title_is_missing_when_the_page_has_no_name() -> None:
    empty = _Session(_Response("<html></html>"))
    assert fetch_chess_com_opening_title("nope", session=empty) is None
    generic = _Session(_Response('<meta property="og:title" content="Chess Openings">'))
    assert fetch_chess_com_opening_title("nope", session=generic) is None
    broken = _Session(_Response("", ok=False))
    assert fetch_chess_com_opening_title("nope", session=broken) is None
