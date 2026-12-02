"""Play-page material scoreboard strips (captured pieces + advantage)."""

from __future__ import annotations

import html

import chess
import streamlit as st

from chess_teacher.utils.chess_utils.material_scoreboard import (
    format_advantage,
    format_captured_symbols,
    side_scoreboard,
)

_SCOREBOARD_CSS = """
div[class*="st-key-play_scoreboard"] [data-testid="stMarkdownContainer"] p {
    margin: 0;
    line-height: 1.4rem;
}
div[class*="st-key-play_scoreboard"] .play-scoreboard {
    display: flex;
    align-items: baseline;
    gap: 0.5rem;
    flex-wrap: wrap;
    min-height: 1.4rem;
    font-size: 1.05rem;
}
div[class*="st-key-play_scoreboard"] .play-scoreboard-name {
    font-weight: 600;
    margin-right: 0.25rem;
}
div[class*="st-key-play_scoreboard"] .play-scoreboard-pieces {
    letter-spacing: 0.05em;
    opacity: 0.92;
}
div[class*="st-key-play_scoreboard"] .play-scoreboard-adv {
    opacity: 0.65;
    font-variant-numeric: tabular-nums;
}
"""


def scoreboard_css() -> str:
    return _SCOREBOARD_CSS


def render_side_scoreboard(
    board: chess.Board,
    *,
    color: chess.Color,
    label: str,
    key: str,
) -> None:
    """Render one side's name, captured pieces, and ``+N`` when ahead."""
    strip = side_scoreboard(board, color)
    captured_color = not color
    pieces = format_captured_symbols(strip.captured, captured_color=captured_color)
    adv = format_advantage(strip.advantage)
    safe_label = html.escape(label)
    pieces_html = (
        f'<span class="play-scoreboard-pieces">{html.escape(pieces)}</span>' if pieces else ""
    )
    adv_html = f'<span class="play-scoreboard-adv">{html.escape(adv)}</span>' if adv else ""
    with st.container(key=key):
        st.markdown(
            '<div class="play-scoreboard">'
            f'<span class="play-scoreboard-name">{safe_label}</span>'
            f"{pieces_html}{adv_html}"
            "</div>",
            unsafe_allow_html=True,
        )
