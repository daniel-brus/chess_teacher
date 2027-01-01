"""Unit tests for Lichess dump sampling used by rating-band baselines."""

from __future__ import annotations

from pathlib import Path

import pytest

from chess_teacher.pipelines.baseline_dump import lichess_dump_sample
from chess_teacher.pipelines.baseline_dump.lichess_dump_sample import (
    DEFAULT_GAMES_PER_PLAYER_CAP,
    DEFAULT_RECORDS_PER_BUCKET_CAP,
    estimated_duration_seconds,
    lichess_speed_from_duration,
    parse_time_control,
    rating_in_bucket,
    sample_lichess_chains,
    sample_lichess_dump,
)

FIXTURE_PGN = Path(__file__).parent / "neural_network" / "fixtures" / "lichess_dump_sample.pgn"
BUCKET = "1300_1600"


def _identity_convert(lichess_rating: int, speed: str) -> int:
    del speed
    return lichess_rating


def _shift_convert(lichess_rating: int, speed: str) -> int:
    del speed
    return lichess_rating - 200


def _sample(
    path: Path = FIXTURE_PGN,
    *,
    speed: str = "blitz",
    bucket: str = BUCKET,
    convert_rating=_identity_convert,
    seed: int = 7,
    games_per_player_cap: int = DEFAULT_GAMES_PER_PLAYER_CAP,
    records_cap: int = DEFAULT_RECORDS_PER_BUCKET_CAP,
    workers: int = 1,
):
    return sample_lichess_dump(
        path,
        speed=speed,
        bucket=bucket,
        convert_rating=convert_rating,
        seed=seed,
        games_per_player_cap=games_per_player_cap,
        records_cap=records_cap,
        workers=workers,
    )


def test_default_cap_is_named_constant() -> None:
    assert DEFAULT_GAMES_PER_PLAYER_CAP == 40
    assert DEFAULT_RECORDS_PER_BUCKET_CAP == 100_000


def test_lichess_duration_speed_bands() -> None:
    assert parse_time_control("180+2") == (180, 2)
    assert estimated_duration_seconds(180, 2) == 260
    assert lichess_speed_from_duration(180) == "blitz"
    assert lichess_speed_from_duration(479) == "blitz"
    assert lichess_speed_from_duration(480) == "rapid"
    assert lichess_speed_from_duration(1499) == "rapid"
    assert lichess_speed_from_duration(1500) is None
    assert lichess_speed_from_duration(179) is None


def test_bucket_edges_are_lower_inclusive_upper_exclusive() -> None:
    assert rating_in_bucket(699, "under_700")
    assert not rating_in_bucket(700, "under_700")
    assert rating_in_bucket(700, "700_1000")
    assert not rating_in_bucket(1000, "700_1000")
    assert rating_in_bucket(2200, "over_2200")
    assert not rating_in_bucket(2199, "over_2200")


def test_keeps_rated_standard_blitz_and_records_training_fields() -> None:
    sample = _sample()
    keepboth = [record for record in sample.records if record.game_id == "keepboth"]
    assert {record.label_side for record in keepboth} == {"white", "black"}
    white = next(record for record in keepboth if record.label_side == "white")
    assert white.site == "https://lichess.org/keepboth"
    assert white.speed == "blitz"
    assert white.white == "Alice"
    assert white.black == "Bob"
    assert white.white_rating == 1500
    assert white.black_rating == 1480
    assert white.moves_uci[:4] == ("e2e4", "e7e5", "g1f3", "b8c6")
    assert white.moves_san[:4] == ("e4", "e5", "Nf3", "Nc6")
    assert white.label_player == "Alice"


def test_skips_variant_bot_unrated_and_wrong_speed() -> None:
    sample = _sample()
    kept_ids = {record.game_id for record in sample.records}
    assert "variant01" not in kept_ids
    assert "botgame1" not in kept_ids
    assert "bullet001" not in kept_ids
    assert "rapid001" not in kept_ids
    assert "classic1" not in kept_ids
    assert "casual01" not in kept_ids
    assert sample.manifest["games_read"] == 13


def test_rapid_sample_keeps_rapid_and_skips_blitz() -> None:
    sample = _sample(speed="rapid")
    kept_ids = {record.game_id for record in sample.records}
    assert kept_ids == {"rapid001"}
    assert all(record.speed == "rapid" for record in sample.records)


def test_bucket_filter_keeps_only_the_in_band_side() -> None:
    sample = _sample()
    oneside = [record for record in sample.records if record.game_id == "oneside1"]
    assert len(oneside) == 1
    assert oneside[0].label_side == "black"
    assert oneside[0].label_player == "Alice"
    assert oneside[0].white_rating == 1100


def test_converter_is_applied_before_bucket_check() -> None:
    sample = _sample(convert_rating=_shift_convert)
    # 1500 Lichess -> 1300 Chess.com, still inside 1300-1600.
    assert any(record.game_id == "keepboth" for record in sample.records)
    shifted_out = _sample(bucket="1600_1900", convert_rating=_shift_convert)
    assert shifted_out.records == ()


def test_per_player_cap_limits_heavy_accounts() -> None:
    sample = _sample(games_per_player_cap=2)
    counts = sample.manifest["per_player_counts"]
    assert isinstance(counts, dict)
    assert counts["Heavy"] == 2
    heavy_records = [record for record in sample.records if record.label_player == "Heavy"]
    assert len(heavy_records) == 2
    assert all(count <= 2 for count in counts.values())


def test_sampling_is_deterministic_for_a_seed() -> None:
    first = _sample(games_per_player_cap=2, seed=11)
    second = _sample(games_per_player_cap=2, seed=11)
    assert first.records == second.records
    assert first.manifest == second.manifest


def test_different_seeds_can_change_capped_games() -> None:
    capped = [
        tuple(
            record.game_id
            for record in _sample(games_per_player_cap=2, seed=seed).records
            if record.label_player == "Heavy"
        )
        for seed in range(20)
    ]
    assert len(set(capped)) > 1


def test_manifest_contains_required_fields() -> None:
    sample = _sample()
    manifest = sample.manifest
    assert manifest["source_path"] == str(FIXTURE_PGN)
    assert manifest["seed"] == 7
    assert manifest["speed"] == "blitz"
    assert manifest["bucket"] == BUCKET
    assert manifest["games_read"] == 13
    assert manifest["games_kept"] == len({record.game_id for record in sample.records})
    assert manifest["players_kept"] == len(manifest["per_player_counts"])
    assert manifest["games_per_player_cap"] == DEFAULT_GAMES_PER_PLAYER_CAP
    assert manifest["records_cap"] == DEFAULT_RECORDS_PER_BUCKET_CAP
    assert "Alice" in manifest["per_player_counts"]


def test_parallel_parse_matches_single_worker_sample() -> None:
    single = _sample(workers=1)
    parallel = _sample(workers=2)
    assert parallel.records == single.records
    assert parallel.manifest == single.manifest


def test_one_pass_matches_separate_bucket_samples() -> None:
    with FIXTURE_PGN.open(encoding="utf-8") as stream:
        samples = sample_lichess_chains(
            stream,
            chains=(("blitz", BUCKET), ("rapid", BUCKET)),
            convert_rating=_identity_convert,
            seed=7,
            source_name=str(FIXTURE_PGN),
            derive_chain_seeds=False,
        )
    blitz = _sample(speed="blitz")
    rapid = _sample(speed="rapid")
    assert samples[("blitz", BUCKET)].records == blitz.records
    assert samples[("rapid", BUCKET)].records == rapid.records
    assert samples[("blitz", BUCKET)].manifest["games_read"] == 13
    assert samples[("rapid", BUCKET)].manifest["games_read"] == 13


def test_sample_logs_start_and_done(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO"):
        _sample()
    messages = [record.getMessage() for record in caplog.records]
    assert any(message.startswith("Dump sample start ") for message in messages)
    assert any(message.startswith("Dump sample done ") for message in messages)


def test_records_cap_bounds_kept_labeled_sides() -> None:
    with FIXTURE_PGN.open(encoding="utf-8") as stream:
        sample = sample_lichess_chains(
            stream,
            chains=(("blitz", BUCKET),),
            convert_rating=_identity_convert,
            seed=7,
            source_name=str(FIXTURE_PGN),
            derive_chain_seeds=False,
            records_cap=3,
            parse_batch_size=1,
        )[("blitz", BUCKET)]
    assert len(sample.records) == 3
    assert sample.manifest["records_cap"] == 3
    assert sample.manifest["games_read"] < 13
    with FIXTURE_PGN.open(encoding="utf-8") as stream:
        again = sample_lichess_chains(
            stream,
            chains=(("blitz", BUCKET),),
            convert_rating=_identity_convert,
            seed=7,
            source_name=str(FIXTURE_PGN),
            derive_chain_seeds=False,
            records_cap=3,
            parse_batch_size=1,
        )[("blitz", BUCKET)]
    assert again.records == sample.records
    assert again.manifest["games_read"] == sample.manifest["games_read"]


def test_games_for_full_chains_are_not_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    parsed: list[str] = []
    original = lichess_dump_sample._parse_game_text

    def spy(game_text: str):
        game = original(game_text)
        if game is not None:
            parsed.append(game.speed)
        return game

    monkeypatch.setattr(lichess_dump_sample, "_parse_game_text", spy)
    with FIXTURE_PGN.open(encoding="utf-8") as stream:
        samples = sample_lichess_chains(
            stream,
            chains=(("blitz", BUCKET), ("rapid", "over_2200")),
            convert_rating=_identity_convert,
            seed=7,
            source_name=str(FIXTURE_PGN),
            records_cap=1,
            parse_batch_size=1,
        )
    assert len(samples[("blitz", BUCKET)].records) == 1
    assert parsed == ["blitz"]


def test_unknown_bucket_and_speed_are_rejected() -> None:
    with pytest.raises(ValueError, match="unknown rating bucket"):
        _sample(bucket="not_a_bucket")
    with pytest.raises(ValueError, match="speed must be"):
        _sample(speed="bullet")
