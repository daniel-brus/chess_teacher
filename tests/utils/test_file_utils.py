"""File helpers raise FileError instead of letting OSError escape a pipeline step."""

from pathlib import Path

import pytest

from chess_teacher.utils.exception_utils import FileError
from chess_teacher.utils.files.file_utils import (
    check_destination_for_write,
    copy_file,
    discover_files,
    ensure_destination_parent,
    move_file,
    remove_file,
    validate_existing_file,
)


def test_validate_rejects_a_missing_path_a_directory_and_a_blank_name(tmp_path: Path) -> None:
    with pytest.raises(FileError, match="does not exist"):
        validate_existing_file(tmp_path / "missing.txt")
    with pytest.raises(FileError, match="directory"):
        validate_existing_file(tmp_path)
    with pytest.raises(FileError, match="no file name"):
        validate_existing_file(Path(tmp_path.anchor))


def test_destination_parent_is_created_and_must_be_a_directory(tmp_path: Path) -> None:
    destination = tmp_path / "nested" / "out.txt"
    ensure_destination_parent(destination)
    assert destination.parent.is_dir()

    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(FileError, match="not a directory"):
        ensure_destination_parent(blocker / "out.txt")
    with pytest.raises(FileError, match="does not exist"):
        ensure_destination_parent(tmp_path / "absent" / "out.txt", mkdir=False)
    with pytest.raises(FileError, match="no file name"):
        ensure_destination_parent(Path(tmp_path.anchor))


def test_existing_destination_needs_overwrite(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    target.write_text("old", encoding="utf-8")
    check_destination_for_write(tmp_path / "fresh.txt")
    with pytest.raises(FileError, match="already exists"):
        check_destination_for_write(target)
    check_destination_for_write(target, overwrite=True)
    with pytest.raises(FileError, match="directory"):
        check_destination_for_write(tmp_path)


def test_discover_lists_matching_files_and_rejects_a_bad_pattern(tmp_path: Path) -> None:
    nested = tmp_path / "sub"
    nested.mkdir()
    keep = nested / "a.jsonl"
    keep.write_text("{}\n", encoding="utf-8")
    (nested / "b.txt").write_text("no", encoding="utf-8")

    assert discover_files(tmp_path, recursive=True, suffix="jsonl") == [keep]
    assert discover_files(keep, recursive=False) == [keep]
    with pytest.raises(FileError, match="does not exist"):
        discover_files(tmp_path / "missing", recursive=True)
    with pytest.raises(FileError, match="not a directory"):
        discover_files(keep, recursive=True)
    with pytest.raises(FileError, match="suffix"):
        discover_files(keep, recursive=False, suffix=".txt")
    with pytest.raises(FileError, match="Invalid glob_pattern"):
        discover_files(tmp_path, recursive=True, glob_pattern="(")
    assert discover_files(tmp_path, recursive=True, glob_pattern="a.jsonl") == [keep]


def test_remove_and_move_and_copy(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("body", encoding="utf-8")
    remove_file(tmp_path / "absent.txt", missing_ok=True)
    with pytest.raises(FileError, match="does not exist"):
        remove_file(tmp_path / "absent.txt")
    with pytest.raises(FileError, match="directory"):
        remove_file(tmp_path)

    moved = tmp_path / "moved.txt"
    move_file(source, moved)
    assert moved.read_text(encoding="utf-8") == "body"
    with pytest.raises(FileError, match="same path"):
        move_file(moved, moved)

    copied = tmp_path / "nested" / "copied.txt"
    copy_file(moved, copied)
    assert copied.read_text(encoding="utf-8") == "body"
    with pytest.raises(FileError, match="already exists"):
        copy_file(copied, moved)
    with pytest.raises(FileError, match="same path"):
        copy_file(copied, copied)
