"""Affected-target selection follows the reverse import graph."""

from __future__ import annotations

from pathlib import Path

from scripts.ci.select_affected import select_affected


def test_changed_module_selects_importing_tests(tmp_path: Path) -> None:
    _write_tree(tmp_path)
    selection = select_affected(tmp_path, ["src/chess_teacher/utils/client.py"])
    assert selection.mode == "subset"
    assert selection.pytest_paths == (
        "tests/test_app.py",
        "tests/test_client.py",
    )
    assert selection.lint_paths == ("src/chess_teacher/utils/client.py",)
    assert "src/chess_teacher/utils/client.py" in selection.mypy_paths
    assert "src/chess_teacher/app.py" in selection.mypy_paths


def test_changed_test_file_runs_itself(tmp_path: Path) -> None:
    _write_tree(tmp_path)
    selection = select_affected(tmp_path, ["tests/test_client.py"])
    assert selection.mode == "subset"
    assert selection.pytest_paths == ("tests/test_client.py",)
    assert selection.mypy_paths == ()


def test_docs_only_change_skips_code_jobs(tmp_path: Path) -> None:
    _write_tree(tmp_path)
    selection = select_affected(tmp_path, ["README.md", ".agents/skills/demo/SKILL.md"])
    assert selection.mode == "skip"
    assert selection.pytest_paths == ()
    assert selection.lint_paths == ()


def test_dot_github_workflow_path_is_not_stripped(tmp_path: Path) -> None:
    _write_tree(tmp_path)
    selection = select_affected(
        tmp_path,
        [".github/workflows/cursor-implement-webhook.yml"],
    )
    assert selection.mode == "skip"


def test_conftest_change_runs_the_full_suite(tmp_path: Path) -> None:
    _write_tree(tmp_path)
    selection = select_affected(tmp_path, ["tests/conftest.py"])
    assert selection.mode == "full"


def test_lazy_function_import_is_followed(tmp_path: Path) -> None:
    _write_tree(tmp_path)
    selection = select_affected(tmp_path, ["src/chess_teacher/utils/lazy_dep.py"])
    assert selection.mode == "subset"
    assert "tests/test_lazy.py" in selection.pytest_paths


def test_string_module_name_is_followed(tmp_path: Path) -> None:
    _write_tree(tmp_path)
    selection = select_affected(tmp_path, ["src/chess_teacher/worker.py"])
    assert selection.mode == "subset"
    assert "tests/test_spawn.py" in selection.pytest_paths


def test_metadata_change_seeds_package_and_sync_test(tmp_path: Path) -> None:
    _write_tree(tmp_path)
    selection = select_affected(tmp_path, ["src/chess_teacher/platform/metadata.yml"])
    assert selection.mode == "subset"
    assert "tests/utils/test_table_data_class.py" in selection.pytest_paths
    assert "tests/test_account.py" in selection.pytest_paths


def test_real_client_change_selects_known_importers() -> None:
    repo = Path(__file__).resolve().parents[2]
    selection = select_affected(
        repo,
        ["src/chess_teacher/utils/engine_worker/client.py"],
    )
    assert selection.mode == "subset"
    assert "tests/utils/test_engine_worker_client.py" in selection.pytest_paths
    assert "tests/pipelines/neural_network/test_engine_worker_app.py" in selection.pytest_paths
    assert "tests/pipelines/neural_network/test_engine_batch.py" in selection.pytest_paths


def _write_tree(root: Path) -> None:
    files = {
        "src/chess_teacher/__init__.py": "",
        "src/chess_teacher/utils/__init__.py": "",
        "src/chess_teacher/utils/client.py": "VALUE = 1\n",
        "src/chess_teacher/utils/lazy_dep.py": "VALUE = 2\n",
        "src/chess_teacher/worker.py": "VALUE = 3\n",
        "src/chess_teacher/app.py": ("from chess_teacher.utils.client import VALUE\n"),
        "src/chess_teacher/lazy_user.py": (
            "def load() -> int:\n"
            "    from chess_teacher.utils.lazy_dep import VALUE\n"
            "    return VALUE\n"
        ),
        "src/chess_teacher/spawn.py": ('WORKER = "chess_teacher.worker"\n'),
        "src/chess_teacher/platform/__init__.py": "",
        "src/chess_teacher/platform/account.py": "VALUE = 4\n",
        "src/chess_teacher/platform/metadata.yml": "account: {}\n",
        "tests/test_client.py": (
            "from chess_teacher.utils.client import VALUE\n\n"
            "def test_value() -> None:\n"
            "    assert VALUE == 1\n"
        ),
        "tests/test_app.py": (
            "from chess_teacher.app import VALUE\n\n"
            "def test_value() -> None:\n"
            "    assert VALUE == 1\n"
        ),
        "tests/test_lazy.py": (
            "from chess_teacher.lazy_user import load\n\n"
            "def test_load() -> None:\n"
            "    assert load() == 2\n"
        ),
        "tests/test_spawn.py": (
            "from chess_teacher.spawn import WORKER\n\n"
            "def test_worker() -> None:\n"
            "    assert WORKER.endswith('worker')\n"
        ),
        "tests/test_account.py": (
            "from chess_teacher.platform.account import VALUE\n\n"
            "def test_value() -> None:\n"
            "    assert VALUE == 4\n"
        ),
        "tests/utils/test_table_data_class.py": ("def test_sync() -> None:\n    assert True\n"),
        "tests/conftest.py": "",
        "README.md": "docs\n",
    }
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
