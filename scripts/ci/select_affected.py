"""Select lint, type-check, and pytest targets from a PR diff.

Develop CI uses the reverse import graph: a changed module pulls in every
module and test that imports it, directly or through another importer.
Unmapped or shared files fall back to the full suite.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_FIRST_PARTY_ROOTS = (
    "chess_teacher",
    "scripts",
    "streamlit_pages",
    "streamlit_utils",
    "streamlit_components",
    "streamlit_app",
)
_SOURCE_ROOTS = (
    "src",
    "scripts",
    "tests",
    "streamlit_pages",
    "streamlit_utils",
    "streamlit_components",
)
_LINT_PREFIXES = (
    "src/",
    "scripts/",
    "tests/",
    "streamlit_pages/",
    "streamlit_utils/",
    "streamlit_app.py",
)
_FULL_SUITE_FILES = frozenset({
    "requirements.txt",
    "requirements-dev.txt",
    "pyproject.toml",
    "pytest.ini",
    ".python-version",
    "tests/conftest.py",
    "tests/streamlit/conftest.py",
    ".github/workflows/ci.yml",
    "scripts/ci/select_affected.py",
})
_FULL_SUITE_PREFIXES = (
    ".github/actions/python-setup/",
    "scripts/ci/",
)
_SKIP_PREFIXES = (
    ".agents/",
    ".github/workflows/cursor-implement-webhook.yml",
    "docs/",
)
_SKIP_SUFFIXES = (".md",)
_STREAMLIT_COMPONENT_PREFIX = "streamlit_components/"


@dataclass(frozen=True)
class Selection:
    mode: str
    reason: str
    lint_paths: tuple[str, ...]
    mypy_paths: tuple[str, ...]
    pytest_paths: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "reason": self.reason,
            "lint_paths": list(self.lint_paths),
            "mypy_paths": list(self.mypy_paths),
            "pytest_paths": list(self.pytest_paths),
        }


def select_affected(repo: Path, changed_files: Iterable[str]) -> Selection:
    changed = tuple(sorted({_norm(path) for path in changed_files if path.strip()}))
    if not changed:
        return Selection("skip", "no changed files", (), (), ())

    if any(_needs_full_suite(path) for path in changed):
        return _full("shared CI, dependency, or fixture file changed")

    index = _RepoIndex.build(repo)
    seed_files: set[Path] = set()
    lint_paths: set[str] = set()
    unclassified: list[str] = []

    for rel in changed:
        if _is_lint_path(rel) and rel.endswith(".py") and (repo / rel).is_file():
            lint_paths.add(rel)
        mapped = index.map_changed_path(rel)
        if mapped is None:
            if _can_skip(rel):
                continue
            mentioned = index.tests_mentioning(rel)
            if mentioned:
                seed_files.update(mentioned)
                continue
            unclassified.append(rel)
            continue
        seed_files.update(mapped)

    if unclassified:
        return _full("unmapped changed files: " + ", ".join(unclassified))

    if not seed_files and not lint_paths:
        return Selection("skip", "no Python or tested files changed", (), (), ())

    affected = index.reverse_closure(seed_files)
    pytest_paths = tuple(sorted(_rel(repo, path) for path in affected if _is_test_file(repo, path)))
    mypy_paths = tuple(
        sorted(
            _rel(repo, path) for path in affected if _is_mypy_file(repo, path) and path.is_file()
        )
    )

    if seed_files and not pytest_paths:
        return _full("changed code has no mapped tests")

    return Selection(
        "subset",
        "reverse import graph",
        tuple(sorted(lint_paths)),
        mypy_paths,
        pytest_paths,
    )


def changed_files_from_git(repo: Path, base: str) -> tuple[str, ...]:
    merge_base = subprocess.check_output(
        ["git", "merge-base", base, "HEAD"],
        cwd=repo,
        text=True,
    ).strip()
    output = subprocess.check_output(
        ["git", "diff", "--name-only", "--diff-filter=ACMRD", merge_base, "HEAD"],
        cwd=repo,
        text=True,
    )
    return tuple(line.strip() for line in output.splitlines() if line.strip())


def _full(reason: str) -> Selection:
    return Selection("full", reason, (), (), ())


def _needs_full_suite(path: str) -> bool:
    if path in _FULL_SUITE_FILES:
        return True
    return any(path.startswith(prefix) for prefix in _FULL_SUITE_PREFIXES)


def _can_skip(path: str) -> bool:
    if path.endswith(_SKIP_SUFFIXES):
        return True
    return any(path == prefix or path.startswith(prefix) for prefix in _SKIP_PREFIXES)


def _is_lint_path(path: str) -> bool:
    return any(path == prefix or path.startswith(prefix) for prefix in _LINT_PREFIXES)


def _is_test_file(repo: Path, path: Path) -> bool:
    rel = _rel(repo, path)
    return rel.startswith("tests/") and path.name.startswith("test_") and path.suffix == ".py"


def _is_mypy_file(repo: Path, path: Path) -> bool:
    rel = _rel(repo, path)
    return path.suffix == ".py" and (rel.startswith("src/") or rel.startswith("scripts/"))


def _norm(path: str) -> str:
    return path.replace("\\", "/").removeprefix("./")


def _rel(repo: Path, path: Path) -> str:
    return path.resolve().relative_to(repo.resolve()).as_posix()


class _RepoIndex:
    def __init__(
        self,
        repo: Path,
        files: dict[str, Path],
        importers: dict[Path, set[Path]],
        package_files: dict[str, set[Path]],
    ) -> None:
        self.repo = repo
        self.files = files
        self.importers = importers
        self.package_files = package_files

    @classmethod
    def build(cls, repo: Path) -> _RepoIndex:
        files: dict[str, Path] = {}
        package_files: dict[str, set[Path]] = defaultdict(set)
        py_files = list(_iter_python_files(repo))
        for path in py_files:
            module = _module_name(repo, path)
            if module:
                files[module] = path
                package_files[module].add(path)
                parent = module
                while "." in parent:
                    parent = parent.rsplit(".", 1)[0]
                    package_files[parent].add(path)

        importers: dict[Path, set[Path]] = defaultdict(set)
        for path in py_files:
            for imported in _imported_modules(repo, path):
                target = _resolve_module(files, imported)
                if target is not None and target != path:
                    importers[target].add(path)
        return cls(repo, files, importers, package_files)

    def map_changed_path(self, rel: str) -> set[Path] | None:
        path = self.repo / rel
        if rel.endswith(".py"):
            if path.is_file():
                return {path}
            module = _module_name(self.repo, path)
            if not module:
                return set()
            seeds = set(self.importers_of_module(module))
            current = self.files.get(module)
            if current is not None:
                seeds.add(current)
            return seeds
        if rel.endswith("metadata.yml"):
            package_dir = path.parent
            return {
                candidate
                for candidate in _iter_python_files(self.repo)
                if candidate.parent == package_dir
            } | {
                test
                for test in _iter_python_files(self.repo)
                if _is_test_file(self.repo, test) and test.name == "test_table_data_class.py"
            }
        if rel.startswith(_STREAMLIT_COMPONENT_PREFIX):
            return {
                candidate
                for candidate in _iter_python_files(self.repo)
                if _rel(self.repo, candidate).startswith("streamlit_components/")
            }
        return None

    def tests_mentioning(self, rel: str) -> set[Path]:
        hits: set[Path] = set()
        name = Path(rel).name
        for path in _iter_python_files(self.repo):
            if not _is_test_file(self.repo, path):
                continue
            text = path.read_text(encoding="utf-8")
            if rel in text or (name != "metadata.yml" and name in text and "/" in rel):
                hits.add(path)
        return hits

    def importers_of_module(self, module: str) -> set[Path]:
        hits: set[Path] = set()
        for path in _iter_python_files(self.repo):
            imported = _imported_modules(self.repo, path)
            if any(name == module or name.startswith(module + ".") for name in imported):
                hits.add(path)
        return hits

    def reverse_closure(self, seeds: set[Path]) -> set[Path]:
        seen: set[Path] = set()
        stack = list(seeds)
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(self.importers.get(current, ()))
        return seen


def _iter_python_files(repo: Path) -> Iterable[Path]:
    streamlit_app = repo / "streamlit_app.py"
    if streamlit_app.is_file():
        yield streamlit_app
    for root_name in _SOURCE_ROOTS:
        root = repo / root_name
        if not root.exists():
            continue
        yield from sorted(path for path in root.rglob("*.py") if path.is_file())


def _module_name(repo: Path, path: Path) -> str | None:
    try:
        rel = path.resolve().relative_to(repo.resolve())
    except ValueError:
        return None
    parts = list(rel.parts)
    if not parts:
        return None
    if parts[0] == "src":
        parts = parts[1:]
    if not parts or parts[0] not in {
        "chess_teacher",
        "scripts",
        "tests",
        "streamlit_pages",
        "streamlit_utils",
        "streamlit_components",
        "streamlit_app.py",
    }:
        if rel.as_posix() == "streamlit_app.py":
            return "streamlit_app"
        return None
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    elif parts[-1].endswith(".py"):
        parts[-1] = parts[-1][:-3]
    if not parts:
        return None
    return ".".join(parts)


def _imported_modules(repo: Path, path: Path) -> set[str]:
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
    except (OSError, SyntaxError):
        return set()
    current = _module_name(repo, path) or ""
    package = current if path.name == "__init__.py" else current.rsplit(".", 1)[0]
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            found.update(_from_import_modules(package, node))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _looks_like_module(node.value):
                found.add(node.value)
    return found


def _from_import_modules(package: str, node: ast.ImportFrom) -> set[str]:
    found: set[str] = set()
    if node.level:
        base = package
        for _ in range(node.level - 1):
            if "." in base:
                base = base.rsplit(".", 1)[0]
            else:
                base = ""
        module = node.module or ""
        prefix = ".".join(part for part in (base, module) if part)
    else:
        prefix = node.module or ""
    if prefix:
        found.add(prefix)
    for alias in node.names:
        if alias.name == "*":
            continue
        found.add(f"{prefix}.{alias.name}" if prefix else alias.name)
    return found


def _resolve_module(files: dict[str, Path], name: str) -> Path | None:
    candidate = name
    while candidate:
        path = files.get(candidate)
        if path is not None:
            return path
        if "." not in candidate:
            return None
        candidate = candidate.rsplit(".", 1)[0]
    return None


def _looks_like_module(value: str) -> bool:
    if "/" in value or " " in value or "." not in value or value.endswith(".py"):
        return False
    parts = value.split(".")
    if not all(part.isidentifier() for part in parts):
        return False
    return parts[0] in _FIRST_PARTY_ROOTS


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--base", default="")
    parser.add_argument("--changed-file", action="append", default=[])
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    repo = args.repo.resolve()
    if args.changed_file:
        changed = tuple(args.changed_file)
    elif args.base:
        changed = changed_files_from_git(repo, args.base)
    else:
        print("provide --base or --changed-file", file=sys.stderr)
        return 2
    selection = select_affected(repo, changed)
    if args.json:
        print(json.dumps(selection.as_dict(), indent=2))
    else:
        print(f"mode={selection.mode}")
        print(f"reason={selection.reason}")
        print("lint_paths=" + " ".join(selection.lint_paths))
        print("mypy_paths=" + " ".join(selection.mypy_paths))
        print("pytest_paths=" + " ".join(selection.pytest_paths))
    return 0


if __name__ == "__main__":
    src = Path(__file__).resolve().parents[2] / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from chess_teacher.utils.process_utils import run_script_main

    run_script_main(main)
