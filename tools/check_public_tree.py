#!/usr/bin/env python3
"""Public repository hygiene scanner (blocks concrete local paths and secret keys)."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXTERNAL_PATTERNS = Path.home() / ".config" / "research-collab" / "private_patterns.txt"

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".venv", "build"}
FORBIDDEN_TRACKED_DIRS = {".idea", ".vscode", ".local"}

BUILTIN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("wsl_mount_path", re.compile(r"/mnt/[a-z]/(?!\.\.\.|<)[A-Za-z0-9_.-]+")),
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\(?!\.\.\.|<user>|user\b)[A-Za-z0-9_.-]+")),
    ("concrete_home_path", re.compile(r"/(?:home|Users)/(?!<user>|user\b|runner\b|\.\.\.)[A-Za-z0-9_.-]+/")),
    ("api_secret_key", re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|AIza[0-9A-Za-z_-]{35})\b")),
)


def load_private_patterns(ext_file: Path) -> list[tuple[str, re.Pattern[str]]]:
    loaded: list[tuple[str, re.Pattern[str]]] = []
    if ext_file.is_file():
        for idx, raw in enumerate(ext_file.read_text(encoding="utf-8").splitlines(), start=1):
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            loaded.append((f"external_private_rule_{idx}", re.compile(s, flags=re.IGNORECASE)))
    env_pat = os.environ.get("RC_PRIVATE_PATTERN", "").strip()
    if env_pat:
        loaded.append(("env_RC_PRIVATE_PATTERN", re.compile(env_pat, flags=re.IGNORECASE)))
    return loaded


def scan_repository(root: Path, ext_file: Path) -> list[str]:
    private_pats = load_private_patterns(ext_file)
    all_pats = [*BUILTIN_PATTERNS, *private_pats]
    self_path = Path(__file__).resolve()
    self_rel = self_path.relative_to(root).as_posix() if self_path.is_relative_to(root) else ""
    violations: list[str] = []

    for p in sorted(root.rglob("*")):
        rel_parts = set(p.relative_to(root).parts)
        if rel_parts & SKIP_DIRS:
            continue
        bad_dirs = rel_parts & FORBIDDEN_TRACKED_DIRS
        if bad_dirs:
            violations.append(f"{p.relative_to(root).as_posix()}: forbidden directory {sorted(bad_dirs)}")
            continue
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        text = p.read_text(encoding="utf-8", errors="replace")
        for line_no, line in enumerate(text.splitlines(), start=1):
            for label, pat in all_pats:
                if rel == self_rel and not label.startswith(("external_", "env_")):
                    continue
                m = pat.search(line)
                if m:
                    violations.append(f"{rel}:{line_no} [{label}] matched '{m.group(0)}'")
    return violations


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify public cleanliness of repository tree.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--private-file", type=Path, default=DEFAULT_EXTERNAL_PATTERNS)
    args = parser.parse_args()

    violations = scan_repository(args.root.resolve(), args.private_file)
    if violations:
        print(f"[FAIL] Public tree hygiene check found {len(violations)} issue(s):", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    ext_status = "loaded" if args.private_file.is_file() else "builtin rules only"
    print(f"[PASS] Public tree is clean (0 leaks; external private patterns: {ext_status}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
