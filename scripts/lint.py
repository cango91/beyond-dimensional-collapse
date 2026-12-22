#!/usr/bin/env python3
"""House-rule linter over `src/`, `scripts/`, and `tests/`.

Enforces comment hygiene (no revision/PR/date/audit history, <=3-line `#` blocks),
one-line behavioural docstrings on tests, no source-scan tests, and production size caps.
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import sys
import tokenize
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROD_SOFT_CAP = 300

HISTORY_RE = re.compile(
    r"\bPR ?#\d"
    r"|\b(?:19|20)\d\d-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b"
    r"|\b[Ss]plit out of\b"
    r"|\b(?:[Tt]his|[Ii]t|[Ww]e|[Cc]ode) used to\b"
    r"|\b[Aa]udited\b"
    r"|\bv[1-9]\b"
    r"|\b(?i:tier)[_ -]?\d\b"
    r"|\blegacy\b"
    r"|\breviewer\b"
    r"|\banti-pattern\b"
    r"|\breplaces\b"
    r"|\beliminating prefix\b"
    r"|\bomitted failure"
)

SOURCE_SCAN_RE = re.compile(r"\.read_text\s*\(|open\s*\([^)]*\.(?:py|tex)\b")


def extract_docstrings(tree: ast.AST) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                val = node.body[0].value.value
                if isinstance(val, str):
                    out.append((node.body[0].lineno, val))
    return out


def lint_file(path: Path) -> list[tuple[str, int, str]]:
    rel = path.relative_to(REPO_ROOT).as_posix()
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    issues: list[tuple[str, int, str]] = []

    if rel.startswith("src/") and len(lines) > PROD_SOFT_CAP:
        issues.append(("file-over-cap", 1, f"{len(lines)} lines exceeds {PROD_SOFT_CAP}"))

    tree = ast.parse(text, filename=rel)
    for lineno, doc in extract_docstrings(tree):
        m = HISTORY_RE.search(doc)
        if m:
            issues.append(("history-comment", lineno, f"docstring contains {m.group(0)!r}"))

    comment_lines: list[tuple[int, str]] = []
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT:
            lineno = tok.start[0]
            body = tok.string[1:].strip()
            if lineno == 1 and tok.string.startswith("#!"):
                continue
            comment_lines.append((lineno, body))
            m = HISTORY_RE.search(body)
            if m:
                issues.append(("history-comment", lineno, f"comment contains {m.group(0)!r}: {body[:80]}"))

    # Contiguous full-line `#` blocks stay <= 3 lines.
    run_start = -1
    run_len = 0
    prev_line = -10
    for lineno, _ in comment_lines:
        if lines[lineno - 1].lstrip().startswith("#"):
            if lineno == prev_line + 1:
                run_len += 1
            else:
                if run_len > 3:
                    issues.append(("comment-block-length", run_start, f"{run_len}-line `#` block (max 3)"))
                run_start = lineno
                run_len = 1
            prev_line = lineno
    if run_len > 3:
        issues.append(("comment-block-length", run_start, f"{run_len}-line `#` block (max 3)"))

    if rel.startswith("tests/"):
        for idx, line in enumerate(lines, start=1):
            if SOURCE_SCAN_RE.search(line):
                issues.append(("source-scan-test", idx, line.strip()[:90]))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                doc = ast.get_docstring(node, clean=True)
                if not doc:
                    issues.append(("test-docstring", node.lineno, f"{node.name} lacks a 1-line bar docstring"))
                elif "\n" in doc.strip():
                    issues.append(("test-docstring", node.lineno, f"{node.name} docstring exceeds 1 line"))

    return [(rule, ln, f"{rel}:{ln}: {msg}") for rule, ln, msg in issues]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any violation is found")
    args = parser.parse_args()

    targets: list[Path] = []
    for folder in ("src", "scripts", "tests"):
        targets.extend(sorted((REPO_ROOT / folder).rglob("*.py")))

    all_issues: list[tuple[str, int, str]] = []
    for p in targets:
        all_issues.extend(lint_file(p))

    for rule, _, msg in all_issues:
        print(f"[{rule}] {msg}")

    print(f"Linted {len(targets)} files: {len(all_issues)} violation(s).")
    return 1 if (args.strict and all_issues) else 0


if __name__ == "__main__":
    sys.exit(main())
