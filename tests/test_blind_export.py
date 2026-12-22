"""Regression tests for double-blind source and supplementary scrubbing."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from export_openreview_bundle import (  # noqa: E402
    FIXED_ZIP_DATETIME,
    FIXED_ZIP_EXTERNAL_ATTR,
    FORBIDDEN_BLIND_TOKENS,
    _audit_pdf_bytes,
    _scrub_license,
    _scrub_project_metadata,
    _scrub_readme,
    _write_deterministic_entry,
    strip_for_blind_review,
)

SYNTHETIC_SLUG = "example-public-repo"
SYNTHETIC_ACCOUNT = "example-user-42"
SYNTHETIC_AUTHOR_A = "Alice Example"
SYNTHETIC_AUTHOR_B = "Bob Sample"


def test_blind_tex_removes_authors_public_url_and_final_branch() -> None:
    """Blind TeX strips identities, public links, and preprint-only branches."""
    tex = (
        "\\author{\n" + SYNTHETIC_AUTHOR_A + " \\And " + SYNTHETIC_AUTHOR_B + "\n}\n"
        "\\iclrfinalcopy\n"
        "\\ificlrfinal\n"
        "Source at \\url{https://github.com/" + SYNTHETIC_ACCOUNT + "/" + SYNTHETIC_SLUG + "}.\n"
        "\\else\n"
        "Source in the anonymized supplementary archive.\n"
        "\\fi\n"
    )
    blind = strip_for_blind_review(tex)
    assert "\\author{Anonymous Authors}" in blind
    assert SYNTHETIC_AUTHOR_A not in blind
    assert SYNTHETIC_AUTHOR_B not in blind
    assert "github.com/" + SYNTHETIC_ACCOUNT not in blind
    assert SYNTHETIC_SLUG not in blind
    assert "anonymized supplementary archive" in blind
    assert "\\iclrfinalcopy" in blind  # Only as an inactive comment.
    for line in blind.splitlines():
        if "\\iclrfinalcopy" in line:
            assert line.lstrip().startswith("%")


def test_project_metadata_and_readme_remove_public_repository_slug() -> None:
    """Package metadata and README replace public repository identifiers without corrupting dependencies."""
    pyproject_meta = '[project]\nname = "' + SYNTHETIC_SLUG + '"\nversion = "0.1.0"\n'
    cleaned_py = _scrub_project_metadata(pyproject_meta, "pyproject.toml")
    assert SYNTHETIC_SLUG not in cleaned_py
    assert 'name = "anonymous-jepa-score"' in cleaned_py

    uvlock_meta = (
        '[[package]]\nname = "numpy"\nversion = "2.4.6"\n\n'
        '[[package]]\nname = "' + SYNTHETIC_SLUG + '"\nversion = "0.1.0"\nsource = { editable = "." }\n'
    )
    cleaned_lock = _scrub_project_metadata(uvlock_meta, "uv.lock")
    assert SYNTHETIC_SLUG not in cleaned_lock
    assert 'name = "numpy"' in cleaned_lock
    assert 'name = "anonymous-jepa-score"' in cleaned_lock

    readme = _scrub_readme(
        "# Project\nCode: https://github.com/" + SYNTHETIC_ACCOUNT + "/" + SYNTHETIC_SLUG + "\nMIT — see LICENSE\n"
    )
    assert "[anonymous-repository]" in readme
    assert SYNTHETIC_ACCOUNT not in readme


def test_blind_license_is_standard_anonymous_mit() -> None:
    """The blind archive uses standard MIT text without author identities."""
    cleaned = _scrub_license("MIT License\nCopyright " + SYNTHETIC_AUTHOR_A + " and " + SYNTHETIC_AUTHOR_B + "\n")
    assert cleaned.startswith("MIT License\n\nCopyright (c) 2026 Anonymous Authors")
    assert SYNTHETIC_AUTHOR_A not in cleaned
    assert SYNTHETIC_AUTHOR_B not in cleaned


def test_blind_scrubber_rejects_residual_token() -> None:
    """A residual forbidden token fails closed instead of entering the archive."""
    sample_token = FORBIDDEN_BLIND_TOKENS[0]
    with pytest.raises(RuntimeError, match="Residual identifying token"):
        _scrub_project_metadata(
            'name = "example"\ndescription = "by ' + sample_token + '"\n',
            "test",
        )


def test_deterministic_zip_and_pdf_metadata_guards(tmp_path: Path) -> None:
    """Archive entries normalize timestamps/permissions and reject PDF timestamp/filename leaks."""
    zpath = tmp_path / "sample.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        _write_deterministic_entry(zf, "hello.txt", "clean content\n")
    with zipfile.ZipFile(zpath, "r") as zf:
        info = zf.infolist()[0]
        assert info.date_time == FIXED_ZIP_DATETIME
        assert info.external_attr == FIXED_ZIP_EXTERNAL_ATTR
    with pytest.raises(RuntimeError, match="Residual PDF metadata"):
        _audit_pdf_bytes(b"%PDF-1.5\n/CreationDate (D:20260101000000+03'00')\n", "test.pdf")
