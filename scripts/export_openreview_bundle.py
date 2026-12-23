#!/usr/bin/env python3
"""Export double-blind OpenReview LaTeX source and code/data supplementary archives."""

from __future__ import annotations

import re
import shutil
import subprocess
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper"

FORBIDDEN_BLIND_TOKENS = (
    "Celik",
    "Çelik",
    "keremsoff",
    "Gologlu",
    "Göloğlu",
    "göloğlu",
    "xn--glolu",
    "cango91",
    "github.com/cango91",
    "beyond-dimensional-collapse",
    "beyond-full-rank",
)


def assert_clean_blind_text(text: str, context: str) -> None:
    for token in FORBIDDEN_BLIND_TOKENS:
        if token.lower() in text.lower():
            raise RuntimeError(f"Residual identifying token {token!r} found in {context}")


def strip_for_blind_review(tex: str) -> str:
    """Anonymize `\\author{...}`, disable `\\iclrfinalcopy`, and keep anonymous `\\ificlrfinal` branches."""
    blind_tex, n_sub = re.subn(
        r"\\author\{.*?\n\}\n",
        r"\\author{Anonymous Authors}\n",
        tex,
        count=1,
        flags=re.DOTALL,
    )
    if n_sub != 1:
        raise RuntimeError("Could not locate \\author{...} block in paper/main.tex")

    blind_tex = re.sub(
        r"^[ \t]*\\iclrfinalcopy\b",
        r"% \\iclrfinalcopy",
        blind_tex,
        flags=re.MULTILINE,
    )

    blind_tex = re.sub(
        r"\\ificlrfinal\b(.*?)(?:\\else\b(.*?))?\\fi\b",
        lambda m: (m.group(2) or "").strip(),
        blind_tex,
        flags=re.DOTALL,
    )

    if re.search(r"^\s*\\iclrfinalcopy\b", blind_tex, flags=re.MULTILINE):
        raise RuntimeError("\\iclrfinalcopy must remain commented out for double-blind submission")

    assert_clean_blind_text(blind_tex, "blind main.tex")
    return blind_tex


def _scrub_readme(readme: str) -> str:
    cleaned = re.sub(r"https?://github\.com/[^\s)\]]+", "[anonymous-repository]", readme)
    cleaned = re.sub(r"\s*\(revision history in \[CHANGELOG\.md\]\(CHANGELOG\.md\)\)", "", cleaned)
    cleaned = re.sub(r"^[ \t]*├── CHANGELOG\.md\r?\n", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\*\*Authors:\*\*.*?\n\n", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(
        r"Copyright © 2026 [^\n.]+\.",
        "Copyright © 2026 Anonymous Authors.",
        cleaned,
    )
    for token in FORBIDDEN_BLIND_TOKENS:
        if "-" in token and "/" not in token:
            cleaned = cleaned.replace(token, "anonymous-jepa-score")
    assert_clean_blind_text(cleaned, "blind README.md")
    return cleaned


def _scrub_project_metadata(text: str, context: str) -> str:
    """Remove the public repository slug from packaged Python metadata while preserving dependency names."""
    cleaned = re.sub(
        r'(\[project\]\s*\n\s*name\s*=\s*)"[^"]+"',
        r'\1"anonymous-jepa-score"',
        text,
    )
    cleaned = re.sub(
        r'(\[\[package\]\]\s*\n\s*name\s*=\s*)"[^"]+"(\s*\n\s*version\s*=\s*"[^"]+"\s*\n\s*source\s*=\s*\{\s*(?:editable|virtual)\s*=\s*"\."\s*\})',
        r'\1"anonymous-jepa-score"\2',
        cleaned,
    )
    for token in FORBIDDEN_BLIND_TOKENS:
        if "-" in token and "/" not in token:
            cleaned = cleaned.replace(f'name = "{token}"', 'name = "anonymous-jepa-score"')
    assert_clean_blind_text(cleaned, context)
    return cleaned


def _scrub_license(lic: str) -> str:
    """Use the standard anonymous MIT text rather than a web-searchable custom license header/footer."""
    del lic  # The source license is intentionally not copied into the blind archive.
    cleaned = """MIT License

Copyright (c) 2026 Anonymous Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
    assert_clean_blind_text(cleaned, "blind LICENSE")
    return cleaned


def _scrub_self_script(src: str) -> str:
    cleaned = re.sub(
        r"FORBIDDEN_BLIND_TOKENS\s*=\s*\(.*?\)",
        'FORBIDDEN_BLIND_TOKENS = ("REDACTED_IN_BLIND_ARCHIVE",)',
        src,
        count=1,
        flags=re.DOTALL,
    )
    for token in FORBIDDEN_BLIND_TOKENS:
        cleaned = re.sub(re.escape(token), "REDACTED_IN_BLIND_ARCHIVE", cleaned, flags=re.IGNORECASE)
    assert_clean_blind_text(cleaned, "blind scripts/export_openreview_bundle.py")
    return cleaned


FIXED_ZIP_DATETIME = (2026, 1, 1, 0, 0, 0)
FIXED_ZIP_EXTERNAL_ATTR = 0o644 << 16


def _write_deterministic_entry(zf: zipfile.ZipFile, arcname: str, data: str | bytes) -> None:
    """Write a zip member with normalized timestamp, Unix mode 0644, and zero host metadata."""
    payload = data.encode("utf-8") if isinstance(data, str) else data
    info = zipfile.ZipInfo(filename=arcname, date_time=FIXED_ZIP_DATETIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = FIXED_ZIP_EXTERNAL_ATTR
    zf.writestr(info, payload)


def _audit_pdf_bytes(raw_bytes: bytes, context: str) -> None:
    for marker in (b"/CreationDate", b"/ModDate", b"/PTEX.FileName"):
        if marker in raw_bytes:
            raise RuntimeError(f"Residual PDF metadata {marker!r} found in {context}")
    latin_view = raw_bytes.decode("latin-1", errors="ignore")
    assert_clean_blind_text(latin_view, f"{context} raw metadata")


def _audit_zip(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            assert_clean_blind_text(info.filename, f"archive path {info.filename}")
            if info.date_time != FIXED_ZIP_DATETIME:
                raise RuntimeError(f"Non-normalized zip timestamp {info.date_time} on {info.filename}")
            if info.external_attr != FIXED_ZIP_EXTERNAL_ATTR:
                raise RuntimeError(f"Non-normalized zip external_attr {hex(info.external_attr)} on {info.filename}")
            raw_bytes = zf.read(info.filename)
            if info.filename.endswith(".pdf"):
                _audit_pdf_bytes(raw_bytes, f"{zip_path.name}:{info.filename}")
                continue
            if info.filename.endswith((".png", ".jpg")):
                continue
            raw = raw_bytes.decode("utf-8", errors="ignore")
            assert_clean_blind_text(raw, f"{zip_path.name}:{info.filename}")


def export_blind_zip(out_zip: Path) -> None:
    tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    blind_tex = strip_for_blind_review(tex)

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        _write_deterministic_entry(zf, "main.tex", blind_tex)
        for fname in ("math_commands.tex", "iclr2027_conference.sty", "iclr2027_conference.bst", "references.bib"):
            _write_deterministic_entry(zf, fname, (PAPER_DIR / fname).read_bytes())
        for fig in sorted((PAPER_DIR / "figures").glob("*.pdf")):
            _write_deterministic_entry(zf, f"figures/{fig.name}", fig.read_bytes())
    _audit_zip(out_zip)
    print(f"Exported double-blind OpenReview LaTeX archive: {out_zip} ({out_zip.stat().st_size // 1024} KB)")


def export_blind_supplementary_zip(out_zip: Path, blind_pdf: Path | None = None) -> None:
    tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    blind_tex = strip_for_blind_review(tex)
    pdf_candidate = blind_pdf if blind_pdf is not None else (PAPER_DIR / "review.pdf")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        _write_deterministic_entry(zf, "README.md", _scrub_readme((REPO_ROOT / "README.md").read_text(encoding="utf-8")))
        _write_deterministic_entry(zf, "LICENSE", _scrub_license((REPO_ROOT / "LICENSE").read_text(encoding="utf-8")))
        for top_file in ("pyproject.toml", "uv.lock"):
            metadata = (REPO_ROOT / top_file).read_text(encoding="utf-8")
            _write_deterministic_entry(zf, top_file, _scrub_project_metadata(metadata, f"blind {top_file}"))
        for folder in ("src", "tests", "results"):
            for p in sorted((REPO_ROOT / folder).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("."):
                    _write_deterministic_entry(zf, p.relative_to(REPO_ROOT).as_posix(), p.read_bytes())
        if (REPO_ROOT / "lean").exists():
            for p in sorted((REPO_ROOT / "lean").rglob("*")):
                if p.is_file() and ".lake" not in p.parts and not p.name.startswith("."):
                    _write_deterministic_entry(zf, p.relative_to(REPO_ROOT).as_posix(), p.read_bytes())
        for p in sorted((REPO_ROOT / "scripts").glob("*.py")):
            rel = p.relative_to(REPO_ROOT).as_posix()
            if p.name == "export_openreview_bundle.py":
                _write_deterministic_entry(zf, rel, _scrub_self_script(p.read_text(encoding="utf-8")))
            else:
                _write_deterministic_entry(zf, rel, p.read_bytes())
        _write_deterministic_entry(zf, "paper/main.tex", blind_tex)
        for fname in ("math_commands.tex", "iclr2027_conference.sty", "iclr2027_conference.bst", "references.bib"):
            _write_deterministic_entry(zf, f"paper/{fname}", (PAPER_DIR / fname).read_bytes())
        for fig in sorted((PAPER_DIR / "figures").glob("*.pdf")):
            _write_deterministic_entry(zf, f"paper/figures/{fig.name}", fig.read_bytes())
        if pdf_candidate.exists():
            if shutil.which("pdftotext"):
                pdf_txt = subprocess.check_output(["pdftotext", str(pdf_candidate), "-"], text=True)
                assert_clean_blind_text(pdf_txt, f"blind PDF {pdf_candidate.name}")
            _write_deterministic_entry(zf, "paper/main.pdf", pdf_candidate.read_bytes())
    _audit_zip(out_zip)
    print(f"Exported double-blind supplementary archive: {out_zip} ({out_zip.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    export_blind_zip(PAPER_DIR / "iclr2027_anonymous_source.zip")
    export_blind_supplementary_zip(PAPER_DIR / "iclr2027_anonymous_supplementary.zip")
