"""Build every submission deliverable from the result files of the pipeline.

    python scripts/build_deliverables.py                      # reads results/
    python scripts/build_deliverables.py --results path/to/results   # e.g. results downloaded from Kaggle

Writes to docs/: the two Excalidraw method figures (.excalidraw, editable on excalidraw.com, plus .svg/.png), the
pitch deck (PPTX + PDF, no speaker notes) and the two-page write-up (DOCX + PDF). Presenter material (the deck with
speaker notes, its notes pages as PDF, the two-minute script and the form answers) goes to --helpers, outside the
repository. Every number comes from the result files; anything missing is shown as "pending" and listed at the end,
so rerun this after the full run.

Requires python-pptx, python-docx, matplotlib, cairosvg, fonttools; LibreOffice for the PDFs; Chrome or Chromium
for the hand-drawn figures (cairosvg is the fallback). Fonts: Inter and Comic Neue.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
for p in (ROOT / "src", ROOT / "starter" / "src", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))

from deliverables import deck, figure, numbers, panels, texts, writeup  # noqa: E402

STEM = "Can_We_Trust_The_Atoms"


def _ms_office_pdf(path: Path) -> Path | None:
    """Fallback on Windows without LibreOffice: export with Word or PowerPoint through COM."""
    if sys.platform != "win32" or not shutil.which("powershell"):
        return None
    src, dst = str(path.resolve()), str(path.resolve().with_suffix(".pdf"))
    if path.suffix == ".docx":   # 17 = wdFormatPDF
        ps = (f"$w = New-Object -ComObject Word.Application; $d = $w.Documents.Open('{src}', $false, $true); "
              f"$d.SaveAs([ref]'{dst}', [ref]17); $d.Close($false); $w.Quit()")
    elif path.suffix == ".pptx":   # 32 = ppSaveAsPDF
        ps = (f"$p = New-Object -ComObject PowerPoint.Application; $d = $p.Presentations.Open('{src}', $true, $false, "
              f"$false); $d.SaveAs('{dst}', 32); $d.Close(); $p.Quit()")
    else:
        return None
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True,
                       text=True, timeout=300)
    return Path(dst) if r.returncode == 0 and Path(dst).exists() else None


def to_pdf(path: Path) -> Path:
    office = shutil.which("soffice") or shutil.which("libreoffice")
    if not office:
        pdf = _ms_office_pdf(path)
        if pdf is None:
            print(f"LibreOffice not found: {path.name} not converted to PDF")
        return pdf or path
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([office, f"-env:UserInstallation=file://{tmp}/profile", "--headless", "--convert-to", "pdf",
                        "--outdir", str(path.parent), str(path)], check=True, capture_output=True, timeout=300)
    return path.with_suffix(".pdf")


def notes_pdf(pptx: Path, out: Path) -> Path | None:
    """Notes pages (slide above, speaker script below): the copy to read from while recording."""
    office = shutil.which("soffice") or shutil.which("libreoffice")
    if not office:
        return None
    flt = ('pdf:impress_pdf_Export:{"ExportNotesPages":{"type":"boolean","value":"true"},'
           '"ExportOnlyNotesPages":{"type":"boolean","value":"true"}}')
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([office, f"-env:UserInstallation=file://{tmp}/profile", "--headless", "--convert-to", flt,
                        "--outdir", tmp, str(pptx)], check=True, capture_output=True, timeout=300)
        shutil.move(str(Path(tmp) / f"{pptx.stem}.pdf"), out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=None,
                    help="the pipeline's results folder (default: results/, else reports/final, else the latest "
                         "reports/run*)")
    ap.add_argument("--data", type=Path, default=ROOT / "data", help="data folder (for the title image only)")
    ap.add_argument("--helpers", type=Path, default=ROOT.parent / f"{ROOT.name}_presenter",
                    help="folder outside the repository for the deck with notes, the script and the form answers")
    a = ap.parse_args()
    if a.results is None:
        runs = sorted((ROOT / "reports").glob("run*"))
        if (ROOT / "reports" / "final" / "freeze.json").exists():
            runs.append(ROOT / "reports" / "final")
        a.results = ROOT / "results" if (ROOT / "results" / "freeze.json").exists() or not runs else runs[-1]
    print("results:", a.results)
    N = numbers.collect(a.results.resolve())
    method_figs = figure.build(DOCS)
    print("figures:", ", ".join(p.name for p in method_figs.values()))
    figs = panels.build(DOCS / "figures", method_figs, a.data)
    figs.update(panels.results_panels(N, DOCS / "figures"))
    print("deck:", to_pdf(deck.build(DOCS / f"{STEM}_Presentation.pptx", N, figs, [])))
    print("write-up:", to_pdf(writeup.build(DOCS / f"{STEM}_Write-Up.docx", N, figs)))
    # presenter material stays outside the repository: deck with speaker notes, notes pages, script, form answers
    a.helpers.mkdir(parents=True, exist_ok=True)
    pptx = deck.build(a.helpers / f"{STEM}_Presentation_with_Notes.pptx", N, figs, texts.notes(N))
    notes_pdf(pptx, a.helpers / f"{STEM}_Presentation_with_Notes.pdf")
    (a.helpers / f"{STEM}_2min_Pitch.md").write_text(texts.pitch_md(N), encoding="utf-8")
    miss = numbers.missing(N)
    (a.helpers / "SUBMISSION_FORM.md").write_text(texts.form_md(N, miss), encoding="utf-8")
    print("presenter material (not in the repository):", a.helpers)
    if miss:
        print("\nStill pending (rerun after the full run):\n  - " + "\n  - ".join(miss))


if __name__ == "__main__":
    main()
