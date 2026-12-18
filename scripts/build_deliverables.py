"""Build every submission deliverable from the result files of the pipeline.

    python scripts/build_deliverables.py                      # reads results/
    python scripts/build_deliverables.py --results path/to/results   # e.g. results downloaded from Kaggle

Writes to docs/, one file per purpose: the two Excalidraw method figures (.excalidraw, editable on excalidraw.com,
plus .svg/.png), the pitch deck (PPTX with the script as speaker notes, PDF without), the two-page write-up (DOCX +
PDF), the recording copy (PDF, each slide above its script), the two-minute script and the form answers.
--presenter-page DIR also writes a full-screen presenter page with a timer to DIR (outside docs/: it repeats the
slides as images). Intermediate panel images go to a temporary folder. Every number comes from the result files;
anything missing is shown as "pending" and listed at the end, so rerun this after the full run.

Requires python-pptx, python-docx, matplotlib, cairosvg, fonttools; LibreOffice for the PDFs; Chrome or Chromium
for the hand-drawn figures (cairosvg is the fallback). Fonts: Inter and Comic Neue.
"""
from __future__ import annotations

import argparse
import json
import os
import re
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


def slide_pngs(slides_pdf: Path, prefix: Path, w: int, h: int) -> list[Path]:
    """One PNG per slide, named <prefix>-<n>.png (n from 1): pdftoppm, else PowerPoint on Windows (from the
    .pptx next to the PDF). Returns the images in slide order."""
    for old in prefix.parent.glob(f"{prefix.name}-*.png"):
        old.unlink()
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-png", "-scale-to-x", str(w), "-scale-to-y", str(h), str(slides_pdf),
                        str(prefix)], check=True)
    elif sys.platform == "win32" and shutil.which("powershell"):
        pptx = slides_pdf.with_suffix(".pptx").resolve()
        ps = (f"$p = New-Object -ComObject PowerPoint.Application; "
              f"$d = $p.Presentations.Open('{pptx}', $true, $false, $false); $i = 1; "
              f"foreach ($s in $d.Slides) {{ $s.Export('{prefix.resolve()}-' + $i + '.png', 'PNG', {w}, {h}); "
              f"$i++ }}; $d.Close(); $p.Quit()")
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], check=True,
                       capture_output=True, timeout=300)
    else:
        raise RuntimeError("no slide renderer: install poppler (pdftoppm) or use PowerPoint on Windows")
    shots = list(prefix.parent.glob(f"{prefix.name}-*.png"))
    for f in shots:  # pdftoppm pads page numbers (slide-01) when there are 10 or more
        f.rename(prefix.parent / f"{prefix.name}-{int(f.stem.rsplit('-', 1)[1])}.png")
    return sorted(prefix.parent.glob(f"{prefix.name}-*.png"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))


def recording_pdf(slides_pdf: Path, N: dict, out: Path, width: int = 1920) -> Path:
    """Recording copy: every page is the exact slide (top 1920 × 1080, crop this in OBS) with its script below.

    All pages have the same size, so the OBS crop stays valid from the first slide to the last."""
    from PIL import Image, ImageDraw, ImageFont
    height = width * 9 // 16
    notes_h = 640
    font_dirs = [Path("/usr/share/fonts/opentype/inter"), Path("/usr/share/fonts/truetype/inter")]
    if sys.platform == "win32":   # system-wide and per-user font folders
        font_dirs += [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
                      Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Windows" / "Fonts"]

    def font(name, size):
        stem = Path(name).stem
        for d in font_dirs:
            for ext in (".otf", ".ttf"):
                try:
                    return ImageFont.truetype(str(d / f"{stem}{ext}"), size)
                except OSError:
                    continue
        return ImageFont.load_default(size)

    def wrap(draw, text, f, w):
        lines, line = [], ""
        for word in text.split():
            t = f"{line} {word}".strip()
            if draw.textlength(t, font=f) <= w:
                line = t
            else:
                lines.append(line)
                line = word
        return lines + [line]

    notes, wpm, t0 = texts.notes(N), 150.0, 0.0
    pages = []
    with tempfile.TemporaryDirectory() as tmp:
        shots = slide_pngs(slides_pdf, Path(tmp) / "s", width, height)
        for k, (shot, note) in enumerate(zip(shots, notes)):
            dur = len(note.split()) / wpm * 60
            page = Image.new("RGB", (width, height + notes_h), "white")
            page.paste(Image.open(shot).convert("RGB").resize((width, height)), (0, 0))
            d = ImageDraw.Draw(page)
            d.rectangle([0, height, width, height + 6], fill="#1F7AE0")  # crop line: everything above is the slide
            head = (f"Slide {k + 1} / {len(notes)}  ·  {int(t0 // 60)}:{int(t0 % 60):02d} - "
                    f"{int((t0 + dur) // 60)}:{int((t0 + dur) % 60):02d}  ·  {len(note.split())} words")
            d.text((50, height + 30), head, font=font("Inter-SemiBold.otf", 30), fill="#5B6B7F")
            d.text((50, height + 78), "Point at: " + texts.cues(N)[k], font=font("Inter-Regular.otf", 28),
                   fill="#C77700")
            for size in (40, 37, 34, 31, 28):
                f = font("Inter-Regular.otf", size)
                lines = wrap(d, note, f, width - 100)
                if len(lines) * size * 1.35 <= notes_h - 150:
                    break
            y = height + 135
            for ln in lines:
                d.text((50, y), ln, font=f, fill="#0B1F3A")
                y += int(size * 1.35)
            pages.append(page)
            t0 += dur
    pages[0].save(out, save_all=True, append_images=pages[1:], resolution=150, quality=95)
    return out


def presenter_page(slides_pdf: Path, N: dict, out: Path) -> Path:
    """Full-screen presenter page <STEM>_Presenter.html in `out`, opened by <STEM>_Presenter.cmd (Windows) or .sh:
    slide at 1440 × 810 top left (crop this in OBS), script on the right, timer below. → / Space: next (the first
    press starts the timer), ←: back, R: reset."""
    out.mkdir(parents=True, exist_ok=True)
    name = f"{STEM}_Presenter"
    slide_pngs(slides_pdf, out / f"{name}_slide", 1440, 810)
    bold = re.compile(r"(?<![\w.])(\d(?:[\d.,]*\d)?\s*(?:percent|times|px|pixel|scenes|images)?)(?![\w])")
    def mmss(t):
        return f"{int(t // 60)}:{int(t % 60):02d}"

    rows, t0 = [], 0.0
    for k, note in enumerate(texts.notes(N)):
        t1 = t0 + len(note.split()) / 150.0 * 60
        rows.append([texts.SLIDE_TITLES[k], round(t1), f"{mmss(t0)}–{mmss(t1)}", bold.sub(r"<b>\1</b>", note),
                     texts.cues(N)[k]])
        t0 = t1
    html = (Path(__file__).parent / "deliverables" / "presenter_template.html").read_text(encoding="utf-8")
    html = (html.replace("__SLIDES__", json.dumps(rows, ensure_ascii=False, indent=1))
            .replace("__TITLE__", "Can we trust the atoms").replace("__N__", str(len(rows)))
            .replace('src="slide-1.png"', f'src="{name}_slide-1.png"').replace("`slide-${", f"`{name}_slide-${{"))
    (out / f"{name}.html").write_bytes(html.encode("utf-8"))
    sh = out / f"{name}.sh"
    sh.write_bytes(b'#!/usr/bin/env bash\n# Opens the presenter page full screen (quit: Alt+F4).\n'
                   b'cd "$(dirname "$0")"\n'
                   b'exec google-chrome --kiosk --new-window --user-data-dir=/tmp/atoms-presenter-profile \\\n'
                   b'  --no-first-run --disable-translate "file://$PWD/' + name.encode() + b'.html"\n')
    sh.chmod(0o755)
    # Windows: the same page in Chrome kiosk mode (quit: Alt+F4)
    (out / f"{name}.cmd").write_bytes(
        b'@echo off\r\nrem Opens the presenter page full screen (quit: Alt+F4).\r\n'
        b'start "" chrome --kiosk --new-window --user-data-dir="%TEMP%\\atoms-presenter-profile" '
        b'--no-first-run --disable-translate "%~dp0' + name.encode() + b'.html"\r\n')
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=None,
                    help="the pipeline's results folder (default: results/, else reports/final, else the latest "
                         "reports/run*)")
    ap.add_argument("--data", type=Path, default=ROOT / "data", help="data folder (for the title image only)")
    ap.add_argument("--presenter-page", type=Path, default=None,
                    help="also write the full-screen presenter page (HTML, slide images, launchers) to this folder")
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
    with tempfile.TemporaryDirectory() as panel_dir:   # panels are inputs of the deck and write-up only
        figs = panels.build(Path(panel_dir), method_figs, a.data)
        figs.update(panels.results_panels(N, Path(panel_dir)))
        # one deck: the script is in the speaker notes; its PDF export shows the slides only
        print("deck:", to_pdf(deck.build(DOCS / f"{STEM}_Presentation.pptx", N, figs, texts.notes(N))))
        print("write-up:", to_pdf(writeup.build(DOCS / f"{STEM}_Write-Up.docx", N, figs)))
    slides_pdf = DOCS / f"{STEM}_Presentation.pdf"
    try:
        print("recording copy:", recording_pdf(slides_pdf, N, DOCS / f"{STEM}_Recording.pdf"))
        if a.presenter_page:
            print("presenter page:", presenter_page(slides_pdf, N, a.presenter_page))
    except (RuntimeError, subprocess.CalledProcessError) as e:
        print(f"recording copy skipped: {e}")
    (DOCS / f"{STEM}_2min_Pitch.md").write_bytes(texts.pitch_md(N).encode("utf-8"))
    miss = numbers.missing(N)
    (DOCS / "SUBMISSION_FORM.md").write_bytes(texts.form_md(N, miss).encode("utf-8"))
    if miss:
        print("\nStill pending (rerun after the full run):\n  - " + "\n  - ".join(miss))


if __name__ == "__main__":
    main()
