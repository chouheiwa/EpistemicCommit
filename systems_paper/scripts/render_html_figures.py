#!/usr/bin/env python3
"""Render Fig. 1 (3 ZLab layout options) and Fig. 2 via Headless Chrome Print-to-PDF.

Hard Gates Enforced:
- 100% pure vector PDF (0 raster images via pdfimages -list).
- 100% CID TrueType FreeSans embedded via @font-face (0 Type 3, 0 DejaVu Sans).
- Exact 7.16 in (IEEEtran textwidth) print geometry, >= 8.5 pt printed font size on EVERY span.
- Strict Princeton ZLab visual grammar:
  * Core 3-color palette (#483e8c deep purple, #1b76d2 blue, #dc8969 warm orange)
  * Crisp 0.85-0.9 pt pure-black borders, white regular text on solid blocks
  * ZERO outer mega-boxes, ZERO diagonal cross-row arrows, ZERO whole-category bolding
  * Short straight pure-black orthogonal arrows with sharp filled black triangular arrowheads
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import fitz
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "systems_paper" / "figures" / "src"
PAPER_FIG_DIR = REPO_ROOT / "systems_paper" / "paper" / "figures"
TMP_OUT_DIR = Path("/tmp/epistemic_zlab_redesign")

CHROME_CANDIDATES = [
    str(Path.home() / ".cache/ms-playwright/chromium-1223/chrome-linux64/chrome"),
    str(Path.home() / ".cache/ms-playwright/chromium-1260/chrome-linux64/chrome"),
    str(Path.home() / ".cache/ms-playwright/chromium-1217/chrome-linux64/chrome"),
    "/usr/bin/google-chrome",
    "/usr/bin/chromium-browser",
    "/usr/bin/chromium",
]

FONT_FACE_CSS = """
@font-face {
  font-family: 'FreeSansZLab';
  src: url('file:///usr/share/fonts/truetype/freefont/FreeSans.ttf') format('truetype');
  font-weight: 400;
  font-style: normal;
}
@font-face {
  font-family: 'FreeSansZLab';
  src: url('file:///usr/share/fonts/truetype/freefont/FreeSansBold.ttf') format('truetype');
  font-weight: 700;
  font-style: normal;
}
@font-face {
  font-family: 'FreeSansZLab';
  src: url('file:///usr/share/fonts/truetype/freefont/FreeSansOblique.ttf') format('truetype');
  font-weight: 400;
  font-style: italic;
}
* {
  box-sizing: border-box;
  -webkit-print-color-adjust: exact !important;
  print-color-adjust: exact !important;
}
html, body {
  margin: 0;
  padding: 0;
  background: #ffffff;
  font-family: 'FreeSansZLab', 'FreeSans', sans-serif;
  color: #111111;
}
"""


def find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        if Path(c).is_file() and os.access(c, os.X_OK):
            return c
    raise RuntimeError("No working Chrome/Chromium binary found for headless print-to-pdf")


def render_html_to_vector_pdf(html_path: Path, pdf_out: Path, chrome_bin: str) -> None:
    raw_pdf = pdf_out.with_suffix(".raw.pdf")
    cmd = [
        chrome_bin,
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--run-all-compositor-stages-before-draw",
        f"--print-to-pdf={raw_pdf}",
        "--print-to-pdf-no-header",
        html_path.as_uri(),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(
        ["pdfcrop", "--margins", "2 2 2 2", str(raw_pdf), str(pdf_out)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw_pdf.unlink(missing_ok=True)


def verify_vector_pdf(pdf_path: Path, label: str) -> dict:
    fonts_out = subprocess.check_output(["pdffonts", str(pdf_path)], text=True)
    imgs_out = subprocess.check_output(["pdfimages", "-list", str(pdf_path)], text=True).splitlines()[2:]
    doc = fitz.open(pdf_path)
    pg = doc[0]
    w_pt, h_pt = pg.rect.width, pg.rect.height
    scale = (7.16 * 72.0) / w_pt
    spans = [
        (s["text"].strip(), s["size"] * scale, s["font"])
        for b in pg.get_text("dict")["blocks"]
        for l in b.get("lines", [])
        for s in l.get("spans", [])
        if s["text"].strip()
    ]
    min_span = min(spans, key=lambda t: t[1]) if spans else ("", 0.0, "")
    has_dejavu = "dejavu" in fonts_out.lower()
    has_type3 = "type 3" in fonts_out.lower()
    print(
        f"[{label}] size={w_pt:.1f}x{h_pt:.1f}pt scale={scale:.3f} "
        f"min_printed={min_span[1]:.2f}pt ({min_span[0]!r}) "
        f"rasters={len(imgs_out)} dejavu={has_dejavu} type3={has_type3}"
    )
    assert len(imgs_out) == 0, f"{label} has raster images!"
    assert not has_dejavu, f"{label} contains DejaVu font!"
    assert not has_type3, f"{label} contains Type 3 font!"
    assert min_span[1] >= 8.5, f"{label} printed font below 8.5pt: {min_span}"
    return {"width_pt": w_pt, "height_pt": h_pt, "min_pt": min_span[1]}


def pdf_to_png(pdf_path: Path, png_path: Path, dpi: int = 200) -> None:
    doc = fitz.open(pdf_path)
    pg = doc[0]
    pix = pg.get_pixmap(dpi=dpi, alpha=False)
    pix.save(str(png_path))


# =============================================================================
# FIG. 1 — OPTION A: DyT-Style Minimalist Dual-Flow + Concrete Rally Strip
# =============================================================================
FIG1_OPTION_A_HTML = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
{FONT_FACE_CSS}
@page {{ size: 7.16in 3.4in; margin: 0; }}
.canvas {{
  width: 512pt;
  padding: 2pt 0;
}}
svg {{
  display: block;
  width: 512pt;
  height: 214pt;
}}
</style>
</head>
<body>
<div class="canvas">
<svg viewBox="0 0 512 214" width="512" height="214" xmlns="http://www.w3.org/2000/svg"
     font-family="FreeSansZLab, FreeSans, sans-serif">
  <defs>
    <marker id="arr" viewBox="0 0 10 8" refX="9" refY="4" markerWidth="6.5" markerHeight="5.2" orient="auto">
      <path d="M 0 0.5 L 9.5 4 L 0 7.5 Z" fill="#111111"/>
    </marker>
  </defs>

  <!-- Subtle vertical center divider only (NO outer boxes) -->
  <line x1="256" y1="6" x2="256" y2="208" stroke="#c8ccd0" stroke-width="0.9"/>

  <!-- Column headers (regular weight, no all-caps, no full bold) -->
  <text x="124" y="16" text-anchor="middle" font-size="10.2" fill="#111111">(a) Existing Decoupled Streaming</text>
  <text x="386" y="16" text-anchor="middle" font-size="10.2" fill="#111111">(b) EpistemicCommit (Ours)</text>

  <!-- ================= LEFT: EXISTING DECOUPLED ================= -->
  <!-- Block 1 -->
  <rect x="24" y="28" width="200" height="28" rx="5" fill="#eceff3" stroke="#111111" stroke-width="0.9"/>
  <text x="124" y="45.2" text-anchor="middle" font-size="9.2" fill="#111111">1080p Video + Per-Frame GPU Calib</text>

  <line x1="124" y1="56" x2="124" y2="73" stroke="#111111" stroke-width="1.05" marker-end="url(#arr)"/>
  <text x="131" y="67.5" text-anchor="start" font-size="8.8" fill="#111111">GPU stall / mutable graph</text>

  <!-- Block 2 -->
  <rect x="24" y="75" width="200" height="28" rx="5" fill="#e1e5ec" stroke="#111111" stroke-width="0.9"/>
  <text x="124" y="92.2" text-anchor="middle" font-size="9.2" fill="#111111">Streaming VLM Token Decoding</text>

  <line x1="124" y1="103" x2="124" y2="120" stroke="#111111" stroke-width="1.05" marker-end="url(#arr)"/>
  <text x="131" y="114.5" text-anchor="start" font-size="8.8" fill="#111111">unverified direct stream</text>

  <!-- Block 3 -->
  <rect x="24" y="122" width="200" height="28" rx="5" fill="#dc8969" stroke="#111111" stroke-width="0.9"/>
  <text x="124" y="139.2" text-anchor="middle" font-size="9.2" fill="#ffffff">Direct Neural TTS &amp; Unsealed Export</text>

  <line x1="124" y1="150" x2="124" y2="164" stroke="#111111" stroke-width="1.05" marker-end="url(#arr)"/>

  <!-- Concrete rally trace (Left) -->
  <rect x="8" y="166" width="234" height="42" rx="4" fill="#fcf0eb" stroke="#111111" stroke-width="0.8"/>
  <text x="125" y="182" text-anchor="middle" font-size="8.8" fill="#111111">v000001: "68 km/h ... 8 bounces" spoken live</text>
  <text x="125" y="198" text-anchor="middle" font-size="8.8" fill="#111111">238/900 leaks | 1.02 s B4 leak | 200/300 stale</text>

  <!-- ================= RIGHT: EPISTEMICCOMMIT ================= -->
  <!-- Block 1 -->
  <rect x="284" y="28" width="204" height="28" rx="5" fill="#1b76d2" stroke="#111111" stroke-width="0.9"/>
  <text x="386" y="45.2" text-anchor="middle" font-size="9.2" fill="#ffffff">AsyncShotCalib (CPU) → Canonical EED</text>

  <line x1="386" y1="56" x2="386" y2="73" stroke="#111111" stroke-width="1.05" marker-end="url(#arr)"/>
  <text x="393" y="67.5" text-anchor="start" font-size="8.8" fill="#111111">immutable snapshot</text>

  <!-- Block 2 -->
  <rect x="284" y="75" width="204" height="28" rx="5" fill="#483e8c" stroke="#111111" stroke-width="0.9"/>
  <text x="386" y="92.2" text-anchor="middle" font-size="9.2" fill="#ffffff">AFDO + 2P-FDC Pre-CAS Joint Gate</text>

  <line x1="386" y1="103" x2="386" y2="120" stroke="#111111" stroke-width="1.05" marker-end="url(#arr)"/>
  <text x="393" y="114.5" text-anchor="start" font-size="8.8" fill="#111111">EED CAS commit</text>

  <!-- Block 3 -->
  <rect x="284" y="122" width="204" height="28" rx="5" fill="#dc8969" stroke="#111111" stroke-width="0.9"/>
  <text x="386" y="139.2" text-anchor="middle" font-size="9.2" fill="#ffffff">EED Cache, Director Gate &amp; Elastic T0-T3</text>

  <line x1="386" y1="150" x2="386" y2="164" stroke="#111111" stroke-width="1.05" marker-end="url(#arr)"/>

  <!-- Concrete rally trace (Right) -->
  <rect x="270" y="166" width="234" height="42" rx="4" fill="#eef4fb" stroke="#111111" stroke-width="0.8"/>
  <text x="387" y="182" text-anchor="middle" font-size="8.8" fill="#111111">v000001: "[AT] 49.9 km/h" → TTS; "[AGG]" held</text>
  <text x="387" y="198" text-anchor="middle" font-size="8.8" fill="#111111"><tspan font-weight="700">0/900 leaks</tspan> | −41.9% TTFA | 99.7% GPU cut</text>
</svg>
</div>
</body>
</html>
"""


# =============================================================================
# FIG. 1 — OPTION B: Wanda-Style Concrete Rally Dataflow Left-vs-Right
# =============================================================================
FIG1_OPTION_B_HTML = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
{FONT_FACE_CSS}
@page {{ size: 7.16in 3.8in; margin: 0; }}
.canvas {{
  width: 512pt;
  padding: 2pt 0;
}}
svg {{
  display: block;
  width: 512pt;
  height: 238pt;
}}
</style>
</head>
<body>
<div class="canvas">
<svg viewBox="0 0 512 238" width="512" height="238" xmlns="http://www.w3.org/2000/svg"
     font-family="FreeSansZLab, FreeSans, sans-serif">
  <defs>
    <marker id="arr" viewBox="0 0 10 8" refX="9" refY="4" markerWidth="6.5" markerHeight="5.2" orient="auto">
      <path d="M 0 0.5 L 9.5 4 L 0 7.5 Z" fill="#111111"/>
    </marker>
  </defs>

  <!-- Shared Concrete Rally Context Bar (Wanda-style concrete numbers upfront) -->
  <rect x="6" y="4" width="500" height="24" rx="4" fill="#f3f1fa" stroke="#111111" stroke-width="0.85"/>
  <text x="256" y="19.2" text-anchor="middle" font-size="9.0" fill="#111111">
    Rally Snapshot Φ(S_EED) [v000001]:   Stroke 4 = 49.9 km/h   |   Stroke 5 = 44.6 km/h   |   Backhand Long = 2 of 6 bounces
  </text>

  <!-- Clean center vertical divider ONLY (no outer boxes) -->
  <line x1="252" y1="36" x2="252" y2="234" stroke="#c8ccd0" stroke-width="0.9"/>

  <!-- Column titles (regular weight) -->
  <text x="125" y="47" text-anchor="middle" font-size="10.0" fill="#111111">(a) Existing Decoupled Pipelines</text>
  <text x="383" y="47" text-anchor="middle" font-size="10.0" fill="#111111">(b) EpistemicCommit (Ours)</text>

  <!-- ================= LEFT PANEL (Existing) ================= -->
  <!-- Step 1: Per-Frame GPU Calib -> VLM Stream -->
  <rect x="8" y="58" width="108" height="28" rx="4" fill="#eceff3" stroke="#111111" stroke-width="0.85"/>
  <text x="62" y="75.2" text-anchor="middle" font-size="8.8" fill="#111111">Per-Frame GPU Calib</text>

  <line x1="116" y1="72" x2="132" y2="72" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>

  <rect x="134" y="58" width="106" height="28" rx="4" fill="#e1e5ec" stroke="#111111" stroke-width="0.85"/>
  <text x="187" y="75.2" text-anchor="middle" font-size="8.8" fill="#111111">Streaming VLM</text>

  <!-- Orthogonal split from Streaming VLM into both unverified clauses -->
  <path d="M 187 86 L 187 98 L 64 98 L 64 104" fill="none" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>
  <line x1="187" y1="98" x2="187" y2="104" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>
  <text x="125" y="94.5" text-anchor="middle" font-size="8.6" fill="#111111">unverified stream</text>

  <!-- Wanda-style concrete token cells -->
  <rect x="8" y="105" width="112" height="26" rx="3" fill="#fbe4da" stroke="#111111" stroke-width="0.8"/>
  <text x="64" y="121.2" text-anchor="middle" font-size="8.7" fill="#111111">"Stroke 4: 68 km/h"</text>

  <rect x="126" y="105" width="114" height="26" rx="3" fill="#fbe4da" stroke="#111111" stroke-width="0.8"/>
  <text x="183" y="121.2" text-anchor="middle" font-size="8.7" fill="#111111">"2 long + 6 = 8 total"</text>

  <!-- Both clauses merge orthogonally into Direct Neural TTS -> Text Cache & Export -->
  <line x1="64" y1="131" x2="64" y2="149" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>
  <path d="M 183 131 L 183 140 L 84 140 L 84 149" fill="none" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>

  <!-- Direct TTS + Cache -->
  <rect x="8" y="151" width="112" height="28" rx="4" fill="#dc8969" stroke="#111111" stroke-width="0.9"/>
  <text x="64" y="168.2" text-anchor="middle" font-size="8.9" fill="#ffffff">Direct Neural TTS</text>

  <line x1="120" y1="165" x2="132" y2="165" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>

  <rect x="134" y="151" width="106" height="28" rx="4" fill="#eceff3" stroke="#111111" stroke-width="0.85"/>
  <text x="187" y="168.2" text-anchor="middle" font-size="8.8" fill="#111111">Text Cache &amp; Export</text>

  <!-- Outcome strip (Left) -->
  <rect x="8" y="191" width="232" height="40" rx="4" fill="#fcf0eb" stroke="#111111" stroke-width="0.8"/>
  <text x="124" y="206.5" text-anchor="middle" font-size="8.7" fill="#111111">Irreversible speech leaks: 238/900 (B0),</text>
  <text x="124" y="222" text-anchor="middle" font-size="8.7" fill="#111111">1.02 s B4 leak, stale cache, 11 GB OOM</text>

  <!-- ================= RIGHT PANEL (EpistemicCommit) ================= -->
  <!-- Row 1: AsyncShotCalib + EED -> 2P-FDC Gate -->
  <rect x="262" y="58" width="116" height="28" rx="4" fill="#1b76d2" stroke="#111111" stroke-width="0.9"/>
  <text x="320" y="75.2" text-anchor="middle" font-size="8.8" fill="#ffffff">AsyncShotCalib + EED</text>

  <line x1="378" y1="72" x2="394" y2="72" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>

  <rect x="396" y="58" width="110" height="28" rx="4" fill="#483e8c" stroke="#111111" stroke-width="0.9"/>
  <text x="451" y="75.2" text-anchor="middle" font-size="8.8" fill="#ffffff">AFDO + 2P-FDC</text>

  <!-- Clean orthogonal split from AFDO + 2P-FDC to Atomic branch (left) and Agg branch (right) -->
  <path d="M 451 86 L 451 95 L 320 95 L 320 103" fill="none" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>
  <line x1="451" y1="95" x2="451" y2="103" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>

  <!-- Wanda-style concrete verified clause cells -->
  <rect x="262" y="105" width="116" height="26" rx="3" fill="#e6f0fb" stroke="#111111" stroke-width="0.8"/>
  <text x="320" y="121.2" text-anchor="middle" font-size="8.7" fill="#111111">"[AT] 49.9 km/h" ok</text>

  <rect x="390" y="105" width="116" height="26" rx="3" fill="#f1eff9" stroke="#111111" stroke-width="0.8"/>
  <text x="448" y="121.2" text-anchor="middle" font-size="8.7" fill="#111111">"[AGG]" held + joint</text>

  <!-- Straight down arrows with crisp short labels -->
  <line x1="320" y1="131" x2="320" y2="149" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>
  <text x="325" y="143" text-anchor="start" font-size="8.6" fill="#111111">CAS</text>

  <line x1="448" y1="131" x2="448" y2="149" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>
  <text x="453" y="143" text-anchor="start" font-size="8.6" fill="#111111">check</text>

  <!-- Side-effect gated outputs -->
  <rect x="262" y="151" width="116" height="28" rx="4" fill="#1b76d2" stroke="#111111" stroke-width="0.9"/>
  <text x="320" y="168.2" text-anchor="middle" font-size="8.8" fill="#ffffff">Stream TTS (−41.9%)</text>

  <rect x="390" y="151" width="116" height="28" rx="4" fill="#dc8969" stroke="#111111" stroke-width="0.9"/>
  <text x="448" y="168.2" text-anchor="middle" font-size="8.8" fill="#ffffff">Safe Fallback &amp; Seal</text>

  <!-- Outcome strip (Right) -->
  <rect x="262" y="191" width="244" height="40" rx="4" fill="#eef4fb" stroke="#111111" stroke-width="0.8"/>
  <text x="384" y="206.5" text-anchor="middle" font-size="8.7" fill="#111111">EED-bound Cache, Director Gate &amp; Elastic T0–T3:</text>
  <text x="384" y="222" text-anchor="middle" font-size="8.7" fill="#111111"><tspan font-weight="700">0/900 leaks</tspan>, 99.7% GPU cut, −93.8% 11 GB SLA</text>
</svg>
</div>
</body>
</html>
"""


# =============================================================================
# FIG. 1 — OPTION C: Dual Horizontal Swimlanes (Pure Left-to-Right Pipeline)
# =============================================================================
FIG1_OPTION_C_HTML = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
{FONT_FACE_CSS}
@page {{ size: 7.16in 3.2in; margin: 0; }}
.canvas {{
  width: 512pt;
  padding: 2pt 0;
}}
svg {{
  display: block;
  width: 512pt;
  height: 190pt;
}}
</style>
</head>
<body>
<div class="canvas">
<svg viewBox="0 0 512 190" width="512" height="190" xmlns="http://www.w3.org/2000/svg"
     font-family="FreeSansZLab, FreeSans, sans-serif">
  <defs>
    <marker id="arr" viewBox="0 0 10 8" refX="9" refY="4" markerWidth="6.5" markerHeight="5.2" orient="auto">
      <path d="M 0 0.5 L 9.5 4 L 0 7.5 Z" fill="#111111"/>
    </marker>
  </defs>

  <!-- ================= TOP SWIMLANE: EXISTING ================= -->
  <text x="6" y="15" text-anchor="start" font-size="9.8" fill="#111111">(a) Existing Decoupled Stack</text>

  <!-- 4 aligned blocks L->R + result box -->
  <rect x="6" y="24" width="84" height="34" rx="5" fill="#eceff3" stroke="#111111" stroke-width="0.85"/>
  <text x="48" y="38.5" text-anchor="middle" font-size="8.7" fill="#111111">Per-Frame</text>
  <text x="48" y="50.5" text-anchor="middle" font-size="8.7" fill="#111111">GPU Calib</text>

  <line x1="90" y1="41" x2="104" y2="41" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>

  <rect x="106" y="24" width="84" height="34" rx="5" fill="#e1e5ec" stroke="#111111" stroke-width="0.85"/>
  <text x="148" y="38.5" text-anchor="middle" font-size="8.7" fill="#111111">Mutable</text>
  <text x="148" y="50.5" text-anchor="middle" font-size="8.7" fill="#111111">VLM Stream</text>

  <line x1="190" y1="41" x2="204" y2="41" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>

  <rect x="206" y="24" width="86" height="34" rx="5" fill="#dc8969" stroke="#111111" stroke-width="0.9"/>
  <text x="249" y="38.5" text-anchor="middle" font-size="8.7" fill="#ffffff">Unverified</text>
  <text x="249" y="50.5" text-anchor="middle" font-size="8.7" fill="#ffffff">Direct TTS</text>

  <line x1="292" y1="41" x2="306" y2="41" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>

  <rect x="308" y="24" width="84" height="34" rx="5" fill="#eceff3" stroke="#111111" stroke-width="0.85"/>
  <text x="350" y="38.5" text-anchor="middle" font-size="8.7" fill="#111111">FIFO Play</text>
  <text x="350" y="50.5" text-anchor="middle" font-size="8.7" fill="#111111">&amp; Export</text>

  <line x1="392" y1="41" x2="406" y2="41" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>

  <rect x="408" y="20" width="98" height="42" rx="4" fill="#fcf0eb" stroke="#111111" stroke-width="0.8"/>
  <text x="457" y="34" text-anchor="middle" font-size="8.6" fill="#111111">238/900 leaks</text>
  <text x="457" y="45.5" text-anchor="middle" font-size="8.6" fill="#111111">200/300 stale</text>
  <text x="457" y="57" text-anchor="middle" font-size="8.6" fill="#111111">GPU stall / OOM</text>

  <!-- Failure tags cleanly below arrows -->
  <text x="48" y="71" text-anchor="middle" font-size="8.6" fill="#9e3d1c">F1: GPU block</text>
  <text x="148" y="71" text-anchor="middle" font-size="8.6" fill="#9e3d1c">F2: speech leak</text>
  <text x="249" y="71" text-anchor="middle" font-size="8.6" fill="#9e3d1c">F3: stale cache</text>
  <text x="350" y="71" text-anchor="middle" font-size="8.6" fill="#9e3d1c">F4: seal race</text>

  <!-- Clean dashed horizontal lane separator -->
  <line x1="6" y1="81" x2="506" y2="81" stroke="#c8ccd0" stroke-width="0.9" stroke-dasharray="4 3"/>

  <!-- ================= BOTTOM SWIMLANE: EPISTEMICCOMMIT ================= -->
  <text x="6" y="96" text-anchor="start" font-size="9.8" fill="#111111">(b) EpistemicCommit (Ours)</text>

  <rect x="6" y="105" width="84" height="34" rx="5" fill="#1b76d2" stroke="#111111" stroke-width="0.9"/>
  <text x="48" y="119.5" text-anchor="middle" font-size="8.7" fill="#ffffff">L3: AsyncShot</text>
  <text x="48" y="131.5" text-anchor="middle" font-size="8.7" fill="#ffffff">CPU CAS Calib</text>

  <line x1="90" y1="122" x2="104" y2="122" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>

  <rect x="106" y="105" width="84" height="34" rx="5" fill="#483e8c" stroke="#111111" stroke-width="0.9"/>
  <text x="148" y="119.5" text-anchor="middle" font-size="8.7" fill="#ffffff">L1: Canonical</text>
  <text x="148" y="131.5" text-anchor="middle" font-size="8.7" fill="#ffffff">5-Input EED</text>

  <line x1="190" y1="122" x2="204" y2="122" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>

  <rect x="206" y="105" width="86" height="34" rx="5" fill="#483e8c" stroke="#111111" stroke-width="0.9"/>
  <text x="249" y="119.5" text-anchor="middle" font-size="8.7" fill="#ffffff">L2: AFDO +</text>
  <text x="249" y="131.5" text-anchor="middle" font-size="8.7" fill="#ffffff">2P-FDC Gate</text>

  <line x1="292" y1="122" x2="306" y2="122" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>

  <rect x="308" y="105" width="84" height="34" rx="5" fill="#dc8969" stroke="#111111" stroke-width="0.9"/>
  <text x="350" y="119.5" text-anchor="middle" font-size="8.7" fill="#ffffff">L1/L4: Cache,</text>
  <text x="350" y="131.5" text-anchor="middle" font-size="8.7" fill="#ffffff">Gate &amp; T0-T3</text>

  <line x1="392" y1="122" x2="406" y2="122" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>

  <rect x="408" y="101" width="98" height="42" rx="4" fill="#eef4fb" stroke="#111111" stroke-width="0.8"/>
  <text x="457" y="115" text-anchor="middle" font-size="8.6" fill="#111111"><tspan font-weight="700">0/900 leaks</tspan></text>
  <text x="457" y="126.5" text-anchor="middle" font-size="8.6" fill="#111111">-41.9% TTFA</text>
  <text x="457" y="138" text-anchor="middle" font-size="8.6" fill="#111111">99.7% GPU cut</text>

  <!-- Concrete rally footer strip -->
  <rect x="6" y="154" width="500" height="28" rx="4" fill="#f3f1fa" stroke="#111111" stroke-width="0.8"/>
  <text x="256" y="171.2" text-anchor="middle" font-size="8.8" fill="#111111">
    v000001 walkthrough: "[AT] 49.9 km/h" passes CAS → immediate TTS; "[AGG] 2+6=8 &gt; 6" held → blocked pre-CAS (0 leaks)
  </text>
</svg>
</div>
</body>
</html>
"""


# =============================================================================
# FIG. 2: Streaming Commit Timelines + Orthogonal Fail-Closed CommitParser FSM
# =============================================================================
FIG2_HTML = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
{FONT_FACE_CSS}
@page {{ size: 7.16in 3.2in; margin: 0; }}
.canvas {{
  width: 512pt;
  padding: 2pt 0;
}}
svg {{
  display: block;
  width: 512pt;
  height: 196pt;
}}
</style>
</head>
<body>
<div class="canvas">
<svg viewBox="0 0 512 196" width="512" height="196" xmlns="http://www.w3.org/2000/svg"
     font-family="FreeSansZLab, FreeSans, sans-serif">
  <defs>
    <marker id="arr" viewBox="0 0 10 8" refX="9" refY="4" markerWidth="6.2" markerHeight="5.0" orient="auto">
      <path d="M 0 0.5 L 9.5 4 L 0 7.5 Z" fill="#111111"/>
    </marker>
    <marker id="arr-p" viewBox="0 0 10 8" refX="9" refY="4" markerWidth="6.2" markerHeight="5.0" orient="auto">
      <path d="M 0 0.5 L 9.5 4 L 0 7.5 Z" fill="#483e8c"/>
    </marker>
    <marker id="arr-pl" viewBox="0 0 10 8" refX="1" refY="4" markerWidth="6.2" markerHeight="5.0" orient="auto">
      <path d="M 10 0.5 L 0.5 4 L 10 7.5 Z" fill="#483e8c"/>
    </marker>
  </defs>

  <!-- Subtle divider between (a) and (b) -->
  <line x1="238" y1="6" x2="238" y2="190" stroke="#c8ccd0" stroke-width="0.85"/>

  <!-- ================= (a) STREAMING TIMELINES ================= -->
  <text x="118" y="15" text-anchor="middle" font-size="9.8" fill="#111111">(a) Streaming Commit &amp; TTS Timelines</text>

  <!-- Vertical alignment guide ticks drawn BEHIND timeline bars so they never cut through text -->
  <line x1="102" y1="162" x2="102" y2="177" stroke="#483e8c" stroke-width="0.8" stroke-dasharray="2 2"/>
  <line x1="158" y1="90" x2="158" y2="177" stroke="#483e8c" stroke-width="0.8" stroke-dasharray="2 2"/>

  <!-- Row 1: B0 -->
  <text x="4" y="45" text-anchor="start" font-size="9.0" fill="#111111">B0</text>
  <rect x="30" y="29" width="54" height="25" rx="3" fill="#e8ecf1" stroke="#111111" stroke-width="0.85"/>
  <text x="57" y="44.7" text-anchor="middle" font-size="8.7" fill="#111111">Decode C1</text>
  <rect x="84" y="29" width="84" height="25" rx="3" fill="#dc8969" stroke="#111111" stroke-width="0.85"/>
  <text x="126" y="44.7" text-anchor="middle" font-size="8.7" fill="#ffffff">TTS C1 (Leak)</text>
  <rect x="168" y="29" width="60" height="25" rx="3" fill="#e8ecf1" stroke="#111111" stroke-width="0.85"/>
  <text x="198" y="44.7" text-anchor="middle" font-size="8.7" fill="#111111">TTS C2</text>

  <!-- Row 2: B3 -->
  <text x="4" y="81" text-anchor="start" font-size="9.0" fill="#111111">B3</text>
  <rect x="30" y="65" width="106" height="25" rx="3" fill="#e8ecf1" stroke="#111111" stroke-width="0.85"/>
  <text x="83" y="80.7" text-anchor="middle" font-size="8.7" fill="#111111">Buffer Full Turn</text>
  <rect x="136" y="65" width="22" height="25" rx="3" fill="#483e8c" stroke="#111111" stroke-width="0.85"/>
  <text x="147" y="80.7" text-anchor="middle" font-size="8.7" fill="#ffffff">V</text>
  <rect x="158" y="65" width="70" height="25" rx="3" fill="#1b76d2" stroke="#111111" stroke-width="0.85"/>
  <text x="193" y="80.7" text-anchor="middle" font-size="8.7" fill="#ffffff">Delayed TTS</text>

  <!-- Row 3: B4 -->
  <text x="4" y="117" text-anchor="start" font-size="9.0" fill="#111111">B4</text>
  <rect x="30" y="101" width="54" height="25" rx="3" fill="#e8ecf1" stroke="#111111" stroke-width="0.85"/>
  <text x="57" y="116.7" text-anchor="middle" font-size="8.7" fill="#111111">Decode C1</text>
  <rect x="84" y="101" width="96" height="25" rx="3" fill="#dc8969" stroke="#111111" stroke-width="0.85"/>
  <text x="132" y="116.7" text-anchor="middle" font-size="8.7" fill="#ffffff">Leaked 1.02 s</text>
  <rect x="180" y="101" width="48" height="25" rx="3" fill="#e8ecf1" stroke="#111111" stroke-width="0.85"/>
  <text x="204" y="116.7" text-anchor="middle" font-size="8.7" fill="#111111">Cancel</text>

  <!-- Row 4: Ours -->
  <text x="4" y="153" text-anchor="start" font-size="9.0" font-weight="700" fill="#111111">Ours</text>
  <rect x="30" y="137" width="52" height="25" rx="3" fill="#eef4fb" stroke="#111111" stroke-width="0.85"/>
  <text x="56" y="152.7" text-anchor="middle" font-size="8.7" fill="#111111">Dec [AT]</text>
  <rect x="82" y="137" width="20" height="25" rx="3" fill="#483e8c" stroke="#111111" stroke-width="0.85"/>
  <text x="92" y="152.7" text-anchor="middle" font-size="8.7" fill="#ffffff">V</text>
  <rect x="102" y="137" width="54" height="25" rx="3" fill="#1b76d2" stroke="#111111" stroke-width="0.85"/>
  <text x="129" y="152.7" text-anchor="middle" font-size="8.7" fill="#ffffff">TTS C1</text>
  <rect x="156" y="137" width="72" height="25" rx="3" fill="#483e8c" stroke="#111111" stroke-width="0.85"/>
  <text x="192" y="152.7" text-anchor="middle" font-size="8.7" fill="#ffffff">Hold+Joint V</text>

  <!-- Clean TTFA reduction arrow -->
  <line x1="104" y1="173" x2="156" y2="173" stroke="#483e8c" stroke-width="1.05" marker-start="url(#arr-pl)" marker-end="url(#arr-p)"/>
  <text x="130" y="189" text-anchor="middle" font-size="8.8" fill="#483e8c">−41.9% to −47.6% TTFA P95</text>

  <!-- ================= (b) ORTHOGONAL FAIL-CLOSED FSM ================= -->
  <text x="378" y="15" text-anchor="middle" font-size="9.8" fill="#111111">(b) Fail-Closed CommitParser FSM</text>

  <!-- Top Orthogonal Bypass Rail: OPEN -> COMMIT ("Atomic pass") -->
  <path d="M 281 58 L 281 36 L 474 36 L 474 56" fill="none" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>
  <text x="377" y="31.5" text-anchor="middle" font-size="8.7" fill="#111111">Atomic pass</text>

  <!-- Top Row Boxes (3 solid ZLab blocks, crisp 0.85pt black borders, snug text, generous arrow spacing) -->
  <!-- OPEN -->
  <rect x="246" y="58" width="70" height="38" rx="5" fill="#1b76d2" stroke="#111111" stroke-width="0.85"/>
  <text x="281" y="73.5" text-anchor="middle" font-size="8.9" fill="#ffffff">OPEN</text>
  <text x="281" y="86.5" text-anchor="middle" font-size="8.6" fill="#ffffff">Verify atomic</text>

  <!-- OPEN -> HOLD_BLOCK -->
  <line x1="316" y1="77" x2="340" y2="77" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>
  <text x="328" y="71.5" text-anchor="middle" font-size="8.6" fill="#111111">Dep</text>

  <!-- HOLD_BLOCK -->
  <rect x="342" y="58" width="72" height="38" rx="5" fill="#483e8c" stroke="#111111" stroke-width="0.85"/>
  <text x="378" y="73.5" text-anchor="middle" font-size="8.9" fill="#ffffff">HOLD_BLOCK</text>
  <text x="378" y="86.5" text-anchor="middle" font-size="8.6" fill="#ffffff">Joint check</text>

  <!-- HOLD_BLOCK -> COMMIT -->
  <line x1="414" y1="77" x2="438" y2="77" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>
  <text x="426" y="71.5" text-anchor="middle" font-size="8.6" fill="#111111">Pass</text>

  <!-- COMMIT -->
  <rect x="440" y="58" width="68" height="38" rx="5" fill="#1b76d2" stroke="#111111" stroke-width="0.85"/>
  <text x="474" y="73.5" text-anchor="middle" font-size="8.9" fill="#ffffff">COMMIT</text>
  <text x="474" y="86.5" text-anchor="middle" font-size="8.6" fill="#ffffff">CAS → TTS</text>

  <!-- Strictly Orthogonal Downward Bus to FALLBACK (Fail) -->
  <line x1="281" y1="96" x2="281" y2="132" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>
  <path d="M 362 96 L 362 114 L 324 114 L 324 132" fill="none" stroke="#111111" stroke-width="1.0" marker-end="url(#arr)"/>
  <text x="312" y="109.5" text-anchor="middle" font-size="8.7" fill="#111111">Fail</text>

  <!-- Strictly Orthogonal Dashed Downward Bus to ABORT_DRIFT (EED drift) -->
  <path d="M 396 96 L 396 114 L 428 114 L 428 132" fill="none" stroke="#111111" stroke-width="1.0" stroke-dasharray="3.5 2.5" marker-end="url(#arr)"/>
  <line x1="474" y1="96" x2="474" y2="132" stroke="#111111" stroke-width="1.0" stroke-dasharray="3.5 2.5" marker-end="url(#arr)"/>
  <text x="446" y="109.5" text-anchor="middle" font-size="8.7" fill="#111111">EED drift</text>

  <!-- Bottom Row Boxes (2 solid ZLab blocks, zero overlap) -->
  <rect x="246" y="134" width="120" height="44" rx="5" fill="#dc8969" stroke="#111111" stroke-width="0.85"/>
  <text x="306" y="150" text-anchor="middle" font-size="8.9" fill="#ffffff">FALLBACK</text>
  <text x="306" y="162.5" text-anchor="middle" font-size="8.6" fill="#ffffff">Prefix-safe template</text>
  <text x="306" y="173.5" text-anchor="middle" font-size="8.6" fill="#ffffff">from Φ(S_EED)</text>

  <rect x="382" y="134" width="126" height="44" rx="5" fill="#5c6670" stroke="#111111" stroke-width="0.85"/>
  <text x="445" y="150" text-anchor="middle" font-size="8.9" fill="#ffffff">ABORT_DRIFT</text>
  <text x="445" y="162.5" text-anchor="middle" font-size="8.6" fill="#ffffff">Cancel PlaybackHandle</text>
  <text x="445" y="173.5" text-anchor="middle" font-size="8.6" fill="#ffffff">(0 further emits)</text>
</svg>
</div>
</body>
</html>
"""


def build_comparison_sheet(opt_pngs: list[tuple[str, Path]], out_png: Path) -> None:
    imgs = [(lbl, Image.open(p).convert("RGB")) for lbl, p in opt_pngs]
    max_w = max(im.width for _, im in imgs)
    pad_x = 40
    pad_y = 28
    banner_h = 46
    total_w = max_w + 2 * pad_x
    total_h = pad_y + sum(banner_h + im.height + pad_y for _, im in imgs)

    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font_hdr = ImageFont.truetype("/usr/share/fonts/truetype/freefont/FreeSansBold.ttf", 28)
    except Exception:
        font_hdr = ImageFont.load_default()

    y = pad_y
    for lbl, im in imgs:
        draw.rectangle([pad_x, y, total_w - pad_x, y + banner_h - 6], fill=(242, 244, 248), outline=(180, 186, 196), width=2)
        draw.text((pad_x + 16, y + 7), lbl, fill=(17, 17, 17), font=font_hdr)
        y += banner_h
        x_off = (total_w - im.width) // 2
        canvas.paste(im, (x_off, y))
        y += im.height + pad_y

    canvas.save(out_png)
    print(f"Saved 3-option comparison sheet: {out_png} ({total_w}x{total_h})")


def main() -> int:
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    TMP_OUT_DIR.mkdir(parents=True, exist_ok=True)

    chrome_bin = find_chrome()
    print(f"Using headless Chrome: {chrome_bin}")

    targets = [
        ("fig1_option_a", FIG1_OPTION_A_HTML, TMP_OUT_DIR / "fig1_option_a.pdf", TMP_OUT_DIR / "fig1_option_a.png"),
        ("fig1_option_b", FIG1_OPTION_B_HTML, TMP_OUT_DIR / "fig1_option_b.pdf", TMP_OUT_DIR / "fig1_option_b.png"),
        ("fig1_option_c", FIG1_OPTION_C_HTML, TMP_OUT_DIR / "fig1_option_c.pdf", TMP_OUT_DIR / "fig1_option_c.png"),
        ("fig2", FIG2_HTML, PAPER_FIG_DIR / "fig2.pdf", TMP_OUT_DIR / "fig2.png"),
    ]

    for name, html_str, pdf_out, png_out in targets:
        html_path = SRC_DIR / f"{name}.html"
        html_path.write_text(html_str, encoding="utf-8")
        render_html_to_vector_pdf(html_path, pdf_out, chrome_bin)
        verify_vector_pdf(pdf_out, name)
        pdf_to_png(pdf_out, png_out, dpi=200)

    # Also copy Fig 1 Option B (Wanda concrete rally dataflow) as default fig1.pdf for now (subject to visual inspection)
    shutil.copy2(TMP_OUT_DIR / "fig1_option_b.pdf", PAPER_FIG_DIR / "fig1.pdf")

    build_comparison_sheet(
        [
            ("Option A — DyT-Style Minimalist Dual-Flow + Concrete Rally Strip", TMP_OUT_DIR / "fig1_option_a.png"),
            ("Option B — Wanda-Style Concrete Rally Dataflow Comparison (Default in main.pdf)", TMP_OUT_DIR / "fig1_option_b.png"),
            ("Option C — Dual Horizontal Swimlanes (Pure Left-to-Right Pipeline)", TMP_OUT_DIR / "fig1_option_c.png"),
        ],
        TMP_OUT_DIR / "fig1_3options_compare.png",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
