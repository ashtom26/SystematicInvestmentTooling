"""Add a watermark to a PDF.

Run cell by cell (# %%) in PyCharm or VS Code, or as a script from the project root:
    uv run --extra watermark python -m watermark.run_watermark path/to/file.pdf ["custom text"]
With no argument, INPUT_PDF below is used.
"""

# %% Configuration
import sys
from datetime import date
from pathlib import Path

from tooling.watermark.watermark import watermark_pdf

INPUT_PDF = Path(r"C:\Users\thoma\Downloads\passeport_murit.pdf")  # overridden by the first command-line argument
OUTPUT_PDF = None  # None = "<input>_filigrane.pdf" next to the input
TEXT = "Document à destination de: Espace Murit"  # overridden by the second argument
ADD_DATE = True  # append today's date to the text, so the copy cannot be reused later
DPI = 200  # render resolution; higher = sharper and larger file
OPACITY = 0.25  # 0 = invisible, 1 = opaque
ANGLE = 30.0  # degrees, counter-clockwise
FONT_SCALE = 0.015  # font size as a fraction of the page diagonal
STROKE_SCALE = 0.04  # extra letter thickness as a fraction of the font size
JITTER = 0.15  # random variation per tile (position, angle, opacity); 0 = regular pattern
SEED = None  # None = different random pattern on every run

args = [a for a in sys.argv[1:] if not a.startswith("-")]  # ignore IDE/console flags
input_pdf = Path(args[0]) if args else INPUT_PDF
text = args[1] if len(args) > 1 else TEXT
if ADD_DATE:
    text = f"{text} – {date.today():%d/%m/%Y}"
output_pdf = Path(OUTPUT_PDF) if OUTPUT_PDF else input_pdf.with_name(f"{input_pdf.stem}_filigrane.pdf")

# %% Run
out = watermark_pdf(
    input_pdf,
    output_pdf,
    text,
    dpi=DPI,
    seed=SEED,
    opacity=OPACITY,
    angle=ANGLE,
    font_scale=FONT_SCALE,
    stroke_scale=STROKE_SCALE,
    jitter=JITTER,
)
print(f"saved {out} | text: {text}")
