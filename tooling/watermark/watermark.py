"""Burn a repeated diagonal text watermark into every page of a PDF.

Each page is rasterized, so the watermark is part of the image and cannot be
removed as a layer, and the output has no selectable text. Each tile gets a
random shift, angle and opacity, so there is no exact pattern to subtract.
"""

import math
import random
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans-Bold.ttf"]


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _text_tile(text: str, font: ImageFont.FreeTypeFont, color: tuple[int, int, int], stroke: int) -> Image.Image:
    """Opaque text on a transparent background, cropped to the text."""
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    left, top, right, bottom = probe.textbbox((0, 0), text, font=font, stroke_width=stroke)
    tile = Image.new("RGBA", (right - left, bottom - top), (0, 0, 0, 0))
    ImageDraw.Draw(tile).text(
        (-left, -top), text, font=font, fill=(*color, 255), stroke_width=stroke, stroke_fill=(*color, 255)
    )
    return tile


def watermark_image(
    page: Image.Image,
    text: str,
    opacity: float = 0.35,
    angle: float = 30.0,
    font_scale: float = 0.035,
    stroke_scale: float = 0.04,
    color: tuple[int, int, int] = (110, 110, 110),
    jitter: float = 0.15,
    rng: random.Random | None = None,
) -> Image.Image:
    """Return the page with `text` tiled diagonally over it.

    font_scale: font size as a fraction of the page diagonal.
    stroke_scale: stroke width as a fraction of the font size (thicker letters).
    jitter: random variation per tile, as a fraction of the spacing (position), of 10 degrees
        (angle) and of the opacity.
    """
    rng = rng or random.Random()
    w, h = page.size
    diag = math.hypot(w, h)
    size = max(8, int(diag * font_scale))
    tile = _text_tile(text, _font(size), color, max(1, int(size * stroke_scale)))
    tw, th = tile.size
    step_u, step_v = tw * 1.25, th * 3.0

    margin = int(math.hypot(tw, th))  # room for tiles that overlap the page edge
    layer = Image.new("RGBA", (w + 2 * margin, h + 2 * margin), (0, 0, 0, 0))
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    half = diag / 2 + margin

    v, row = -half, 0
    while v <= half:
        u = -half + (row % 2) * step_u / 2  # stagger rows
        while u <= half:
            du = u + rng.uniform(-jitter, jitter) * step_u
            dv = v + rng.uniform(-jitter, jitter) * step_v
            # Rotate the grid point (du, dv) around the page centre; y points down on screen.
            x = w / 2 + du * cos + dv * sin
            y = h / 2 - du * sin + dv * cos
            a = angle + rng.uniform(-jitter, jitter) * 10
            op = min(1.0, max(0.05, opacity * (1 + rng.uniform(-jitter, jitter))))
            t = tile.rotate(a, resample=Image.Resampling.BICUBIC, expand=True)
            t.putalpha(t.getchannel("A").point(lambda p, op=op: int(p * op)))
            px, py = int(x - t.width / 2) + margin, int(y - t.height / 2) + margin
            if -t.width < px < layer.width and -t.height < py < layer.height:
                layer.alpha_composite(t, (max(px, 0), max(py, 0)), (max(-px, 0), max(-py, 0)))
            u += step_u
        v += step_v
        row += 1

    layer = layer.crop((margin, margin, margin + w, margin + h))
    return Image.alpha_composite(page.convert("RGBA"), layer).convert("RGB")


def watermark_pdf(
    input_pdf: Path, output_pdf: Path, text: str, dpi: int = 200, seed: int | None = None, **kwargs
) -> Path:
    """Write a rasterized, watermarked copy of `input_pdf` to `output_pdf`.

    seed: None = different random jitter on every run.
    kwargs are passed to watermark_image (opacity, angle, font_scale, stroke_scale, color, jitter).
    """
    rng = random.Random(seed)
    pdf = pdfium.PdfDocument(str(input_pdf))
    try:
        pages = [watermark_image(p.render(scale=dpi / 72).to_pil(), text, rng=rng, **kwargs) for p in pdf]
    finally:
        pdf.close()
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    pages[0].save(output_pdf, "PDF", resolution=dpi, save_all=True, append_images=pages[1:])
    return output_pdf
