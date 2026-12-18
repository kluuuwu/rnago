"""Renders the icon of the app, a plain white lowercase "r" on a dark tile, at each macOS resolution."""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONTS = ("/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/HelveticaNeue.ttc",
         "/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf")


def font(size):
    for path in FONTS:
        if not Path(path).is_file():
            continue
        try:
            face = ImageFont.truetype(path, size)
        except OSError:
            continue
        try:
            face.set_variation_by_name("Semibold")
        except (OSError, ValueError):                              # not a variable font or missing Semibold
            pass
        return face
    raise SystemExit("no system font was found for the icon")


def build(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # Render at 2x (2048x2048) so rounded corners are anti-aliased at every size including 1024x1024.
    icon = Image.new("RGBA", (2048, 2048))
    draw = ImageDraw.Draw(icon)
    draw.rounded_rectangle((200, 200, 1847, 1847), 400, fill="#1b1b1b")
    face = font(1520)
    left, top, right, bottom = draw.textbbox((0, 0), "r", font=face)
    draw.text((1024 - (left + right) / 2, 1024 - (top + bottom) / 2 - 60), "r", font=face, fill="#ffffff")
    for size in (16, 32, 128, 256, 512):
        for scale in (1, 2):
            suffix = "@2x" if scale == 2 else ""
            px = size * scale
            out = icon.resize((px, px), Image.Resampling.LANCZOS)
            out.save(folder / f"icon_{size}x{size}{suffix}.png")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python scripts/icon.py <iconset-dir>")
    build(sys.argv[1])
