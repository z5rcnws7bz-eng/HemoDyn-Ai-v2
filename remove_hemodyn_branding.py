from pathlib import Path
from PIL import Image, ImageDraw
import re
import shutil

ROOT = Path.home() / "Documents" / "HemoDyn-Ai-v2"
SOURCE = ROOT / "poster_figures"
OUTPUT = ROOT / "poster_figures_clean"

# Percentage of image height occupied by branded headings.
HEADER_CROP = {
    "01": 0.060,
    "02": 0.055,
    "03": 0.055,
    "04": 0.000,
    "05": 0.105,
    "06": 0.120,
    "07": 0.090,
}

def clean_svg(source, target):
    text = source.read_text(encoding="utf-8")

    pattern = (
        r"(?i)\bHemoDyn[\s_-]*AI\b"
        r"(?:\s*(?:\||:|—|–|-)\s*)?"
    )

    text, count = re.subn(pattern, "", text)

    target.write_text(text, encoding="utf-8")
    print(f"SVG: {source.name} | removed {count} occurrence(s)")

def clean_png(source, target):
    image = Image.open(source).convert("RGB")
    width, height = image.size

    prefix = source.name[:2]
    crop_fraction = HEADER_CROP.get(prefix, 0)

    # Original PNG figures contain branding.
    # The regenerated 600-DPI plots already use neutral titles.
    if "original_png" not in source.parts:
        image.save(target, format="PNG")
        print(f"PNG preserved: {source.name}")
        return

    # The combined ML panel contains an additional branded
    # heading above its left-side comparison plots.
    if prefix == "07":
        draw = ImageDraw.Draw(image)
        draw.rectangle(
            (
                int(width * 0.10),
                int(height * 0.135),
                int(width * 0.60),
                int(height * 0.205),
            ),
            fill="white",
        )

    # Remove the top title without resampling the data area.
    top = int(height * crop_fraction)

    if top > 0:
        image = image.crop((0, top, width, height))

    image.save(target, format="PNG")
    print(f"PNG cleaned: {source.name}")

def main():
    if not SOURCE.exists():
        raise SystemExit(
            f"Cannot find {SOURCE}. Import the poster ZIP first."
        )

    count = 0

    for file in sorted(SOURCE.rglob("*")):
        if not file.is_file():
            continue

        relative = file.relative_to(SOURCE)
        destination = OUTPUT / relative
        destination.parent.mkdir(parents=True, exist_ok=True)

        extension = file.suffix.lower()

        if extension == ".svg":
            clean_svg(file, destination)
        elif extension == ".png":
            clean_png(file, destination)
        else:
            shutil.copy2(file, destination)

        count += 1

    print()
    print(f"Processed {count} files.")
    print(f"Clean poster figures: {OUTPUT}")
    print("Original files were not modified.")

if __name__ == "__main__":
    main()
