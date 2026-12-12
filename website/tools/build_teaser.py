"""Render the two columns of manuscript Figure 3 for a responsive project page."""
from pathlib import Path

import pymupdf


SITE = Path(__file__).resolve().parents[1]


def main():
    assets = SITE / "assets"
    with pymupdf.open(assets / "core400-figure3.pdf") as pdf:
        page = pdf[0]
        # The vertical gutter lies between the ring's callouts and the duration axes.
        split = 480
        for name, left, right in (("composition", 0, split), ("durations", split, page.rect.width)):
            area = pymupdf.Rect(left, 0, right, page.rect.height)
            raster = page.get_pixmap(matrix=pymupdf.Matrix(2.5, 2.5), clip=area)
            raster.save(assets / f"figure3-{name}.png")


if __name__ == "__main__":
    main()
