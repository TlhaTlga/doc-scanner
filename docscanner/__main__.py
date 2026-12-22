"""Command line: python -m docscanner photo1.jpg photo2.jpg -o scan.pdf"""
import argparse
import sys
from pathlib import Path

import cv2
from PIL import Image

from .scanner import DocumentNotFound, scan


def main() -> int:
    parser = argparse.ArgumentParser(prog="docscanner", description=__doc__)
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("scan.pdf"))
    parser.add_argument("-m", "--mode", choices=["color", "gray", "bw"], default="gray")
    args = parser.parse_args()

    pages = []
    for path in args.photos:
        image = cv2.imread(str(path))
        if image is None:
            print(f"error: cannot read {path}", file=sys.stderr)
            return 1
        try:
            page = scan(image, args.mode)
        except DocumentNotFound as error:
            print(f"error: {path}: {error}", file=sys.stderr)
            return 1
        pages.append(Image.fromarray(page if page.ndim == 2 else cv2.cvtColor(page, cv2.COLOR_BGR2RGB)))
        print(f"{path}: {page.shape[1]}x{page.shape[0]} px")

    pages[0].save(args.output, save_all=True, append_images=pages[1:], resolution=150)
    print(f"saved {len(pages)} page(s) to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
