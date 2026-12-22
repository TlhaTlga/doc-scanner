# doc-scanner

[![tests](https://github.com/TlhaTlga/doc-scanner/actions/workflows/tests.yml/badge.svg)](https://github.com/TlhaTlga/doc-scanner/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/Python%203.12-3776AB)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

Turns a tilted phone photo of a page into a flat, clean PDF. It uses classic image processing only, no machine learning.

![A photo, the detected page and the final scan](docs/demo.png)

## Run it

```bash
git clone https://github.com/TlhaTlga/doc-scanner.git && cd doc-scanner
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m docscanner samples/desk.jpg -o scan.pdf
python -m docscanner page1.jpg page2.jpg -o homework.pdf --mode bw
```

`--mode` is `gray` (default, removes shadows), `bw` (pure black and white) or `color` (only flattens the page).

## How it works

1. **Edges:** shrink the photo, blur it and run Canny edge detection.
2. **Page outline:** take the largest contour that simplifies to four corners.
3. **Corner order:** sort the corners with `x + y` and `y - x`.
4. **Warp:** compute the homography and map the page to a rectangle.
5. **Shadows:** estimate the lighting with a morphological closing, then divide the page by it.

The steps are in [`docscanner/scanner.py`](docscanner/scanner.py), about 100 lines.

## Tests

```bash
python -m pytest
```

The sample is a synthetic photo made by [`make_sample.py`](make_sample.py). Because its true corners are known, a test can check that detection is off by less than 10 pixels.

## Limits

- All four corners must be visible, on a background that contrasts with the page.
- Page proportions are estimated from the photo, so a very steep angle gives a slightly stretched page.

## Ideas for later

- Pick the corners by hand when detection fails
- Text recognition (OCR) for a searchable PDF

## How it was built

Developed with AI assistance (Claude). Commits written with AI are marked with a `Co-Authored-By` line.
