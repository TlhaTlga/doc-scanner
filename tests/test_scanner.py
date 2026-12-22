import cv2
import numpy as np
import pytest

from docscanner.scanner import DocumentNotFound, enhance, find_corners, order_corners, scan
from make_sample import CORNERS, make_photo


def test_order_corners_does_not_depend_on_input_order():
    expected = np.float32([[0, 0], [10, 1], [11, 20], [1, 19]])
    for shift in range(4):
        assert np.array_equal(order_corners(np.roll(expected, shift, axis=0)), expected)


def test_finds_page_corners_within_a_few_pixels():
    distance = np.linalg.norm(find_corners(make_photo()) - CORNERS, axis=1)
    assert distance.max() < 10


def test_blank_image_raises_clear_error():
    with pytest.raises(DocumentNotFound):
        find_corners(np.full((800, 600, 3), 127, np.uint8))


def test_bw_scan_contains_only_black_and_white():
    assert set(np.unique(scan(make_photo(), "bw"))) == {0, 255}


def test_enhance_removes_most_of_a_strong_shadow():
    shadow = np.tile(np.linspace(120, 250, 600), (400, 1)).astype(np.uint8)
    flat = enhance(cv2.cvtColor(shadow, cv2.COLOR_GRAY2BGR), "gray")
    assert int(flat.max()) - int(flat.min()) < 30  # was 130 before


def test_enhance_keeps_large_dark_shapes_solid():
    page = np.full((1000, 700, 3), 230, np.uint8)
    page[400:700, 200:290] = 60  # a chart bar
    flat = enhance(page, "gray")
    assert flat[410:690, 210:280].max() < 100
    assert flat[100:200, 500:600].min() > 240
