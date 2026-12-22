"""Core image processing steps.

Pipeline: resize -> edges -> biggest 4-sided contour -> perspective warp -> clean up
"""
from __future__ import annotations

import cv2
import numpy as np

WORK_HEIGHT = 600  # detection runs on a small copy: faster and less noisy


class DocumentNotFound(Exception):
    """Raised when no page-like shape is visible in the photo."""


def order_corners(points: np.ndarray) -> np.ndarray:
    """Return 4 points as top-left, top-right, bottom-right, bottom-left."""
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    total = points.sum(axis=1)  # x + y: smallest at top-left, largest at bottom-right
    diff = points[:, 1] - points[:, 0]  # y - x: smallest at top-right, largest at bottom-left
    return np.array(
        [points[total.argmin()], points[diff.argmin()], points[total.argmax()], points[diff.argmax()]],
        dtype=np.float32,
    )


def detect_edges(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    # Dilation closes small gaps so that the page outline becomes one contour.
    return cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)


def find_corners(image: np.ndarray, min_area_ratio: float = 0.15) -> np.ndarray:
    """Find the page corners, in the coordinates of the original image."""
    scale = image.shape[0] / WORK_HEIGHT
    small = cv2.resize(image, (round(image.shape[1] / scale), WORK_HEIGHT))
    contours, _ = cv2.findContours(detect_edges(small), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    min_area = small.shape[0] * small.shape[1] * min_area_ratio
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        if cv2.contourArea(contour) < min_area:
            break
        outline = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(outline) == 4 and cv2.isContourConvex(outline):
            return order_corners(outline) * scale
    raise DocumentNotFound("No page found. Use a contrasting background and show all 4 corners.")


def warp(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Flatten the page so that it looks photographed from directly above."""
    tl, tr, br, bl = corners
    width = round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    height = round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    target = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32
    )
    matrix = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(image, matrix, (width, height))


def estimate_lighting(gray: np.ndarray) -> np.ndarray:
    """Guess how the empty page would look: erase everything dark, keep only the light."""
    small = cv2.resize(gray, (200, 200), interpolation=cv2.INTER_AREA)
    # Morphological closing removes dark shapes narrower than the kernel (text, chart bars).
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((45, 45), np.uint8))
    smooth = cv2.GaussianBlur(closed, (0, 0), 8)
    return cv2.resize(smooth, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_CUBIC)


def enhance(page: np.ndarray, mode: str = "gray") -> np.ndarray:
    """Remove shadows. Modes: color (untouched), gray, bw."""
    if mode == "color":
        return page
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    background = estimate_lighting(gray)
    flat = cv2.divide(gray, background, scale=255)
    if mode == "gray":
        return flat
    if mode == "bw":
        return cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    raise ValueError(f"Unknown mode: {mode}")


def scan(image: np.ndarray, mode: str = "gray") -> np.ndarray:
    return enhance(warp(image, find_corners(image)), mode)
