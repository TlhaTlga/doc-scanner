"""Create a synthetic 'photo' of a page on a desk, plus the README comparison image."""
from pathlib import Path

import cv2
import numpy as np

from docscanner.scanner import find_corners, scan

CORNERS = np.array([[300, 90], [950, 160], [860, 1200], [130, 1080]], dtype=np.float32)


def make_page() -> np.ndarray:
    page = np.full((1130, 800, 3), 250, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(page, "Lab Report", (70, 120), font, 1.9, (90, 50, 20), 4, cv2.LINE_AA)
    cv2.line(page, (70, 150), (730, 150), (90, 50, 20), 3)
    lines = ["Topic: Perspective correction", "1. Find the page outline", "2. Order the four corners",
             "3. Compute the homography", "4. Warp and remove shadows", "", "Result: a flat, readable page."]
    for i, text in enumerate(lines):
        cv2.putText(page, text, (70, 230 + i * 62), font, 1.05, (40, 40, 40), 2, cv2.LINE_AA)
    for i, height in enumerate([90, 150, 120, 210, 260]):
        cv2.rectangle(page, (110 + i * 120, 1030 - height), (190 + i * 120, 1030), (180, 120, 50), -1)
    return page


def make_photo() -> np.ndarray:
    rng = np.random.default_rng(7)
    height, width = 1280, 1150
    desk = np.full((height, width, 3), (45, 70, 100), np.float32)
    desk += (np.sin(np.arange(height) / 9)[:, None, None] * 6).astype(np.float32)
    page = make_page()
    h, w = page.shape[:2]
    matrix = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), CORNERS)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), matrix, (width, height))
    photo = np.where(mask[..., None] > 127, cv2.warpPerspective(page, matrix, (width, height)), desk)
    x, y = np.meshgrid(np.linspace(0, 1, width), np.linspace(0, 1, height))
    light = 1.0 - 0.45 * np.clip(x * 0.6 + y * 0.6, 0, 1)  # soft shadow
    photo = photo * light[..., None] + rng.normal(0, 3, photo.shape)
    return np.clip(photo, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    Path("samples").mkdir(exist_ok=True)
    photo = make_photo()
    cv2.imwrite("samples/desk.jpg", photo)

    marked = photo.copy()
    corners = find_corners(photo)
    cv2.polylines(marked, [corners.astype(int)], True, (80, 220, 80), 6, cv2.LINE_AA)
    for corner in corners.astype(int):
        cv2.circle(marked, tuple(corner.tolist()), 14, (60, 60, 240), -1, cv2.LINE_AA)

    panels = []
    for title, image in [("1 Photo", photo), ("2 Detected page", marked), ("3 Scan", scan(photo))]:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        image = cv2.resize(image, (round(image.shape[1] * 700 / image.shape[0]), 700), interpolation=cv2.INTER_AREA)
        panel = cv2.copyMakeBorder(image, 60, 20, 20, 20, cv2.BORDER_CONSTANT, value=(235, 235, 235))
        cv2.putText(panel, title, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2, cv2.LINE_AA)
        panels.append(panel)
    cv2.imwrite("docs/demo.png", np.hstack(panels))
