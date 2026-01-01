"""
utils.py
دوال مساعدة للرسم، النافذة، وFPS.
"""
import cv2
import time
import numpy as np
from typing import Tuple, List


def set_window(window_name: str = "Zuma Bot Preview", x: int = 10, y: int = 10) -> str:
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    try:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass
    try:
        cv2.moveWindow(window_name, x, y)
    except Exception:
        pass
    return window_name


def resize_window(img: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return img
    resized = cv2.resize(img, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_AREA)
    return resized


def show_fps(last_time: float, annotated: np.ndarray, pos: Tuple[int, int] = (10, 30), color: Tuple[int, int, int] = (0, 255, 0)) -> float:
    now = time.time()
    dt = now - last_time if last_time is not None and now - last_time > 0 else 1e-6
    fps = 1.0 / dt
    cv2.putText(annotated, f"FPS: {int(fps)}", pos,
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return now


def draw_detections(img: np.ndarray, detections: List[Tuple[int, int, str, int]]) -> np.ndarray:
    out = img.copy()
    for (x, y, c, r) in detections:
        cv2.circle(out, (x, y), max(2, r), (0, 255, 0), 1)
        cv2.putText(out, str(c), (x-10, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return out


def draw_chain(img: np.ndarray, ordered_centers: List[Tuple[int, int]]) -> np.ndarray:
    out = img.copy()
    for i, p in enumerate(ordered_centers):
        cv2.circle(out, (int(p[0]), int(p[1])), 4, (0, 0, 255), -1)
        if i > 0:
            cv2.line(out, (int(ordered_centers[i-1][0]), int(ordered_centers[i-1][1])),
                     (int(p[0]), int(p[1])), (255, 0, 0), 1)
    return out
