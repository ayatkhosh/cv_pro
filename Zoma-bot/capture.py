"""
capture.py
أخذ لقطات الشاشة باستخدام mss وارجاع صور BGR (OpenCV).
"""
import mss
import numpy as np
import cv2
from typing import Tuple, Dict

sct = mss.mss()


def grab_region(region: Dict[str, int]) -> np.ndarray:
    """
    region: dict {left, top, width, height}
    returns BGR image (OpenCV)
    """
    sct_img = sct.grab(region)
    img = np.array(sct_img)  # RGBA
    img = img[:, :, :3]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


def grab_full_screen() -> np.ndarray:
    monitor = sct.monitors[0]
    return grab_region({"left": monitor["left"], "top": monitor["top"], "width": monitor["width"], "height": monitor["height"]})
