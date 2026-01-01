"""
preprocess.py
عمليات مساعدة: تحويل لصيغة HSV، قص الصورة، إزالة الضوضاء، تصغير لمعالجة أسرع.
"""
import cv2
import numpy as np
from typing import Dict


def to_hsv(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)


def crop(img: np.ndarray, region: Dict[str, int]) -> np.ndarray:
    l, t, w, h = region["left"], region["top"], region["width"], region["height"]
    return img[t:t+h, l:l+w]


def denoise(img_bgr: np.ndarray, ksize: int = 5) -> np.ndarray:
    return cv2.GaussianBlur(img_bgr, (ksize, ksize), 0)


def resize_for_processing(img: np.ndarray, scale: float = 0.6) -> np.ndarray:
    if scale == 1.0:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (int(w*scale), int(h*scale)))
