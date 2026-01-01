"""
detect_balls.py (fixed)

- يحتوي على load_hsv_config() لقراءة hsv_config.json إن وُجد.
- كشف الكرات باستخدام نطاقات HSV، مع تنظيف مورفولوجي وفلاتر مساحة/دائرية.
"""
import cv2
import numpy as np
import json
import os
from typing import List, Tuple, Dict
import math

HSV_CONFIG = "hsv_config.json"

DEFAULT_HSV_RANGES = {
    "red": [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (180, 255, 255))],
    "green": [((40, 50, 50), (85, 255, 255))],
    "blue": [((90, 50, 50), (140, 255, 255))],
    "yellow": [((18, 50, 50), (35, 255, 255))]
}


def load_hsv_config(path: str = HSV_CONFIG) -> Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]]:
    """
    Load hsv ranges saved by hsv_calibrator.py
    Format expected in hsv_config.json:
      { "red": [ [[h1,s1,v1],[h2,s2,v2]], [[h3,s3,v3],[h4,s4,v4]] ], ... }
    Returns mapping color -> list of (lower, upper) tuples
    """
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                raw = json.load(f)
            out = {}
            for cname, ranges in raw.items():
                rlist = []
                for r in ranges:
                    lower = tuple(map(int, r[0]))
                    upper = tuple(map(int, r[1]))
                    rlist.append((lower, upper))
                out[cname] = rlist
            return out
        except Exception as e:
            print("Failed to load hsv_config.json:", e)
    return DEFAULT_HSV_RANGES


def detect_colors_and_centers(hsv_img: np.ndarray, hsv_ranges: Dict[str, List[Tuple[int, int, int]]] = None) -> List[Tuple[int, int, str, int]]:
    """
    returns list of (x,y,color_name,radius) in image coords (same as hsv_img)
    """
    if hsv_ranges is None:
        hsv_ranges = load_hsv_config()
    results = []
    for cname, ranges in hsv_ranges.items():
        mask = None
        for r in ranges:
            lower = np.array(r[0], dtype=np.uint8)
            upper = np.array(r[1], dtype=np.uint8)
            m = cv2.inRange(hsv_img, lower, upper)
            mask = m if mask is None else cv2.bitwise_or(mask, m)
        if mask is None:
            continue
        # morphological clean
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        # find contours
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 80:  # adjustable threshold
                continue
            (x, y), radius = cv2.minEnclosingCircle(cnt)
            radius = int(radius)
            if radius < 4:
                continue
            perim = cv2.arcLength(cnt, True)
            circ = 0.0
            if perim > 0:
                circ = 4*math.pi*area/(perim*perim)
            # accept if circular enough or area large
            if circ < 0.3 and area < 200:
                continue
            results.append((int(x), int(y), cname, radius))
    return results


# quick test mode
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python detect_balls.py <image_path>")
        sys.exit(1)
    img = cv2.imread(sys.argv[1])
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    det = detect_colors_and_centers(hsv)
    print("Detections:", det)
