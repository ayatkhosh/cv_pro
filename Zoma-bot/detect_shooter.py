"""
detect_shooter.py
مطابقة قالب (template matching) لاكتشاف مركز الضفدع داخل صورة ROI أو شاشة كاملة.
ضع template_frog.png في مجلد المشروع أو أرسل لقطة وسأجهّز القالب.
"""
import cv2
import numpy as np
import os

TEMPLATE_PATH = "template_frog.png"


def load_template():
    if not os.path.exists(TEMPLATE_PATH):
        return None
    tpl = cv2.imread(TEMPLATE_PATH, cv2.IMREAD_UNCHANGED)
    if tpl is None:
        return None
    if tpl.shape[2] == 4:
        tpl = cv2.cvtColor(tpl, cv2.COLOR_BGRA2BGR)
    return tpl


def find_shooter_in_image(img, try_scales=(1.0, 0.9, 1.1, 0.8, 1.2), method=cv2.TM_CCOEFF_NORMED, threshold=0.65):
    tpl = load_template()
    if tpl is None:
        return None
    th, tw = tpl.shape[:2]
    best_val = -1
    best_loc = None
    best_size = None
    for scale in try_scales:
        ws = int(tw * scale)
        hs = int(th * scale)
        if ws < 8 or hs < 8 or ws > img.shape[1] or hs > img.shape[0]:
            continue
        tpl_resized = cv2.resize(tpl, (ws, hs), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(img, tpl_resized, method)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
        val = max_val
        loc = max_loc
        if val > best_val:
            best_val = val
            best_loc = loc
            best_size = (ws, hs)
    if best_val < threshold or best_loc is None:
        return None
    x = best_loc[0] + best_size[0]//2
    y = best_loc[1] + best_size[1]//2
    return (int(x), int(y))
