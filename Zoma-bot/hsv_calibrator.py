"""
hsv_calibrator.py
أداة تفاعلية لضبط نطاقات HSV لكل لون وحفظها في hsv_config.json
(استخدم --image أو --live).
"""
import cv2
import numpy as np
import json
import argparse
import os
import sys
from capture import grab_full_screen

CONFIG_PATH = "hsv_config.json"
def nothing(x): pass


def ensure_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            try:
                return json.load(f)
            except:
                return {}
    return {}


def save_config(cfg):
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)
    print("Saved HSV config to", CONFIG_PATH)


def create_trackbars(window_name, prefix):
    cv2.createTrackbar(f"H_low_{prefix}", window_name, 0, 179, nothing)
    cv2.createTrackbar(f"H_high_{prefix}", window_name, 179, 179, nothing)
    cv2.createTrackbar(f"S_low_{prefix}", window_name, 50, 255, nothing)
    cv2.createTrackbar(f"S_high_{prefix}", window_name, 255, 255, nothing)
    cv2.createTrackbar(f"V_low_{prefix}", window_name, 50, 255, nothing)
    cv2.createTrackbar(f"V_high_{prefix}", window_name, 255, 255, nothing)


def get_trackbar_vals(window_name, prefix):
    hl = cv2.getTrackbarPos(f"H_low_{prefix}", window_name)
    hh = cv2.getTrackbarPos(f"H_high_{prefix}", window_name)
    sl = cv2.getTrackbarPos(f"S_low_{prefix}", window_name)
    sh = cv2.getTrackbarPos(f"S_high_{prefix}", window_name)
    vl = cv2.getTrackbarPos(f"V_low_{prefix}", window_name)
    vh = cv2.getTrackbarPos(f"V_high_{prefix}", window_name)
    return (hl, sl, vl), (hh, sh, vh)


def pack_range(l, h):
    return [list(l), list(h)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="path to screenshot image (optional)")
    parser.add_argument("--live", action="store_true",
                        help="capture a single frame from screen for calibration")
    parser.add_argument("--color", required=True,
                        help="color name to calibrate, e.g. red, blue")
    args = parser.parse_args()
    if not args.image and not args.live:
        print("Provide --image path or --live to capture a frame.")
        sys.exit(1)
    if args.image:
        if not os.path.exists(args.image):
            print("Image not found:", args.image)
            sys.exit(1)
        img = cv2.imread(args.image)
    else:
        print("Capturing a single frame from screen for calibration...")
        img = grab_full_screen()
        if img is None:
            print("Failed to capture screen.")
            sys.exit(1)
    original = img.copy()
    hsv = cv2.cvtColor(original, cv2.COLOR_BGR2HSV)
    window = "HSV Calibrator - " + args.color
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    create_trackbars(window, "A")
    create_trackbars(window, "B")
    use_B = False
    print("Controls: 't' toggle Range B, 's' save ranges, 'q' quit.")
    cfg = ensure_config()
    existing = cfg.get(args.color, None)
    if existing:
        try:
            rA = existing[0]
            cv2.setTrackbarPos("H_low_A", window, int(rA[0][0]))
            cv2.setTrackbarPos("H_high_A", window, int(rA[1][0]))
            cv2.setTrackbarPos("S_low_A", window, int(rA[0][1]))
            cv2.setTrackbarPos("S_high_A", window, int(rA[1][1]))
            cv2.setTrackbarPos("V_low_A", window, int(rA[0][2]))
            cv2.setTrackbarPos("V_high_A", window, int(rA[1][2]))
        except:
            pass
        if len(existing) > 1:
            rB = existing[1]
            cv2.setTrackbarPos("H_low_B", window, int(rB[0][0]))
            cv2.setTrackbarPos("H_high_B", window, int(rB[1][0]))
            cv2.setTrackbarPos("S_low_B", window, int(rB[0][1]))
            cv2.setTrackbarPos("S_high_B", window, int(rB[1][1]))
            cv2.setTrackbarPos("V_low_B", window, int(rB[0][2]))
            cv2.setTrackbarPos("V_high_B", window, int(rB[1][2]))
            use_B = True
    while True:
        (lA), (hA) = get_trackbar_vals(window, "A")
        lowerA = np.array(lA, dtype=np.uint8)
        upperA = np.array(hA, dtype=np.uint8)
        maskA = cv2.inRange(hsv, lowerA, upperA)
        total_mask = maskA.copy()
        if use_B:
            (lB), (hB) = get_trackbar_vals(window, "B")
            lowerB = np.array(lB, dtype=np.uint8)
            upperB = np.array(hB, dtype=np.uint8)
            maskB = cv2.inRange(hsv, lowerB, upperB)
            total_mask = cv2.bitwise_or(total_mask, maskB)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        total_mask = cv2.morphologyEx(
            total_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        total_mask = cv2.morphologyEx(
            total_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        masked = cv2.bitwise_and(original, original, mask=total_mask)
        mask_bgr = cv2.cvtColor(total_mask, cv2.COLOR_GRAY2BGR)
        top = np.hstack([original, mask_bgr, masked])
        display = cv2.resize(top, (min(1200, top.shape[1]), int(
            top.shape[0] * min(1200/top.shape[1], 1.0))))
        cv2.imshow(window, display)
        k = cv2.waitKey(50) & 0xFF
        if k == ord('t'):
            use_B = not use_B
            print("Toggle Range B:", use_B)
        elif k == ord('s'):
            ranges = []
            ranges.append(pack_range(lA, hA))
            if use_B:
                (lB), (hB) = get_trackbar_vals(window, "B")
                ranges.append(pack_range(lB, hB))
            cfg = ensure_config()
            cfg[args.color] = ranges
            save_config(cfg)
            print("Saved:", args.color, ranges)
        elif k == ord('q'):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
