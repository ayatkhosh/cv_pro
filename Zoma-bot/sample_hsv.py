"""
sample_hsv.py

Interactive helper to sample HSV values by clicking on several balls of the same color
(from a saved screenshot or a single live frame) and produce suggested HSV ranges.

Usage examples:
  python sample_hsv.py --image game_shot.png --color red
  python sample_hsv.py --live --color blue

Controls in the preview window:
  - Left click on several (3-8) balls of the same color.
  - Press 's' to compute suggested ranges and save them to hsv_config.json.
  - Press 'c' to clear collected points and start over.
  - Press 'q' to quit without saving.

The script computes a circular mean for Hue (handles red wrap-around) and linear means for
Saturation and Value, then suggests lower/upper bounds with margins (configurable).
Saved format matches hsv_calibrator.py / detect_balls.py expectations.
"""
import cv2
import numpy as np
import argparse
import json
import os
import math
from capture import grab_full_screen

CONFIG_PATH = "hsv_config.json"

points = []


def ensure_config():
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_config(cfg):
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)
    print("Saved HSV config to", CONFIG_PATH)


def onclick(event, x, y, flags, param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print("Added sample:", (x, y))


def compute_ranges_from_samples(hsv_img, samples, patch=3, h_margin_arg=15, s_margin_arg=60, v_margin_arg=60):
    """
    samples: list of (x,y) in image coords
    patch: half-size of square to sample around click (patch pixels in each direction)
    Returns list of range tuples: [ (lower,upper), ... ] where lower/upper are (H,S,V)
    """
    hues = []
    sats = []
    vals = []
    h, w = hsv_img.shape[:2]
    for (x, y) in samples:
        x0 = max(0, x - patch)
        x1 = min(w-1, x + patch)
        y0 = max(0, y - patch)
        y1 = min(h-1, y + patch)
        patch_hsv = hsv_img[y0:y1+1, x0:x1+1]
        if patch_hsv.size == 0:
            continue
        flat = patch_hsv.reshape(-1, 3)
        hues.extend(flat[:, 0].tolist())
        sats.extend(flat[:, 1].tolist())
        vals.extend(flat[:, 2].tolist())
    if len(hues) == 0:
        raise ValueError("No valid samples collected.")

    # Hue: circular mean on [0,179]
    # convert to radians: hue / 179 * 2pi
    hues_arr = np.array(hues, dtype=np.float64)
    thetas = hues_arr / 179.0 * 2.0 * math.pi
    sin_sum = np.sum(np.sin(thetas))
    cos_sum = np.sum(np.cos(thetas))
    mean_theta = math.atan2(sin_sum, cos_sum)
    if mean_theta < 0:
        mean_theta += 2.0 * math.pi
    mean_h = mean_theta / (2.0 * math.pi) * 179.0
    # circular resultant length R
    R = math.hypot(sin_sum, cos_sum) / len(thetas)
    # circular std (radians)
    circ_std = math.sqrt(max(0.0, -2.0 * math.log(max(1e-9, R))))
    circ_std_deg = circ_std * 180.0 / math.pi
    # choose margin as max(arg_margin, 2*std)
    h_margin = max(h_margin_arg, int(round(circ_std_deg * 2.0)))
    # Saturation & Value: linear mean/std
    sats_arr = np.array(sats, dtype=np.float64)
    vals_arr = np.array(vals, dtype=np.float64)
    mean_s = float(np.mean(sats_arr))
    mean_v = float(np.mean(vals_arr))
    std_s = float(np.std(sats_arr))
    std_v = float(np.std(vals_arr))
    s_margin = max(s_margin_arg, int(round(std_s * 2.0)))
    v_margin = max(v_margin_arg, int(round(std_v * 2.0)))

    # build lower/upper
    mean_h = float(mean_h)
    lower_h = int(round((mean_h - h_margin) % 180))
    upper_h = int(round((mean_h + h_margin) % 180))
    lower_s = int(max(0, mean_s - s_margin))
    upper_s = int(min(255, mean_s + s_margin))
    lower_v = int(max(0, mean_v - v_margin))
    upper_v = int(min(255, mean_v + v_margin))

    ranges = []
    if lower_h <= upper_h:
        ranges.append([[lower_h, lower_s, lower_v],
                      [upper_h, upper_s, upper_v]])
    else:
        # wrap-around: two ranges
        ranges.append([[0, lower_s, lower_v], [upper_h, upper_s, upper_v]])
        ranges.append([[lower_h, lower_s, lower_v], [179, upper_s, upper_v]])

    meta = {
        "mean_h": mean_h,
        "h_margin": h_margin,
        "s_margin": s_margin,
        "v_margin": v_margin,
        "circ_std_deg": circ_std_deg,
        "mean_s": mean_s,
        "mean_v": mean_v
    }
    return ranges, meta


def make_mask_from_ranges(hsv_img, ranges):
    mask_total = None
    for r in ranges:
        lower = np.array(r[0], dtype=np.uint8)
        upper = np.array(r[1], dtype=np.uint8)
        m = cv2.inRange(hsv_img, lower, upper)
        mask_total = m if mask_total is None else cv2.bitwise_or(mask_total, m)
    return mask_total if mask_total is not None else np.zeros(hsv_img.shape[:2], dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="path to screenshot image (optional)")
    parser.add_argument("--live", action="store_true",
                        help="capture a single frame from screen for sampling")
    parser.add_argument("--color", required=True,
                        help="color name to calibrate (will be saved under this name)")
    parser.add_argument("--patch", type=int, default=3,
                        help="half-size of sampling patch in pixels")
    parser.add_argument("--hmargin", type=int, default=15,
                        help="minimum hue margin")
    parser.add_argument("--smargin", type=int, default=60,
                        help="minimum saturation margin")
    parser.add_argument("--vmargin", type=int, default=60,
                        help="minimum value margin")
    parser.add_argument("--min_samples", type=int, default=3,
                        help="minimum number of clicks required")
    args = parser.parse_args()

    if not args.image and not args.live:
        print("Use --image or --live")
        return

    if args.image:
        if not os.path.exists(args.image):
            print("Image not found:", args.image)
            return
        img = cv2.imread(args.image)
    else:
        img = grab_full_screen()
        if img is None:
            print("Failed to capture screen.")
            return

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    win = f"Sample HSV - {args.color}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, onclick)

    display = img.copy()
    instructions = "Click several balls of the SAME color. 's' save, 'c' clear, 'q' quit."

    while True:
        disp = display.copy()
        # draw markers
        for (x, y) in points:
            cv2.circle(disp, (x, y), 6, (0, 255, 255), 2)
            cv2.rectangle(disp, (x-args.patch, y-args.patch),
                          (x+args.patch, y+args.patch), (255, 0, 0), 1)
        # show instructions
        cv2.putText(disp, instructions, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow(win, disp)
        k = cv2.waitKey(20) & 0xFF
        if k == ord('q'):
            print("Quitting without saving.")
            break
        elif k == ord('c'):
            points.clear()
            print("Cleared samples.")
        elif k == ord('s'):
            if len(points) < args.min_samples:
                print(
                    f"Need at least {args.min_samples} clicks; have {len(points)}.")
                continue
            try:
                ranges, meta = compute_ranges_from_samples(hsv, points, patch=args.patch,
                                                           h_margin_arg=args.hmargin,
                                                           s_margin_arg=args.smargin,
                                                           v_margin_arg=args.vmargin)
            except Exception as e:
                print("Failed computing ranges:", e)
                continue
            print("Suggested ranges:", ranges)
            print("Meta:", meta)
            # show mask preview
            mask = make_mask_from_ranges(hsv, ranges)
            masked = cv2.bitwise_and(img, img, mask=mask)
            preview = np.hstack(
                [img, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), masked])
            preview = cv2.resize(preview, (min(1400, preview.shape[1]), int(
                preview.shape[0] * min(1400/preview.shape[1], 1.0))))
            cv2.imshow("Preview - original | mask | masked", preview)
            print(
                "If the mask looks OK press 'y' to save to hsv_config.json, any other key to cancel.")
            k2 = cv2.waitKey(0) & 0xFF
            cv2.destroyWindow("Preview - original | mask | masked")
            if k2 == ord('y'):
                cfg = ensure_config()
                cfg[args.color] = ranges
                save_config(cfg)
                print("Saved color", args.color, "->", ranges)
                break
            else:
                print("Not saved. Continue sampling or press 'c' to clear.")
                continue

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
