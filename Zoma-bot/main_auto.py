"""
main_auto.py (updated)

- يقرأ hsv_config.json لاكتشاف الكرات.
- يقرأ لون الكرة الحالية من منطقة صغيرة فوق مركز الضفدع (shooter).
- يستخدم order_chain_directional افتراضياً، ويجري order_chain_skeleton كل N إطار كـfallback لتصحيح التقاطعات.
- يعمل في DRY_RUN افتراضياً.
"""
import os
import json
import time
import cv2
import math
import numpy as np
from capture import grab_full_screen, grab_region
from preprocess import denoise, to_hsv, resize_for_processing
from detect_balls import detect_colors_and_centers, load_hsv_config
from detect_shooter import find_shooter_in_image
from track_path import order_chain_directional, order_chain_skeleton, auto_estimate_spacing
from decision import choose_target_point
from utils import set_window, resize_window, draw_detections, draw_chain, show_fps
from mouse_control import move_and_click

CALIB_FILE = "calib_result.json"
HSV_FILE = "hsv_config.json"
SCALE = 1.0
NEIGHBOR_FACTOR = 2.5
ANGLE_WEIGHT = 2.0
MIN_DETECTIONS_TO_ACT = 3

# fallback frequency: use skeleton-based reordering every N frames
SKELETON_PERIOD = 12  # every 12 frames do skeleton-based ordering


def load_calib():
    if os.path.exists(CALIB_FILE):
        with open(CALIB_FILE, "r") as f:
            return json.load(f)
    return None


def save_calib(roi, shooter):
    with open(CALIB_FILE, "w") as f:
        json.dump({"roi": roi, "shooter": shooter}, f, indent=2)
    print("Saved calib_result.json")


def interactive_calib_from_frame(frame):
    try:
        from calibrate_from_image import interactive_calibrate_from_image
    except Exception as e:
        print("calibrate_from_image missing:", e)
        return None, None
    return interactive_calibrate_from_image(frame)


def detect_shooter_auto(roi):
    # try to auto-detect shooter inside roi region or full screen if roi is None
    if roi:
        img = grab_region(roi)
    else:
        img = grab_full_screen()
    pt = find_shooter_in_image(img)
    if pt is None:
        return None
    if roi:
        return (pt[0] + roi["left"], pt[1] + roi["top"])
    return pt


def read_shooter_ball_color(frame_local_bgr, shooter_local, hsv_cfg):
    """
    Read the color of the current ball in the shooter.
    frame_local_bgr: BGR image of the ROI (local coords)
    shooter_local: (x,y) in local coords
    hsv_cfg: mapping color-> list of (lower,upper)
    Returns color_name or None
    """
    if shooter_local is None:
        return None
    x, y = int(shooter_local[0]), int(shooter_local[1])
    h_img, w_img = frame_local_bgr.shape[:2]
    # sample patch slightly ahead of shooter (above center) and small radius
    patch_r = 18  # pixels (tweakable)
    x0 = max(0, x-patch_r)
    x1 = min(w_img-1, x+patch_r)
    y0 = max(0, y-patch_r)
    y1 = min(h_img-1, y+patch_r)
    patch = frame_local_bgr[y0:y1+1, x0:x1+1]
    if patch.size == 0:
        return None
    hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # count matches per color
    counts = {}
    for cname, ranges in (hsv_cfg.items() if hsv_cfg is not None else {}):
        mask_total = None
        for r in ranges:
            lower = np.array(r[0], dtype=np.uint8)
            upper = np.array(r[1], dtype=np.uint8)
            m = cv2.inRange(hsv_patch, lower, upper)
            mask_total = m if mask_total is None else cv2.bitwise_or(
                mask_total, m)
        if mask_total is None:
            continue
        counts[cname] = int(cv2.countNonZero(mask_total))
    if not counts:
        return None
    # pick color with max count if significant
    best = max(counts.items(), key=lambda kv: kv[1])
    total_pixels = patch.shape[0] * patch.shape[1]
    if best[1] < max(5, total_pixels * 0.05):  # require at least 5 pixels or 5% match
        return None
    return best[0]


def build_detections_mask(detections, shape):
    """
    Build binary mask from detections list [(x,y,color,r),...]
    shape: (h,w)
    """
    mask = np.zeros(shape, dtype=np.uint8)
    for (x, y, c, r) in detections:
        cv2.circle(mask, (int(x), int(y)), max(4, int(r)), 255, -1)
    # dilate a bit to make path continuous
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)
    return mask


def main():
    # load hsv config
    hsv_cfg = None
    if os.path.exists(HSV_FILE):
        try:
            with open(HSV_FILE, "r") as f:
                raw = json.load(f)
            # transform to tuples
            hsv_cfg = {}
            for cname, ranges in raw.items():
                rr = []
                for r in ranges:
                    rr.append((tuple(r[0]), tuple(r[1])))
                hsv_cfg[cname] = rr
            print("Loaded hsv_config.json")
        except Exception as e:
            print("Failed to load hsv_config.json:", e)
    # load calibration or run interactive
    cfg = load_calib()
    if cfg:
        roi = cfg.get("roi")
        shooter = cfg.get("shooter")
    else:
        roi = None
        shooter = None
    if roi is None:
        frame_full = grab_full_screen()
        print("No ROI saved. Please draw ROI on the captured frame.")
        r, s = interactive_calib_from_frame(frame_full)
        roi = r
        shooter = s
    if shooter is None:
        print(
            "No shooter saved. Attempting automatic detection using template_frog.png ...")
        auto = detect_shooter_auto(roi)
        if auto is not None:
            shooter = auto
            print("Auto-detected shooter at:", shooter)
            if roi:
                save_calib(roi, shooter)
        else:
            print(
                "Auto-detection failed. Please run show_mouse_pos.py and edit calib_result.json manually.")
    if roi is None or shooter is None:
        print("Calibration incomplete. Exiting.")
        return

    game_region = roi
    shooter_screen = tuple(shooter)
    shooter_local = (
        shooter_screen[0] - game_region["left"], shooter_screen[1] - game_region["top"])

    win = set_window("zuma_auto_preview", 10, 10)
    last_time = time.time()
    frame_idx = 0

    print("Starting main loop (DRY_RUN). Press 'q' in preview to stop.")
    try:
        while True:
            frame = grab_region(game_region)  # local coords
            proc = denoise(frame)
            proc_small = resize_for_processing(
                proc, SCALE) if SCALE != 1.0 else proc.copy()
            hsv = to_hsv(proc_small)
            # detect balls
            detections = detect_colors_and_centers(hsv, hsv_cfg)
            if SCALE != 1.0:
                detections = [(int(x/SCALE), int(y/SCALE), c, r)
                              for (x, y, c, r) in detections]
            centers = [(x, y) for (x, y, _, _) in detections]

            # read shooter color from small patch
            current_ball_color = read_shooter_ball_color(
                proc, shooter_local, hsv_cfg)
            if current_ball_color is None and centers:
                # fallback heuristic: first ordered color later
                current_ball_color = "unknown"

            # choose ordering method: directional usually, skeleton periodically
            ordered_centers = []
            if len(centers) > 0:
                if frame_idx % SKELETON_PERIOD == 0:
                    # try skeleton ordering
                    mask = build_detections_mask(
                        detections, (proc.shape[0], proc.shape[1]))
                    ordered_centers = order_chain_skeleton(
                        centers, mask, shooter_local)
                else:
                    ordered_centers = order_chain_directional(centers, shooter_local,
                                                              max_neighbor_factor=NEIGHBOR_FACTOR,
                                                              angle_weight=ANGLE_WEIGHT)
            ordered_colors = []
            for oc in ordered_centers:
                best = None
                bd = float('inf')
                bc = None
                for (x, y, c, r) in detections:
                    d = math.hypot(oc[0]-x, oc[1]-y)
                    if d < bd:
                        bd = d
                        bc = c
                ordered_colors.append(bc if bc is not None else "unknown")

            # decision
            target_local = None
            if ordered_centers:
                current_color = current_ball_color if current_ball_color is not None else (
                    ordered_colors[0] if ordered_colors else "red")
                target_local = choose_target_point(
                    ordered_centers, ordered_colors, current_color, shooter_local)

            # visualization
            vis = proc.copy()
            vis = draw_detections(vis, detections)
            vis = draw_chain(vis, ordered_centers)
            if target_local:
                cv2.circle(vis, (int(target_local[0]), int(
                    target_local[1])), 6, (0, 255, 255), 2)
            if current_ball_color:
                cv2.putText(vis, f"Shooter color: {current_ball_color}", (
                    10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            last_time = show_fps(last_time, vis)
            cv2.imshow(win, resize_window(vis, 0.8))

            # action (DRY_RUN prints)
            if target_local and len(ordered_centers) >= MIN_DETECTIONS_TO_ACT:
                target_screen = (int(
                    target_local[0] + game_region["left"]), int(target_local[1] + game_region["top"]))
                print(
                    f"DRY_RUN: target_screen: {target_screen}, shooter_color: {current_ball_color}, ordered_count: {len(ordered_centers)}")
                move_and_click(target_screen)
            else:
                print("Frame info: detections=", len(centers), "target_local=",
                      target_local, "shooter_color=", current_ball_color)

            frame_idx += 1
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            time.sleep(0.02)
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
