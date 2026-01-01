"""
main.py (debug-enabled / full)
- Uses directional path ordering (order_chain_directional) and prints debug info per frame.
- Loads HSV config from hsv_config.json if present (created by hsv_calibrator.py).
- Uses DRY_RUN mouse_control by default. Enable real clicks via mouse_control.enable_real_clicks().
"""
import os
import json
import time
import math
import cv2
from typing import Tuple, List

from capture import grab_region, grab_full_screen
from preprocess import denoise, to_hsv, resize_for_processing
from detect_balls import detect_colors_and_centers
from track_path import order_chain_directional, insert_index_for_point, auto_estimate_spacing
from decision import choose_target_point, angle_to_point
from utils import draw_detections, draw_chain, set_window, resize_window, show_fps
from mouse_control import move_and_click, enable_real_clicks, DO_ACTUAL_CLICKS

# CONFIG
CALIB_FILE = "calib_result.json"
HSV_CONFIG_FILE = "hsv_config.json"
GAME_REGION = {"left": 100, "top": 100, "width": 800, "height": 600}
SHOOTER_SCREEN = None
SHOOTER_LOCAL = None

SCALE = 1.0
MIN_DETECTIONS_TO_ACT = 3
NEIGHBOR_FACTOR = 2.5
ANGLE_WEIGHT = 2.0

# Debug level: 0 = none, 1 = summary, 2 = detailed per-step
DEBUG_LEVEL = 2


def load_hsv_config(path=HSV_CONFIG_FILE):
    if os.path.exists(path):
        with open(path, "r") as f:
            try:
                raw = json.load(f)
                # transform saved format to the detect_balls expected format if needed
                # detect_balls expects mapping color-> list of (lower,upper) where each is tuple
                out = {}
                for cname, ranges in raw.items():
                    rlist = []
                    for r in ranges:
                        lower = tuple(map(int, r[0]))
                        upper = tuple(map(int, r[1]))
                        rlist.append((lower, upper))
                    out[cname] = rlist
                print("Loaded HSV config from", path)
                return out
            except Exception as e:
                print("Failed loading HSV config:", e)
    return None


def load_calib(path=CALIB_FILE):
    global GAME_REGION, SHOOTER_SCREEN, SHOOTER_LOCAL
    if os.path.exists(path):
        with open(path, "r") as f:
            cfg = json.load(f)
        roi = cfg.get("roi")
        shooter = cfg.get("shooter")
        if roi:
            GAME_REGION = roi
        if shooter:
            SHOOTER_SCREEN = tuple(shooter)
            SHOOTER_LOCAL = (
                SHOOTER_SCREEN[0] - GAME_REGION["left"], SHOOTER_SCREEN[1] - GAME_REGION["top"])
        print("Loaded calib:", cfg)
        return True
    return False


def interactive_calib_once():
    try:
        from interactive_calib_live import interactive_calibrate_window_once
    except Exception as e:
        print("interactive_calib_live import failed:", e)
        return None, None
    return interactive_calibrate_window_once()


def map_ordered_colors(ordered_centers, detections):
    colors = []
    for oc in ordered_centers:
        best = None
        bd = float('inf')
        bc = None
        for (x, y, c, r) in detections:
            d = math.hypot(oc[0]-x, oc[1]-y)
            if d < bd:
                bd = d
                bc = c
        colors.append(bc if bc is not None else "unknown")
    return colors


def debug_print_ordering(centers, shooter_local, neighbor_factor, angle_weight):
    """
    Re-run small diagnostics to print candidate info similar to order_chain_directional behavior.
    Useful for debugging why a candidate was chosen.
    """
    if not centers:
        print("[DEBUG] No centers to debug.")
        return
    spacing = auto_estimate_spacing(centers)
    neighbor_radius = spacing * neighbor_factor
    remaining = centers.copy()
    remaining.sort(key=lambda p: math.hypot(
        p[0]-shooter_local[0], p[1]-shooter_local[1]))
    current = remaining.pop(0)
    ordered = [current]
    prev_dir = (current[0]-shooter_local[0], current[1]-shooter_local[1])
    if prev_dir == (0, 0):
        prev_dir = (1.0, 0.0)
    step = 0
    while remaining:
        step += 1
        candidates = [(p, math.hypot(p[0]-current[0], p[1]-current[1]))
                      for p in remaining if math.hypot(p[0]-current[0], p[1]-current[1]) <= neighbor_radius]
        if not candidates:
            remaining.sort(key=lambda p: math.hypot(
                p[0]-current[0], p[1]-current[1]))
            nxt = remaining.pop(0)
            print(
                f"[DEBUG] Step {step}: no local candidates (neighbor_radius={neighbor_radius:.1f}). Falling back to nearest: {nxt}")
            ordered.append(nxt)
            prev_dir = (nxt[0]-current[0], nxt[1]-current[1])
            current = nxt
            continue
        scored = []
        for p, dist in candidates:
            dir_vec = (p[0]-current[0], p[1]-current[1])
            du = math.hypot(prev_dir[0], prev_dir[1])
            dv = math.hypot(dir_vec[0], dir_vec[1])
            if du == 0 or dv == 0:
                ang = 0.0
            else:
                dot = prev_dir[0]*dir_vec[0] + prev_dir[1]*dir_vec[1]
                cosang = max(-1.0, min(1.0, dot/(du*dv)))
                ang = math.acos(cosang)
            ang_penalty = ang * spacing * angle_weight
            score = dist + ang_penalty
            scored.append((score, p, dist, ang))
        scored.sort(key=lambda x: x[0])
        print(f"[DEBUG] Step {step}: candidate scores (score, dist, ang_rad):")
        for sc in scored:
            print("   ", (round(sc[0], 2), round(
                sc[2], 2), round(sc[3], 3)), "->", sc[1])
        best = scored[0][1]
        print(f"[DEBUG] Step {step}: picked -> {best}")
        ordered.append(best)
        remaining.remove(best)
        prev_dir = (best[0]-current[0], best[1]-current[1])
        current = best
    return ordered


def main_loop(game_region, shooter_local, shooter_screen, hsv_ranges):
    winname = set_window("zuma_preview", 10, 10)
    last_time = time.time()
    if shooter_local is None or shooter_screen is None:
        print("Shooter missing. Cannot run.")
        return
    print("Starting main loop...")
    try:
        while True:
            frame = grab_region(game_region)
            proc = denoise(frame)
            proc_small = resize_for_processing(
                proc, SCALE) if SCALE != 1.0 else proc.copy()
            hsv = to_hsv(proc_small)
            # if HSV config provided, use it, otherwise fallback to provided hsv_ranges param
            hsv_to_use = hsv_ranges if hsv_ranges is not None else {}
            detections = detect_colors_and_centers(hsv, hsv_to_use)
            if SCALE != 1.0:
                detections = [(int(x/SCALE), int(y/SCALE), c, r)
                              for (x, y, c, r) in detections]
            centers = [(x, y) for (x, y, _, _) in detections]
            spacing = auto_estimate_spacing(centers) if centers else None
            if DEBUG_LEVEL >= 1 and spacing:
                print(
                    f"[INFO] estimated spacing: {spacing:.1f}, detections: {len(centers)}")
            ordered_centers = order_chain_directional(
                centers, shooter_local, max_neighbor_factor=NEIGHBOR_FACTOR, angle_weight=ANGLE_WEIGHT)
            if DEBUG_LEVEL >= 2:
                # print detailed per-step choices
                debug_order = debug_print_ordering(
                    centers, shooter_local, NEIGHBOR_FACTOR, ANGLE_WEIGHT)
            ordered_colors = map_ordered_colors(ordered_centers, detections)
            target_local = None
            if ordered_centers:
                current_ball_color = ordered_colors[0] if ordered_colors else "red"
                target_local = choose_target_point(
                    ordered_centers, ordered_colors, current_ball_color, shooter_local)
            vis = proc.copy()
            vis = draw_detections(vis, detections)
            vis = draw_chain(vis, ordered_centers)
            if target_local:
                cv2.circle(vis, (int(target_local[0]), int(
                    target_local[1])), 6, (0, 255, 255), 2)
            last_time = show_fps(last_time, vis)
            cv2.imshow(winname, resize_window(vis, 0.8))
            if target_local and len(ordered_centers) >= MIN_DETECTIONS_TO_ACT:
                target_screen = (int(
                    target_local[0] + game_region["left"]), int(target_local[1] + game_region["top"]))
                print("DRY_RUN: would click at", target_screen, "color:",
                      (ordered_colors[0] if ordered_colors else "unknown"))
                # actual call (DRY_RUN if mouse_control is not enabled)
                move_and_click(target_screen)
            else:
                if DEBUG_LEVEL >= 1:
                    print("[INFO] Not acting this frame. detections:",
                          len(centers), "target:", target_local)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            time.sleep(0.02)
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # load HSV config if exists
    hsv_cfg = load_hsv_config(HSV_CONFIG_FILE)
    # load calibration
    loaded = load_calib(CALIB_FILE)
    if not loaded:
        print("No calibration found. Running interactive single-frame calibration...")
        roi, shooter = interactive_calib_once()
        if roi:
            GAME_REGION = roi
        if shooter:
            SHOOTER_SCREEN = tuple(shooter)
            SHOOTER_LOCAL = (
                SHOOTER_SCREEN[0] - GAME_REGION["left"], SHOOTER_SCREEN[1] - GAME_REGION["top"])
        # try to save only if shooter is set
        if roi and shooter:
            try:
                with open(CALIB_FILE, "w") as f:
                    json.dump(
                        {"roi": GAME_REGION, "shooter": SHOOTER_SCREEN}, f, indent=2)
                print("Saved calibration to", CALIB_FILE)
            except Exception as e:
                print("Failed saving calib:", e)
    else:
        if SHOOTER_SCREEN is not None:
            SHOOTER_LOCAL = (
                SHOOTER_SCREEN[0] - GAME_REGION["left"], SHOOTER_SCREEN[1] - GAME_REGION["top"])

    if SHOOTER_LOCAL is None or SHOOTER_SCREEN is None:
        print("Shooter not configured. Use show_mouse_pos.py or re-run calibration.")
    else:
        # pass hsv_cfg to main loop; if None fallback to built-in hsv ranges (detect_balls.DEFAULT_HSV_RANGES)
        main_loop(GAME_REGION, SHOOTER_LOCAL, SHOOTER_SCREEN, hsv_cfg)
