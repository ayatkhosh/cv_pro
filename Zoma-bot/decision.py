"""
decision.py (improved)
محاكاة إدخال الكرة وتقييم النتائج لاختيار أفضل موضع إدخال.

دوال أساسية:
- simulate_insertion(chain_colors, insert_color, index)
- collapse_matches(chain_colors)  # يحاكي إزالة التتابعات >=3 متكررة حتى الاستقرار
- score_insertion(chain_colors, insert_color, index) -> gain (عدد محذوف)
- best_insertion_index(chain_colors, insert_color) -> أفضل index
- choose_target_point(ordered_centers, center_colors, current_ball_color, shooter_center)
"""
from typing import List, Tuple, Optional
import copy
import math
from track_path import insert_index_for_point


def simulate_insertion(chain_colors: List[str], insert_color: str, index: int) -> List[str]:
    return chain_colors[:index] + [insert_color] + chain_colors[index:]


def collapse_once(chain_colors: List[str]) -> Tuple[List[str], int]:
    """
    Remove runs >=3 once and return new chain and number removed.
    """
    i = 0
    new_chain = []
    removed = 0
    n = len(chain_colors)
    while i < n:
        j = i+1
        while j < n and chain_colors[j] == chain_colors[i]:
            j += 1
        run_len = j - i
        if run_len >= 3:
            removed += run_len
            # skip run
        else:
            new_chain.extend(chain_colors[i:j])
        i = j
    return new_chain, removed


def collapse_matches(chain_colors: List[str]) -> Tuple[List[str], int]:
    """
    Repeatedly collapse runs until stable. Returns final chain and total removed.
    """
    total_removed = 0
    chain = chain_colors[:]
    while True:
        chain, removed = collapse_once(chain)
        if removed == 0:
            break
        total_removed += removed
    return chain, total_removed


def score_insertion(chain_colors: List[str], insert_color: str, index: int) -> int:
    """
    Simulate insertion and return integer score (number removed). Higher is better.
    """
    new_chain = simulate_insertion(chain_colors, insert_color, index)
    final_chain, removed = collapse_matches(new_chain)
    return removed


def best_insertion_index(chain_colors: List[str], insert_color: str, prefer_left: bool = True) -> Optional[int]:
    best_idx = None
    best_score = 0
    for idx in range(len(chain_colors)+1):
        sc = score_insertion(chain_colors, insert_color, idx)
        if sc > best_score:
            best_score = sc
            best_idx = idx
            if best_score >= 3:
                break
    return best_idx


def choose_target_point(ordered_centers: List[Tuple[int, int]], center_colors: List[str], current_ball_color: str, shooter_center: Tuple[int, int]) -> Tuple[int, int]:
    """
    Determine a target (local coordinates) on chain to insert current_ball_color.
    Returns a point (x,y) — for insertion between centers we return midpoint of the segment.
    """
    if not ordered_centers:
        # fallback: shoot straight upward from shooter
        return shooter_center
    # try find best insertion that yields removals
    best_idx = best_insertion_index(center_colors, current_ball_color)
    if best_idx is not None:
        # determine insertion position
        if best_idx == 0:
            return ordered_centers[0]
        elif best_idx >= len(ordered_centers):
            return ordered_centers[-1]
        else:
            a = ordered_centers[best_idx-1]
            b = ordered_centers[best_idx]
            return (int((a[0]+b[0])/2), int((a[1]+b[1])/2))
    # no removal found: choose insertion by heuristics
    # 1) nearest same-color ball
    best_d = float('inf')
    best_p = None
    idx = None
    for i, (p, c) in enumerate(zip(ordered_centers, center_colors)):
        if c == current_ball_color:
            d = math.hypot(p[0]-shooter_center[0], p[1]-shooter_center[1])
            if d < best_d:
                best_d = d
                best_p = p
                idx = i
    if best_p is not None:
        # aim slightly ahead of that ball (midpoint to next if exists)
        if idx < len(ordered_centers)-1:
            nxt = ordered_centers[idx+1]
            return (int((best_p[0]+nxt[0])/2), int((best_p[1]+nxt[1])/2))
        return best_p
    # fallback: target midpoint of chain
    mid = ordered_centers[len(ordered_centers)//2]
    return mid


def angle_to_point(shooter_center: Tuple[int, int], target: Tuple[int, int]) -> float:
    dx = target[0] - shooter_center[0]
    dy = target[1] - shooter_center[1]
    angle = math.degrees(math.atan2(dy, dx))
    return angle
