"""
track_path.py

ترتيب الكرات على طول المسار:
- order_chain_directional: الخوارزمية الجشعة الموجّهة (existing)
- order_chain_skeleton: طريقة بديلة تعتمد على skeleton (skeletonization + graph distances)
- insert_index_for_point, auto_estimate_spacing, helpers
"""
import math
from typing import List, Tuple, Optional
import statistics
import numpy as np
import cv2
from collections import deque


def euclid(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0]-b[0], a[1]-b[1])


def angle_between(u: Tuple[float, float], v: Tuple[float, float]) -> float:
    ux, uy = u
    vx, vy = v
    du = math.hypot(ux, uy)
    dv = math.hypot(vx, vy)
    if du == 0 or dv == 0:
        return 0.0
    dot = ux*vx + uy*vy
    cosang = max(-1.0, min(1.0, dot / (du*dv)))
    return math.acos(cosang)


def auto_estimate_spacing(centers: List[Tuple[int, int]]) -> float:
    if len(centers) < 2:
        return 50.0
    dists = []
    for i, p in enumerate(centers):
        best = float('inf')
        for j, q in enumerate(centers):
            if i == j:
                continue
            d = euclid(p, q)
            if d < best:
                best = d
        if best < float('inf'):
            dists.append(best)
    if not dists:
        return 50.0
    med = statistics.median(dists)
    return max(5.0, med)


def order_chain_directional(centers: List[Tuple[int, int]], shooter: Tuple[int, int],
                            max_neighbor_factor: float = 2.5,
                            angle_weight: float = 2.0) -> List[Tuple[int, int]]:
    if not centers:
        return []
    remaining = centers.copy()
    spacing = auto_estimate_spacing(centers)
    neighbor_radius = spacing * max_neighbor_factor
    remaining.sort(key=lambda p: euclid(p, shooter))
    current = remaining.pop(0)
    ordered = [current]
    prev_dir = (current[0] - shooter[0], current[1] - shooter[1])
    if prev_dir == (0, 0):
        prev_dir = (1.0, 0.0)
    while remaining:
        candidates = [(p, euclid(p, current))
                      for p in remaining if euclid(p, current) <= neighbor_radius]
        if not candidates:
            remaining.sort(key=lambda p: euclid(p, current))
            nxt = remaining.pop(0)
            ordered.append(nxt)
            prev_dir = (nxt[0]-current[0], nxt[1]-current[1])
            current = nxt
            continue
        scored = []
        for p, dist in candidates:
            dir_vec = (p[0]-current[0], p[1]-current[1])
            ang = angle_between(prev_dir, dir_vec)
            ang_penalty = ang * spacing * angle_weight
            score = dist + ang_penalty
            scored.append((score, p, dist, ang))
        scored.sort(key=lambda x: x[0])
        nxt = scored[0][1]
        ordered.append(nxt)
        remaining.remove(nxt)
        prev_dir = (nxt[0]-current[0], nxt[1]-current[1])
        current = nxt
    return ordered

# -------------------- Skeleton-based ordering --------------------


def skeletonize_binary(mask: np.ndarray) -> np.ndarray:
    """
    Simple morphological skeletonization (Zhang-Suen like via OpenCV morphology).
    Input: binary mask (0 or 255)
    Output: skeleton image (0 or 255)
    """
    img = mask.copy()
    if img.dtype != np.uint8:
        img = (img > 0).astype('uint8') * 255
    skel = np.zeros(img.shape, np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        eroded = cv2.erode(img, element)
        temp = cv2.dilate(eroded, element)
        temp = cv2.subtract(img, temp)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded.copy()
        if cv2.countNonZero(img) == 0:
            break
    return skel


def skeleton_graph_distances(skel: np.ndarray, start_pt: Tuple[int, int]) -> np.ndarray:
    """
    BFS on skeleton pixels to compute distance (in steps) from start_pt to all skeleton pixels.
    Returns dist_map with -1 for non-reachable pixels, otherwise integer distance.
    """
    h, w = skel.shape[:2]
    dist = -1 * np.ones((h, w), dtype=int)
    # find nearest skeleton pixel to start_pt
    sx, sy = int(start_pt[0]), int(start_pt[1])
    if skel[sy, sx] == 0:
        # find nearest skeleton pixel
        ys, xs = np.where(skel > 0)
        if len(xs) == 0:
            return dist
        dists = (xs - sx)**2 + (ys - sy)**2
        idx = int(np.argmin(dists))
        sx = int(xs[idx])
        sy = int(ys[idx])
    q = deque()
    dist[sy, sx] = 0
    q.append((sx, sy))
    # 8-connected neighbors
    neigh = [(-1, -1), (0, -1), (1, -1), (-1, 0),
             (1, 0), (-1, 1), (0, 1), (1, 1)]
    while q:
        x, y = q.popleft()
        for dx, dy in neigh:
            nx, ny = x+dx, y+dy
            if 0 <= nx < w and 0 <= ny < h and skel[ny, nx] > 0 and dist[ny, nx] == -1:
                dist[ny, nx] = dist[y, x] + 1
                q.append((nx, ny))
    return dist


def order_chain_skeleton(centers: List[Tuple[int, int]], detections_mask: np.ndarray, shooter: Tuple[int, int]) -> List[Tuple[int, int]]:
    """
    Order centers by projecting onto skeleton and sorting by graph distance from shooter projection.
    centers: list of (x,y) in local coords (same coords as detections_mask)
    detections_mask: binary mask (same size as image) where path/balls are white (255)
    shooter: (x,y) local coords
    Returns ordered centers list (fallback to directional if fails)
    """
    if not centers:
        return []
    # skeletonize
    skel = skeletonize_binary(detections_mask)
    if cv2.countNonZero(skel) == 0:
        # fallback
        return order_chain_directional(centers, shooter)

    # compute graph distances from shooter projected to skeleton
    dist_map = skeleton_graph_distances(
        skel, (int(shooter[0]), int(shooter[1])))
    if dist_map is None:
        return order_chain_directional(centers, shooter)

    # for each center, find nearest skeleton pixel and take its distance
    h, w = skel.shape[:2]
    ordered = []
    dist_list = []
    ys, xs = np.where(skel > 0)
    if len(xs) == 0:
        return order_chain_directional(centers, shooter)
    skel_pts = list(zip(xs.tolist(), ys.tolist()))
    for c in centers:
        cx, cy = int(c[0]), int(c[1])
        # clamp
        cx = max(0, min(w-1, cx))
        cy = max(0, min(h-1, cy))
        # if center is itself on skeleton, take that
        if dist_map[cy, cx] != -1:
            d = dist_map[cy, cx]
            ordered.append((c, d))
            continue
        # else search neighborhood (up to radius)
        found = False
        maxr = 50
        bestd = -1
        for r in range(1, maxr+1):
            x0 = max(0, cx-r)
            x1 = min(w-1, cx+r)
            y0 = max(0, cy-r)
            y1 = min(h-1, cy+r)
            sub = dist_map[y0:y1+1, x0:x1+1]
            sub_nonneg = sub[sub >= 0]
            if sub_nonneg.size > 0:
                bestd = int(sub_nonneg.min())
                found = True
                break
        if found:
            ordered.append((c, bestd))
        else:
            # not found reachable skeleton pixel; give large distance fallback using Euclid
            # compute Euclid distance from shooter
            # scale to keep comparable
            fallback_d = int(euclid(c, shooter) * 10)
            ordered.append((c, fallback_d))
    # sort by distance
    ordered.sort(key=lambda x: x[1])
    return [o[0] for o in ordered]


def point_to_segment_distance(p: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
    px, py = p
    ax, ay = a
    bx, by = b
    dx = bx - ax
    dy = by - ay
    if dx == dy == 0:
        return euclid(p, a)
    t = ((px-ax)*dx + (py-ay)*dy) / (dx*dx + dy*dy)
    t = max(0.0, min(1.0, t))
    projx = ax + t*dx
    projy = ay + t*dy
    return euclid(p, (projx, projy))


def insert_index_for_point(chain: List[Tuple[int, int]], point: Tuple[int, int]) -> int:
    if not chain:
        return 0
    best_i = 0
    best_d = float('inf')
    for i in range(len(chain)-1):
        a = chain[i]
        b = chain[i+1]
        d = point_to_segment_distance(point, a, b)
        if d < best_d:
            best_d = d
            best_i = i+1
    d0 = euclid(point, chain[0])
    if d0 < best_d:
        return 0
    dlast = euclid(point, chain[-1])
    if dlast < best_d:
        return len(chain)
    return best_i
