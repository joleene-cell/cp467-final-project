from pathlib import Path
import cv2
import numpy as np

from utils import load_frame, load_split, gt_corners, draw_corners

CANNY_LOW = 45
CANNY_HIGH = 135
HOUGH_THRESHOLD = 45
MIN_LINE_LENGTH_RATIO = 0.075
MAX_LINE_GAP = 22

MAX_LINES = 36
MAX_ANCHORS = 6
MAX_FAMILY_LINES = 18
MAX_LINE_PAIRS = 8

MIN_PAIR_SEPARATION_RATIO = 0.075
MIN_AREA_RATIO = 0.025
MAX_AREA_RATIO = 0.78
MIN_SIDE_RATIO = 0.055
MIN_EDGE_SUPPORT = 0.20
MIN_MEAN_SUPPORT = 0.34
MIN_SEGMENT_COVERAGE = 0.12

# After geometric scoring, compare a small number of distinct candidates by
# the amount of document-like detail inside the proposed page. This helps
# distinguish a real page boundary from a strong line printed within a page.
MAX_REFINED_CANDIDATES = 4
DETAIL_SCORE_WEIGHT = 50.0
AREA_SCORE_WEIGHT = 2.0


def line_from_segment(x1, y1, x2, y2):
    a, b = float(y1 - y2), float(x2 - x1)
    norm = np.hypot(a, b)
    if norm < 1e-6:
        return None
    a, b = a / norm, b / norm
    c = a * x1 + b * y1
    if a < 0 or (abs(a) < 1e-8 and b < 0):
        a, b, c = -a, -b, -c
    return {
        "a": a, "b": b, "c": c,
        "angle": float(np.arctan2(y2 - y1, x2 - x1) % np.pi),
        "length": float(norm),
        "segment": np.array([[x1, y1], [x2, y2]], dtype=np.float32),
    }


def angle_difference(a, b):
    d = abs(a - b) % np.pi
    return min(d, np.pi - d)


def intersection(l1, l2):
    det = l1["a"] * l2["b"] - l2["a"] * l1["b"]
    if abs(det) < 1e-5:
        return None
    x = (l1["c"] * l2["b"] - l2["c"] * l1["b"]) / det
    y = (l1["a"] * l2["c"] - l2["a"] * l1["c"]) / det
    return np.array([x, y], dtype=np.float32)


def line_distance(l1, l2):
    """Symmetric distance between two nearly parallel line segments."""
    p1 = np.mean(l1["segment"], axis=0)
    p2 = np.mean(l2["segment"], axis=0)
    d1 = abs(l2["a"] * p1[0] + l2["b"] * p1[1] - l2["c"])
    d2 = abs(l1["a"] * p2[0] + l1["b"] * p2[1] - l1["c"])
    return float(0.5 * (d1 + d2))


def order_quad(points):
    """Order four convex points around their centroid (avoids sum/diff duplicates)."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    centre = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    pts = pts[np.argsort(angles)]
    # In image coordinates this ordering is clockwise. Start at the upper-left-ish point.
    start = int(np.argmin(pts[:, 0] + pts[:, 1]))
    pts = np.roll(pts, -start, axis=0)
    return pts.astype(np.float32)


def merge_collinear(lines, angle_tol=3.0, distance_tol=9.0):
    groups = []
    for line in sorted(lines, key=lambda item: item["length"], reverse=True):
        for group in groups:
            ref = group[0]
            if angle_difference(line["angle"], ref["angle"]) <= np.deg2rad(angle_tol) and line_distance(line, ref) <= distance_tol:
                group.append(line)
                break
        else:
            groups.append([line])

    merged = []
    for group in groups:
        ref = group[0]
        direction = np.array([np.cos(ref["angle"]), np.sin(ref["angle"])], dtype=np.float32)
        pts = np.vstack([item["segment"] for item in group])
        projection = pts @ direction
        merged_line = line_from_segment(*pts[np.argmin(projection)], *pts[np.argmax(projection)])
        if merged_line is not None:
            merged.append(merged_line)
    return merged


def get_line_families(lines):
    families = []
    lines = sorted(lines, key=lambda item: item["length"], reverse=True)
    for anchor in lines[:MAX_ANCHORS]:
        family_a, family_b = [], []
        for line in lines:
            diff = angle_difference(line["angle"], anchor["angle"])
            if diff <= np.deg2rad(13):
                family_a.append(line)
            elif np.deg2rad(70) <= diff <= np.deg2rad(110):
                family_b.append(line)
        if len(family_a) >= 2 and len(family_b) >= 2:
            families.append((family_a[:MAX_FAMILY_LINES], family_b[:MAX_FAMILY_LINES]))
    return families


def line_pairs(family, shape):
    h, w = shape[:2]
    min_sep = MIN_PAIR_SEPARATION_RATIO * min(h, w)
    pairs = []
    for i in range(len(family)):
        for j in range(i + 1, len(family)):
            first, second = family[i], family[j]
            sep = line_distance(first, second)
            if sep < min_sep:
                continue
            # Prefer pairs with long segments and meaningful separation, without
            # rewarding arbitrarily huge rectangles.
            score = np.sqrt(first["length"] * second["length"]) * min(sep, 0.55 * min(h, w))
            pairs.append((score, first, second))
    pairs.sort(key=lambda item: item[0], reverse=True)
    return [(first, second) for _, first, second in pairs[:MAX_LINE_PAIRS]]


def segment_coverage(line, p1, p2):
    s0, s1 = line["segment"]
    vector = s1 - s0
    denom = float(np.dot(vector, vector))
    side_length = float(np.linalg.norm(p2 - p1))
    if denom < 1e-6 or side_length < 1e-6:
        return 0.0
    t1 = float(np.dot(p1 - s0, vector) / denom)
    t2 = float(np.dot(p2 - s0, vector) / denom)
    lo, hi = sorted((t1, t2))
    overlap = max(0.0, min(hi, 1.0) - max(lo, 0.0))
    return float(np.clip(overlap * line["length"] / side_length, 0.0, 1.0))


def edge_support(distance_map, p1, p2):
    length = float(np.linalg.norm(p2 - p1))
    if length < 8:
        return 0.0
    count = min(90, max(25, int(length / 6)))
    points = np.linspace(p1, p2, count)
    xs = np.clip(np.rint(points[:, 0]).astype(np.int32), 0, distance_map.shape[1] - 1)
    ys = np.clip(np.rint(points[:, 1]).astype(np.int32), 0, distance_map.shape[0] - 1)
    return float(np.mean(distance_map[ys, xs] <= 2.5))


def score_quad(corners, boundary_lines, distance_map):
    h, w = distance_map.shape[:2]
    if not np.isfinite(corners).all():
        return None
    if (np.any(corners[:, 0] < 2) or np.any(corners[:, 0] >= w - 2) or
            np.any(corners[:, 1] < 2) or np.any(corners[:, 1] >= h - 2)):
        return None
    polygon = corners.reshape(-1, 1, 2).astype(np.float32)
    if not cv2.isContourConvex(polygon):
        return None
    area_ratio = abs(cv2.contourArea(polygon)) / float(w * h)
    if not MIN_AREA_RATIO <= area_ratio <= MAX_AREA_RATIO:
        return None

    sides = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(sides, axis=1)
    if np.min(lengths) < MIN_SIDE_RATIO * min(h, w):
        return None

    angles = []
    for i in range(4):
        v1 = corners[i - 1] - corners[i]
        v2 = corners[(i + 1) % 4] - corners[i]
        denom = np.linalg.norm(v1) * np.linalg.norm(v2)
        if denom < 1e-6:
            return None
        angles.append(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / denom, -1, 1))))
    if min(angles) < 35 or max(angles) > 145:
        return None

    supports, coverages, extrapolation = [], [], []
    for i, line in enumerate(boundary_lines):
        p1, p2 = corners[i], corners[(i + 1) % 4]
        support = edge_support(distance_map, p1, p2)
        coverage = segment_coverage(line, p1, p2)
        # Every side must have real evidence. A long extrapolated line alone
        # cannot qualify as a document edge.
        if support < MIN_EDGE_SUPPORT and coverage < MIN_SEGMENT_COVERAGE:
            return None
        supports.append(support)
        coverages.append(coverage)
        extrapolation.append(max(0.0, 1.0 - coverage))

    mean_support = float(np.mean(supports))
    if mean_support < MIN_MEAN_SUPPORT:
        return None

    # No reward for  choosing a large polygon. Score edge evidence,
    # segment overlap and consistency; penalize sides requiring extrapolation.
    support_score = mean_support
    weakest_side = float(min(supports))
    coverage_score = float(np.mean(coverages))
    length_score = min(1.0, float(np.mean(lengths)) / (0.30 * max(h, w)))
    extrapolation_penalty = float(np.mean(extrapolation))
    area_penalty = 0.15 if area_ratio > 0.68 else 0.0

    return (3.0 * support_score + 1.2 * weakest_side +
            1.4 * coverage_score + 0.25 * length_score -
            1.0 * extrapolation_penalty - area_penalty)


def _match_boundary_lines(corners, line_a1, line_a2, line_b1, line_b2):
    mids = [0.5 * (corners[i] + corners[(i + 1) % 4]) for i in range(4)]
    def distance(point, line):
        return abs(line["a"] * point[0] + line["b"] * point[1] - line["c"])
    # For the sorted polygon: sides are top/right/bottom/left, approximately.
    options_a = [(line_a1, line_a2), (line_a2, line_a1)]
    options_b = [(line_b1, line_b2), (line_b2, line_b1)]
    best_lines, best_cost = None, float("inf")
    for top, bottom in options_a:
        for right, left in options_b:
            lines = [top, right, bottom, left]
            cost = sum(distance(mids[i], lines[i]) for i in range(4))
            if cost < best_cost:
                best_cost, best_lines = cost, lines
    return best_lines


def document_detail_score(edges, corners):
    target_w, target_h = 180, 230
    destination = np.array(
        [[0, 0], [target_w - 1, 0],
         [target_w - 1, target_h - 1], [0, target_h - 1]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(
        np.asarray(corners, dtype=np.float32), destination
    )
    rectified = cv2.warpPerspective(
        edges, transform, (target_w, target_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # Ignore the outer 10% where the page boundary and warp artifacts lie.
    margin_x = int(0.10 * target_w)
    margin_y = int(0.10 * target_h)
    interior = rectified[margin_y:target_h - margin_y,
                         margin_x:target_w - margin_x]
    return float(np.mean(interior > 0))


def detect_hough(img):
    """Detect a document using Hough line segments.

    Returns (corners, edges). Corners are ordered TL, TR, BR, BL. Candidate
    selection first checks line/quad geometry, then re-ranks the best distinct
    candidates using edge support, interior document detail, and a mild area
    preference. No fixed document aspect ratio or image-centre prior is used.
    """
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("detect_hough expects a non-empty BGR image")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    edges = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1
    )

    h, w = img.shape[:2]
    raw = cv2.HoughLinesP(
        edges, 1, np.pi / 180, HOUGH_THRESHOLD,
        minLineLength=max(15, int(MIN_LINE_LENGTH_RATIO * min(h, w))),
        maxLineGap=MAX_LINE_GAP,
    )
    if raw is None:
        return None, edges

    lines = []
    for x1, y1, x2, y2 in raw.reshape(-1, 4):
        line = line_from_segment(x1, y1, x2, y2)
        if line is not None:
            lines.append(line)
    if len(lines) < 4:
        return None, edges

    lines = sorted(
        merge_collinear(lines), key=lambda item: item["length"], reverse=True
    )[:MAX_LINES]
    if len(lines) < 4:
        return None, edges

    distance_map = cv2.distanceTransform(
        cv2.bitwise_not(edges), cv2.DIST_L2, 3
    )

    # Keep the best score for each geometrically distinct quadrilateral.
    candidates = []
    duplicate_tolerance = 4.0

    for family_a, family_b in get_line_families(lines):
        pairs_a = line_pairs(family_a, img.shape)
        pairs_b = line_pairs(family_b, img.shape)

        for a1, a2 in pairs_a:
            for b1, b2 in pairs_b:
                angle = np.degrees(angle_difference(a1["angle"], b1["angle"]))
                if not 65 <= angle <= 115:
                    continue

                points = [
                    intersection(a1, b1), intersection(a1, b2),
                    intersection(a2, b2), intersection(a2, b1),
                ]
                if any(point is None for point in points):
                    continue

                corners = order_quad(points)
                boundary_lines = _match_boundary_lines(corners, a1, a2, b1, b2)
                base_score = score_quad(corners, boundary_lines, distance_map)
                if base_score is None:
                    continue

                duplicate_index = None
                for candidate_index, candidate in enumerate(candidates):
                    mean_corner_shift = float(np.mean(
                        np.linalg.norm(candidate["corners"] - corners, axis=1)
                    ))
                    if mean_corner_shift <= duplicate_tolerance:
                        duplicate_index = candidate_index
                        break

                item = {
                    "base_score": float(base_score),
                    "corners": corners.astype(np.float32),
                }
                if duplicate_index is None:
                    candidates.append(item)
                elif base_score > candidates[duplicate_index]["base_score"]:
                    candidates[duplicate_index] = item

    if not candidates:
        return None, edges

    # Limit the more expensive rectification step to the strongest distinct
    # geometric candidates. This also prevents a tiny, text-heavy subregion
    # from outranking the whole page merely because it contains dense text.
    candidates.sort(key=lambda item: item["base_score"], reverse=True)
    top_geometric_score = candidates[0]["base_score"]
    # Only use interior detail to break close geometric ties. A candidate with
    # substantially weaker line/edge evidence must not win just because it
    # happens to enclose text or a textured part of the scene.
    finalists = [
        item for item in candidates
        if item["base_score"] >= top_geometric_score - 0.30
    ][:MAX_REFINED_CANDIDATES]

    best_score = -np.inf
    best_corners = None
    image_area = float(h * w)

    for candidate in finalists:
        corners = candidate["corners"]
        area_ratio = abs(cv2.contourArea(
            corners.reshape(-1, 1, 2).astype(np.float32)
        )) / image_area
        detail = document_detail_score(edges, corners)

        # The detail cue resolves cases where a strong internal printed line
        # competes with the actual page edge. The area term is deliberately
        # mild: it favours the complete page without preferring huge table
        # boundaries (which must still pass all four-side edge checks).
        refined_score = (
            candidate["base_score"]
            + DETAIL_SCORE_WEIGHT * detail
            + AREA_SCORE_WEIGHT * area_ratio
        )

        if refined_score > best_score:
            best_score = refined_score
            best_corners = corners

    if best_corners is None:
        return None, edges
    return order_quad(best_corners).astype(np.float32), edges


if __name__ == "__main__":
    out = Path("../output_images/hough")
    out.mkdir(parents=True, exist_ok=True)
    validation = load_split("validation")
    sample = validation.sample(min(50, len(validation)), random_state=0)

    success = 0
    fail = 0
    for i, row in sample.iterrows():
        img, scale = load_frame(row)
        gt = gt_corners(row, scale)
        predicted, edges = detect_hough(img)
        output = draw_corners(img, gt, color=(0, 0, 255))
        if predicted is None:
            fail += 1
            print(f"{i}: no Hough quadrilateral detected")
        else:
            success += 1
            print(f"{i}: Hough quadrilateral detected")
            output = draw_corners(output, predicted, color=(0, 255, 0))
        cv2.imwrite(str(out / f"{i}_result.jpg"), output)
        cv2.imwrite(str(out / f"{i}_edges.jpg"), edges)

    print("\nHough test finished")
    print("Successful: ", success)
    print("Failed: ", fail)
