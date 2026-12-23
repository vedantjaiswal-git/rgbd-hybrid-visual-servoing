from pathlib import Path
import argparse
import csv

import cv2
import numpy as np


# Real Azure Kinect / green object HSV range.
HSV_LOWER = np.array([45, 25, 25])
HSV_UPPER = np.array([140, 255, 255])

MIN_AREA = 100

# Azure Kinect RGB 720p intrinsics.
DEFAULT_WIDTH = 1280.0
DEFAULT_HEIGHT = 720.0

DEFAULT_FX = 606.32611084
DEFAULT_FY = 606.06768799
DEFAULT_CX = 636.87774658
DEFAULT_CY = 366.11541748

RANSAC_ITERATIONS = 900
DEFAULT_RANSAC_DISTANCE_THRESHOLD = 0.008
MAX_POINTS_FOR_RANSAC = 15000


def get_scaled_intrinsics(image_width, image_height):
    scale_x = image_width / DEFAULT_WIDTH
    scale_y = image_height / DEFAULT_HEIGHT

    fx = DEFAULT_FX * scale_x
    fy = DEFAULT_FY * scale_y
    cx = DEFAULT_CX * scale_x
    cy = DEFAULT_CY * scale_y

    return fx, fy, cx, cy


def parse_depth_scale(depth, depth_scale_arg):
    if depth_scale_arg != "auto":
        scale = float(depth_scale_arg)
        return scale, f"manual_{scale}"

    valid = np.isfinite(depth) & (depth > 0)

    if not np.any(valid):
        return 1.0, "auto_no_valid_depth"

    max_depth = float(np.nanmax(depth[valid]))

    # Azure Kinect transformed depth is uint16 in millimetres.
    if max_depth > 10.0:
        return 0.001, "auto_mm_to_m"

    return 1.0, "auto_m"


def preprocess_depth(depth, depth_scale_arg):
    depth = depth.astype(np.float32)
    scale, mode = parse_depth_scale(depth, depth_scale_arg)
    depth = depth * scale
    depth[~np.isfinite(depth)] = 0.0
    return depth, scale, mode


def largest_contour(mask):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        return None

    return max(contours, key=cv2.contourArea)


def keep_largest_component(mask):
    contour = largest_contour(mask)
    out = np.zeros_like(mask)

    if contour is not None:
        cv2.drawContours(out, [contour], -1, 255, thickness=-1)

    return out


def fill_holes(mask):
    mask = mask.astype(np.uint8)

    h, w = mask.shape[:2]
    flood = mask.copy()
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)

    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    flood_inv = cv2.bitwise_not(flood)

    return cv2.bitwise_or(mask, flood_inv)


def cleanup_mask(mask, open_size=3, close_size=11, fill=True, keep_largest=True):
    mask = mask.astype(np.uint8)

    if open_size > 0:
        kernel_open = np.ones((open_size, open_size), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

    if close_size > 0:
        kernel_close = np.ones((close_size, close_size), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    if fill:
        mask = fill_holes(mask)

    if keep_largest:
        mask = keep_largest_component(mask)

    return mask


def make_hsv_object_mask(rgb):
    blurred = cv2.GaussianBlur(rgb, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(hsv, HSV_LOWER, HSV_UPPER)

    mask = cleanup_mask(
        mask,
        open_size=3,
        close_size=13,
        fill=True,
        keep_largest=True,
    )

    return mask


def make_near_depth_object_mask(
    hsv_mask,
    depth,
    near_percentile=35.0,
    depth_band=0.025,
    min_fraction_of_hsv=0.15,
):
    valid = (hsv_mask > 0) & np.isfinite(depth) & (depth > 0)

    if not np.any(valid):
        return hsv_mask, {
            "near_depth_used": False,
            "near_depth_percentile": near_percentile,
            "near_depth_band": depth_band,
            "near_depth_z": 0.0,
            "near_depth_limit": 0.0,
            "near_depth_pixels": 0,
        }

    z_values = depth[valid].astype(np.float32)

    z_near = float(np.percentile(z_values, near_percentile))
    z_limit = z_near + float(depth_band)

    near_mask = np.zeros_like(hsv_mask, dtype=np.uint8)
    near_mask[valid & (depth <= z_limit)] = 255

    near_mask = cleanup_mask(
        near_mask,
        open_size=3,
        close_size=13,
        fill=True,
        keep_largest=True,
    )

    hsv_pixels = max(cv2.countNonZero(hsv_mask), 1)
    near_pixels = cv2.countNonZero(near_mask)

    if near_pixels < min_fraction_of_hsv * hsv_pixels:
        return hsv_mask, {
            "near_depth_used": False,
            "near_depth_percentile": near_percentile,
            "near_depth_band": depth_band,
            "near_depth_z": z_near,
            "near_depth_limit": z_limit,
            "near_depth_pixels": int(near_pixels),
        }

    return near_mask, {
        "near_depth_used": True,
        "near_depth_percentile": near_percentile,
        "near_depth_band": depth_band,
        "near_depth_z": z_near,
        "near_depth_limit": z_limit,
        "near_depth_pixels": int(near_pixels),
    }


def make_convex_hull_mask(mask):
    contour = largest_contour(mask)
    hull_mask = np.zeros_like(mask)

    if contour is None:
        return hull_mask

    hull = cv2.convexHull(contour)
    cv2.drawContours(hull_mask, [hull], -1, 255, thickness=-1)

    return hull_mask


def make_min_area_rect_mask(mask):
    contour = largest_contour(mask)
    rect_mask = np.zeros_like(mask)

    if contour is None:
        return rect_mask

    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    box = np.intp(box)

    cv2.drawContours(rect_mask, [box], 0, 255, thickness=-1)

    rect_mask = cleanup_mask(
        rect_mask,
        open_size=0,
        close_size=3,
        fill=True,
        keep_largest=True,
    )

    return rect_mask


def make_depth_visualization(depth):
    valid = np.isfinite(depth) & (depth > 0)

    if not np.any(valid):
        gray = np.zeros(depth.shape, dtype=np.uint8)
        color = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
        return gray, color

    d = depth[valid]
    d_min = np.percentile(d, 1)
    d_max = np.percentile(d, 99)

    depth_clipped = np.clip(depth, d_min, d_max)
    depth_norm = (depth_clipped - d_min) / (d_max - d_min + 1e-8)

    depth_gray = (255 * (1.0 - depth_norm)).astype(np.uint8)
    depth_gray[~valid] = 0

    depth_color = cv2.applyColorMap(depth_gray, cv2.COLORMAP_TURBO)

    return depth_gray, depth_color


def depth_pixels_to_points(mask, depth, fx, fy, cx0, cy0):
    ys, xs = np.where((mask > 0) & np.isfinite(depth) & (depth > 0))

    if len(xs) == 0:
        return None, None, None

    z = depth[ys, xs].astype(np.float32)

    x = ((xs.astype(np.float32) - cx0) * z) / fx
    y = ((ys.astype(np.float32) - cy0) * z) / fy

    points = np.stack([x, y, z], axis=1)

    return points, xs, ys


def fit_plane_from_3_points(p1, p2, p3):
    v1 = p2 - p1
    v2 = p3 - p1

    normal = np.cross(v1, v2)
    norm = np.linalg.norm(normal)

    if norm < 1e-8:
        return None

    normal = normal / norm

    if normal[2] < 0:
        normal = -normal

    d = -np.dot(normal, p1)

    return normal, d


def plane_distances(points, normal, d):
    return np.abs(points @ normal + d)


def ransac_plane(points, ransac_threshold):
    n_points = points.shape[0]

    if n_points < 3:
        return None, None

    rng = np.random.default_rng(42)

    if n_points > MAX_POINTS_FOR_RANSAC:
        sample_idx = rng.choice(n_points, size=MAX_POINTS_FOR_RANSAC, replace=False)
        ransac_points = points[sample_idx]
    else:
        ransac_points = points

    best_count = 0
    best_plane = None

    n_ransac = ransac_points.shape[0]

    for _ in range(RANSAC_ITERATIONS):
        ids = rng.choice(n_ransac, size=3, replace=False)

        plane = fit_plane_from_3_points(
            ransac_points[ids[0]],
            ransac_points[ids[1]],
            ransac_points[ids[2]],
        )

        if plane is None:
            continue

        normal, d = plane
        distances = plane_distances(ransac_points, normal, d)
        count = int(np.sum(distances < ransac_threshold))

        if count > best_count:
            best_count = count
            best_plane = plane

    if best_plane is None:
        return None, None

    normal, d = best_plane
    distances_all = plane_distances(points, normal, d)
    inliers_all = distances_all < ransac_threshold

    return best_plane, inliers_all


def make_ransac_plane_mask(candidate_mask, depth, fx, fy, cx0, cy0, ransac_threshold):
    points, xs, ys = depth_pixels_to_points(candidate_mask, depth, fx, fy, cx0, cy0)

    if points is None:
        raise RuntimeError("No valid RGB-D points inside object candidate mask.")

    plane, inliers = ransac_plane(points, ransac_threshold)

    if plane is None:
        raise RuntimeError("RANSAC plane fitting failed.")

    inlier_count = int(np.sum(inliers))

    plane_mask = np.zeros_like(candidate_mask)
    plane_mask[ys[inliers], xs[inliers]] = 255

    plane_mask = cleanup_mask(
        plane_mask,
        open_size=3,
        close_size=11,
        fill=True,
        keep_largest=True,
    )

    normal, d = plane

    plane_info = {
        "plane_normal_x": float(normal[0]),
        "plane_normal_y": float(normal[1]),
        "plane_normal_z": float(normal[2]),
        "plane_d": float(d),
        "plane_inliers": inlier_count,
        "total_points": int(points.shape[0]),
        "ransac_distance_threshold": float(ransac_threshold),
    }

    return plane_mask, plane_info


def normalize_theta(theta):
    theta = float(theta)

    while theta <= -90.0:
        theta += 180.0

    while theta > 90.0:
        theta -= 180.0

    return theta


def features_from_mask(mask):
    contour = largest_contour(mask)

    if contour is None:
        raise RuntimeError("No valid contour found in final mask.")

    area = cv2.contourArea(contour)

    if area < MIN_AREA:
        raise RuntimeError(f"Final contour too small. Area = {area}")

    moments = cv2.moments(contour)

    if moments["m00"] == 0:
        raise RuntimeError("Invalid contour moment.")

    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])

    rect = cv2.minAreaRect(contour)
    theta_raw = float(rect[2])
    theta = normalize_theta(theta_raw)

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0.0

    x, y, w, h = cv2.boundingRect(contour)
    extent = area / float(w * h) if w * h > 0 else 0.0

    return {
        "cx": cx,
        "cy": cy,
        "area": float(area),
        "theta": theta,
        "theta_raw": theta_raw,
        "hull_area": float(hull_area),
        "solidity": float(solidity),
        "bbox_x": int(x),
        "bbox_y": int(y),
        "bbox_w": int(w),
        "bbox_h": int(h),
        "extent": float(extent),
    }, contour


def draw_debug(rgb, mask, method_name):
    vis = rgb.copy()
    features, contour = features_from_mask(mask)

    cv2.drawContours(vis, [contour], -1, (0, 255, 0), 2)

    cx = features["cx"]
    cy = features["cy"]

    cv2.circle(vis, (cx, cy), 7, (0, 0, 255), -1)

    x = features["bbox_x"]
    y = features["bbox_y"]
    w = features["bbox_w"]
    h = features["bbox_h"]

    cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 255), 2)

    cv2.putText(
        vis,
        method_name,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        vis,
        f"cx={cx} cy={cy} A={features['area']:.0f} theta={features['theta']:.2f}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return vis, features


def write_features_csv(
    csv_path,
    features,
    plane_info,
    near_depth_info,
    rgb_path,
    depth_path,
    method,
    depth_scale,
    depth_scale_mode,
    image_width,
    image_height,
    fx,
    fy,
    cx0,
    cy0,
):
    fieldnames = [
        "method",
        "rgb_path",
        "depth_path",
        "image_width",
        "image_height",
        "fx",
        "fy",
        "cx_intrinsic",
        "cy_intrinsic",
        "depth_scale",
        "depth_scale_mode",
        "cx",
        "cy",
        "area",
        "theta",
        "theta_raw",
        "hull_area",
        "solidity",
        "bbox_x",
        "bbox_y",
        "bbox_w",
        "bbox_h",
        "extent",
        "plane_normal_x",
        "plane_normal_y",
        "plane_normal_z",
        "plane_d",
        "plane_inliers",
        "total_points",
        "ransac_distance_threshold",
        "near_depth_used",
        "near_depth_percentile",
        "near_depth_band",
        "near_depth_z",
        "near_depth_limit",
        "near_depth_pixels",
    ]

    row = {
        "method": method,
        "rgb_path": str(rgb_path),
        "depth_path": str(depth_path),
        "image_width": int(image_width),
        "image_height": int(image_height),
        "fx": float(fx),
        "fy": float(fy),
        "cx_intrinsic": float(cx0),
        "cy_intrinsic": float(cy0),
        "depth_scale": float(depth_scale),
        "depth_scale_mode": depth_scale_mode,
    }

    row.update(features)
    row.update(plane_info)
    row.update(near_depth_info)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)


def extract_top_surface_features(
    rgb_path,
    depth_path,
    output_dir,
    depth_scale_arg="auto",
    ransac_threshold=DEFAULT_RANSAC_DISTANCE_THRESHOLD,
    near_percentile=35.0,
    depth_band=0.025,
    final_shape="rect",
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rgb_path = Path(rgb_path)
    depth_path = Path(depth_path)

    rgb = cv2.imread(str(rgb_path))
    depth_raw = np.load(depth_path)

    if rgb is None:
        raise RuntimeError(f"Could not read RGB image: {rgb_path}")

    if depth_raw.shape[:2] != rgb.shape[:2]:
        depth_raw = cv2.resize(
            depth_raw,
            (rgb.shape[1], rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    depth, depth_scale, depth_scale_mode = preprocess_depth(
        depth_raw,
        depth_scale_arg,
    )

    image_height, image_width = rgb.shape[:2]
    fx, fy, cx0, cy0 = get_scaled_intrinsics(image_width, image_height)

    hsv_mask = make_hsv_object_mask(rgb)

    top_candidate_mask, near_depth_info = make_near_depth_object_mask(
        hsv_mask,
        depth,
        near_percentile=near_percentile,
        depth_band=depth_band,
        min_fraction_of_hsv=0.15,
    )

    plane_mask, plane_info = make_ransac_plane_mask(
        top_candidate_mask,
        depth,
        fx,
        fy,
        cx0,
        cy0,
        ransac_threshold=ransac_threshold,
    )

    if final_shape == "rect":
        final_mask = make_min_area_rect_mask(plane_mask)
        method_name = "rgbd_ransac_plane_rect"
    elif final_shape == "hull":
        final_mask = make_convex_hull_mask(plane_mask)
        final_mask = cleanup_mask(
            final_mask,
            open_size=0,
            close_size=7,
            fill=True,
            keep_largest=True,
        )
        method_name = "rgbd_ransac_plane_convex_hull"
    else:
        raise RuntimeError(f"Unknown final_shape: {final_shape}")

    debug, features = draw_debug(
        rgb,
        final_mask,
        method_name,
    )

    depth_gray, depth_color = make_depth_visualization(depth)

    cv2.imwrite(str(output_dir / "top_surface_mask.png"), final_mask)
    cv2.imwrite(str(output_dir / "top_surface_debug.png"), debug)
    cv2.imwrite(str(output_dir / "depth_gray.png"), depth_gray)
    cv2.imwrite(str(output_dir / "depth_color.png"), depth_color)
    cv2.imwrite(str(output_dir / "hsv_object_mask.png"), hsv_mask)
    cv2.imwrite(str(output_dir / "top_candidate_mask.png"), top_candidate_mask)
    cv2.imwrite(str(output_dir / "ransac_plane_mask.png"), plane_mask)

    write_features_csv(
        csv_path=output_dir / "top_surface_features.csv",
        features=features,
        plane_info=plane_info,
        near_depth_info=near_depth_info,
        rgb_path=rgb_path,
        depth_path=depth_path,
        method=method_name,
        depth_scale=depth_scale,
        depth_scale_mode=depth_scale_mode,
        image_width=image_width,
        image_height=image_height,
        fx=fx,
        fy=fy,
        cx0=cx0,
        cy0=cy0,
    )

    print("Saved:")
    print(output_dir / "top_surface_mask.png")
    print(output_dir / "top_surface_debug.png")
    print(output_dir / "top_surface_features.csv")

    print()
    print("Depth preprocessing:")
    print(f"depth_scale: {depth_scale}")
    print(f"depth_scale_mode: {depth_scale_mode}")

    print()
    print("Near-depth filtering:")
    for key, value in near_depth_info.items():
        print(f"{key}: {value}")

    print()
    print("Features:")
    for key, value in features.items():
        print(f"{key}: {value}")

    print()
    print("Plane info:")
    for key, value in plane_info.items():
        print(f"{key}: {value}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Experimental real Azure Kinect RGB-D top-surface feature extractor."
    )

    parser.add_argument("--rgb", required=True, help="Path to RGB image.")
    parser.add_argument("--depth", required=True, help="Path to depth .npy file.")
    parser.add_argument("--out", required=True, help="Output directory.")

    parser.add_argument(
        "--depth-scale",
        default="auto",
        help="Depth scale. Use auto, 1.0 for metres, or 0.001 for millimetres.",
    )

    parser.add_argument(
        "--ransac-threshold",
        type=float,
        default=DEFAULT_RANSAC_DISTANCE_THRESHOLD,
        help="RANSAC plane distance threshold in metres.",
    )

    parser.add_argument(
        "--near-percentile",
        type=float,
        default=35.0,
        help="Percentile of object depth used as near-depth reference.",
    )

    parser.add_argument(
        "--depth-band",
        type=float,
        default=0.025,
        help="Depth band in metres above near-depth reference for top candidate filtering.",
    )

    parser.add_argument(
        "--final-shape",
        choices=["rect", "hull"],
        default="rect",
        help="Final mask shape. rect fits a rotated rectangle; hull uses convex hull.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    extract_top_surface_features(
        rgb_path=args.rgb,
        depth_path=args.depth,
        output_dir=args.out,
        depth_scale_arg=args.depth_scale,
        ransac_threshold=args.ransac_threshold,
        near_percentile=args.near_percentile,
        depth_band=args.depth_band,
        final_shape=args.final_shape,
    )


if __name__ == "__main__":
    main()
