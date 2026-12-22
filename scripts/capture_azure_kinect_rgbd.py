#!/usr/bin/env python3

from pathlib import Path
import argparse
import json
import time

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture one RGB-D frame from Azure Kinect DK using pyk4a."
    )

    parser.add_argument(
        "--out",
        required=True,
        help="Output folder.",
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=30,
        help="Number of frames to skip before saving.",
    )

    return parser.parse_args()


def save_capture(capture, out_dir, extra_metadata=None):
    color = capture.color
    depth = capture.depth
    transformed_depth = capture.transformed_depth

    if color is None:
        raise RuntimeError("No color frame captured.")

    if depth is None:
        raise RuntimeError("No depth frame captured.")

    # Azure color from pyk4a is usually BGRA.
    if color.ndim == 3 and color.shape[2] == 4:
        bgr = cv2.cvtColor(color, cv2.COLOR_BGRA2BGR)
    elif color.ndim == 3 and color.shape[2] == 3:
        bgr = color
    else:
        raise RuntimeError(f"Unexpected color shape: {color.shape}")

    cv2.imwrite(str(out_dir / "rgb.png"), bgr)

    # Save raw depth and transformed/aligned depth if available.
    np.save(out_dir / "depth_raw.npy", depth)

    if transformed_depth is not None:
        np.save(out_dir / "depth.npy", transformed_depth)
        depth_for_vis = transformed_depth
        depth_type = "transformed_depth_to_color"
    else:
        np.save(out_dir / "depth.npy", depth)
        depth_for_vis = depth
        depth_type = "raw_depth_not_color_aligned"

    depth_float = depth_for_vis.astype(np.float32)
    valid = np.isfinite(depth_float) & (depth_float > 0)

    if np.any(valid):
        lo = np.percentile(depth_float[valid], 1)
        hi = np.percentile(depth_float[valid], 99)
        vis = np.clip((depth_float - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        vis = (vis * 255).astype(np.uint8)
    else:
        vis = np.zeros(depth_float.shape, dtype=np.uint8)

    cv2.imwrite(str(out_dir / "depth_gray.png"), vis)
    cv2.imwrite(str(out_dir / "depth_color.png"), cv2.applyColorMap(vis, cv2.COLORMAP_JET))

    metadata = {
        "camera_name": "azure_kinect_dk",
        "capture_tool": "pyk4a",
        "color_resolution": "720p",
        "depth_mode": "NFOV_UNBINNED",
        "fps": 30,
        "synchronized_images_only": True,
        "color_shape": list(color.shape),
        "rgb_saved_shape": list(bgr.shape),
        "raw_depth_shape": list(depth.shape),
        "depth_saved_type": depth_type,
        "depth_saved_shape": list(depth_for_vis.shape),
        "depth_dtype": str(depth_for_vis.dtype),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "depth.npy is transformed_depth aligned to color if available; otherwise raw depth.",
    }

    if extra_metadata:
        metadata.update(extra_metadata)
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print()
    print("Saved:")
    print(out_dir / "rgb.png")
    print(out_dir / "depth.npy")
    print(out_dir / "depth_raw.npy")
    print(out_dir / "depth_gray.png")
    print(out_dir / "depth_color.png")
    print(out_dir / "metadata.json")
    print()
    print("RGB saved shape:", bgr.shape)
    print("Raw depth shape:", depth.shape)
    print("Saved depth shape:", depth_for_vis.shape)
    print("Saved depth type:", depth_type)
    return metadata


def main():
    from pyk4a import PyK4A, Config, ColorResolution, DepthMode, FPS
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    k4a = PyK4A(
        Config(
            color_resolution=ColorResolution.RES_720P,
            depth_mode=DepthMode.NFOV_UNBINNED,
            camera_fps=FPS.FPS_30,
            synchronized_images_only=True,
        )
    )

    print("Starting Azure Kinect...")
    k4a.start()

    try:
        capture = None

        print(f"Warming up for {args.warmup} frames...")
        for _ in range(args.warmup):
            capture = k4a.get_capture()

        print("Capturing frame...")
        capture = k4a.get_capture()

        save_capture(capture, out_dir)

    finally:
        k4a.stop()


if __name__ == "__main__":
    main()
