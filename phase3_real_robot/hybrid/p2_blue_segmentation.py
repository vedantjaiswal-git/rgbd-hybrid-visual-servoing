"""Explicit P2-only blue candidate generation. No robot or controller code."""
import cv2
import numpy as np

VERSION = 'p2-blue-chroma-v2'
CONFIG = dict(version=VERSION, saturation_mode_separation=60., minimum_chromatic_saturation=100.,
    minimum_measured_support_pixels=591, object_dimensions_m=[.08, .08, .04],
    metric_tolerance_ransac_multiples=2., reject_image_clipping=True,
    no_position_prior=True, no_legacy_fallback=True)


def blue_candidates(rgb, blue_range):
    """Separate the saturated object mode from weakly blue table/shadow pixels.

    Otsu chooses the saturation split per image, inside the existing blue hue
    family. A near-uniform saturated object does not need a second mode.
    No confident chromatic mode means rejection, never broad-HSV fallback.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    lower, upper = blue_range
    broad = cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
    values = hsv[:, :, 1][broad > 0]
    if len(values) < CONFIG['minimum_measured_support_pixels']:
        raise ValueError('P2 blue target absent: insufficient color support')
    cut, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    low, high = values[values <= cut], values[values > cut]
    separation = float(np.median(high) - np.median(low)) if len(low) and len(high) else 0.
    if separation >= CONFIG['saturation_mode_separation'] and len(high) >= CONFIG['minimum_measured_support_pixels']:
        if np.median(high) < CONFIG['minimum_chromatic_saturation']:
            raise ValueError('P2 blue target absent: no saturated object mode')
        threshold = float(cut)
    else:
        if np.median(values) < CONFIG['minimum_chromatic_saturation']:
            raise ValueError('P2 blue target absent: color identity uncertain')
        threshold = CONFIG['minimum_chromatic_saturation'] - 1
    mask = ((broad > 0) & (hsv[:, :, 1] > threshold)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return mask, dict(version=VERSION, saturation_threshold=threshold, saturation_mode_separation=separation)


def validate_blue_component(mask, plane_info, intrinsics, tolerance, plane_mask=None):
    """Check current object visibility and metric size using measured plane fit."""
    if np.any(mask[0]) or np.any(mask[-1]) or np.any(mask[:, 0]) or np.any(mask[:, -1]):
        raise ValueError('P2 blue object touches image edge; complete target unobservable')
    # Full silhouette is used for clipping; measured top plane for metric size.
    metric_mask = plane_mask if plane_mask is not None else mask
    contours, _ = cv2.findContours(metric_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1:
        raise ValueError('P2 blue component is not unique')
    quad = cv2.boxPoints(cv2.minAreaRect(contours[0]))
    k = intrinsics
    rays = np.c_[(quad[:, 0] - k['cx']) / k['fx'], (quad[:, 1] - k['cy']) / k['fy'], np.ones(4)]
    normal = np.array([plane_info['plane_normal_' + a] for a in 'xyz'])
    z = -plane_info['plane_d'] / (rays @ normal)
    if not np.isfinite(z).all() or np.min(z) <= 0:
        raise ValueError('P2 blue component has invalid measured geometry')
    points = rays * z[:, None]
    lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    short, long = float(min(lengths)), float(max(lengths))
    side, _, height = CONFIG['object_dimensions_m']
    slack = CONFIG['metric_tolerance_ransac_multiples'] * tolerance
    # RGB can include a visible side face. Bound it using the KNOWN 40-mm height.
    if not (abs(short - side) <= slack and side - slack <= long <= side + height + slack):
        raise ValueError(f'P2 blue component has implausible metric size: {lengths.tolist()}')
    return dict(metric_edges_m=lengths.tolist(), tolerance_m=slack)
