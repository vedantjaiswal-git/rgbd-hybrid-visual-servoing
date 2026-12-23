#!/usr/bin/env python3

import json
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "real_camera_extrinsic.json"


def load_ee_T_camera_optical(path=DEFAULT_CONFIG):
    with open(path, "r") as f:
        cfg = json.load(f)

    T = np.asarray(cfg["ee_T_camera_optical"], dtype=np.float64)

    if T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transform, got {T.shape}")

    if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0]):
        raise ValueError("Invalid homogeneous-transform last row")

    R = T[:3, :3]

    if not np.allclose(R.T @ R, np.eye(3), atol=1e-9):
        raise ValueError("Rotation matrix is not orthonormal")

    if not np.isclose(np.linalg.det(R), 1.0, atol=1e-9):
        raise ValueError("Rotation determinant is not +1")

    return T


def invert_transform(T):
    R = T[:3, :3]
    t = T[:3, 3]

    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def adjoint(T):
    """
    SE(3) adjoint for twists ordered:
        [vx, vy, vz, wx, wy, wz]

    If T_A_B maps coordinates from frame B into frame A,
    then:

        V_A = Ad(T_A_B) @ V_B
    """
    R = T[:3, :3]
    p = T[:3, 3]

    px = np.array([
        [0.0, -p[2], p[1]],
        [p[2], 0.0, -p[0]],
        [-p[1], p[0], 0.0],
    ])

    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[:3, 3:] = px @ R
    Ad[3:, 3:] = R

    return Ad


def camera_twist_to_ee(v_camera, T_ee_camera=None):
    """
    Convert an optical-camera-frame body twist to ee_link coordinates.

    Input/output ordering:
        [vx, vy, vz, wx, wy, wz]
    """
    if T_ee_camera is None:
        T_ee_camera = load_ee_T_camera_optical()

    v_camera = np.asarray(v_camera, dtype=np.float64).reshape(6)

    return adjoint(T_ee_camera) @ v_camera


if __name__ == "__main__":
    T = load_ee_T_camera_optical()

    np.set_printoptions(precision=6, suppress=True)

    print("ee_T_camera_optical:")
    print(T)

    print("\ncamera_T_ee:")
    print(invert_transform(T))

    print("\nAdjoint ee<-camera:")
    print(adjoint(T))

    print("\nZero-twist sanity check:")
    print(camera_twist_to_ee(np.zeros(6)))
