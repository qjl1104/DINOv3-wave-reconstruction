"""Full-view, horizontal rectification for the two SUSTech pool cameras."""

import cv2
import numpy as np


def _image_border(width, height):
    x = np.arange(width, dtype=np.float64)
    y = np.arange(height, dtype=np.float64)
    return np.vstack((
        np.column_stack((x, np.zeros_like(x))),
        np.column_stack((x, np.full_like(x, height - 1))),
        np.column_stack((np.zeros_like(y), y)),
        np.column_stack((np.full_like(y, width - 1), y)),
    )).reshape(-1, 1, 2)


def rectify_full_view(K_left, D_left, K_right, D_right, R, T, image_size):
    """Return maps and a common pinhole canvas for X_right = R @ X_left + T.

    The x axis points from the left camera center to the right camera center.
    Both projections use one principal point, so points in front have positive
    x_left - x_right disparity. Lengths from Q or triangulation use T's unit.
    """
    right_center = -R.T @ np.asarray(T, dtype=np.float64).reshape(3)
    baseline = np.linalg.norm(right_center)
    if not np.isfinite(baseline) or baseline <= 0:
        raise ValueError("The stereo baseline must be finite and nonzero.")
    x_axis = right_center / baseline
    mean_view = np.array([0.0, 0.0, 1.0]) + R[2, :]
    forward = mean_view - x_axis * np.dot(x_axis, mean_view)
    if np.linalg.norm(forward) < 1e-8:
        raise ValueError("The cameras do not define a common forward viewing direction.")
    z_axis = forward / np.linalg.norm(forward)
    R1 = np.stack((x_axis, np.cross(z_axis, x_axis), z_axis))
    R2 = R1 @ R.T

    # Size the common canvas from BOTH raw sensor outlines. The camera images
    # have nearly opposite roll. A sensor-sized default canvas clips these views.
    focal = np.mean([K_left[0, 0], K_left[1, 1], K_right[0, 0], K_right[1, 1]])
    border = _image_border(*image_size)
    outlines = []
    for K, D, rotation in ((K_left, D_left, R1), (K_right, D_right, R2)):
        xy = cv2.undistortPoints(border, K, D).reshape(-1, 2)
        rays = np.column_stack((xy, np.ones(len(xy)))) @ rotation.T
        if np.any(rays[:, 2] <= 0) or not np.isfinite(rays).all():
            raise ValueError("A sensor border crosses the rectified camera horizon.")
        outlines.append(focal * rays[:, :2] / rays[:, 2:3])
    outlines = np.vstack(outlines)
    lower = np.floor(outlines.min(axis=0)).astype(int) - 2
    upper = np.ceil(outlines.max(axis=0)).astype(int) + 2
    size = tuple(map(int, upper - lower + 1))
    if max(size) >= 32767:
        raise ValueError(f"Rectified canvas {size} is too large for OpenCV remap.")
    cx, cy = -lower
    K_rect = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])
    P1 = np.column_stack((K_rect, np.zeros(3)))
    P2 = P1.copy()
    P2[0, 3] = -focal * baseline
    Q = np.array([[1, 0, 0, -cx], [0, 1, 0, -cy], [0, 0, 0, focal],
                  [0, 0, 1 / baseline, 0]])
    result = dict(R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
                  image_size=np.asarray(image_size), rectified_size=np.asarray(size))
    for side, K, D, rotation in (
        ("left", K_left, D_left, R1), ("right", K_right, D_right, R2)
    ):
        map1, map2 = cv2.initUndistortRectifyMap(K, D, rotation, K_rect, size, cv2.CV_16SC2)
        result[f"map1_{side}"] = map1
        result[f"map2_{side}"] = map2
    return result
