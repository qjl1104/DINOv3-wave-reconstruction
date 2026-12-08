"""Recover a metric rigid checkerboard pose per recorded stereo pair."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares


def transform(points, rotation, translation):
    return points @ rotation.T + translation.ravel()


def camera_geometry(archive):
    rotation, translation = archive["R"], archive["T"]
    width, height = map(int, archive["image_size"])
    border = np.array([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]], dtype=float)
    result = []
    for i, (side, label, orientation, center) in enumerate((
        ("left", "左机 .23", np.eye(3), np.zeros(3)),
        ("right", "右机 .22", rotation.T, (-rotation.T @ translation).ravel()),
    ), 1):
        rays = cv2.undistortPoints(border[:, None], archive[f"K{i}"], archive[f"D{i}"])[:, 0]
        frustum = np.column_stack((rays, np.ones(4))) * 175.0
        result.append(dict(id=side, label=label, center=center,
                           optical_axis=orientation[:, 2], up=-orientation[:, 1],
                           frustum_corners_mm=transform(frustum, orientation, center)))
    return result


def estimate_pose(archive, row_id, sources, frame, raw_dir, cameras):
    cols, rows = map(int, archive["board_inner_corners"])
    pitch = float(archive["square_mm"])
    # Origin is the center shared by the inner grid and the printed pattern.
    def grid_points(x, y):
        xx, yy = np.meshgrid(x, y)
        return np.stack((xx-(cols-1)/2, yy-(rows-1)/2, np.zeros_like(xx)), axis=-1) * pitch

    grid = grid_points(np.arange(cols), np.arange(rows)).reshape(-1, 3)
    observed = [archive[f"{side}_corners_px"][row_id].astype(float) for side in ("left", "right")]
    K = [archive["K1"], archive["K2"]]
    D = [archive["D1"], archive["D2"]]
    R, T = archive["R"], archive["T"]
    if not all(np.isfinite(x).all() for x in observed):
        raise ValueError(f"Frame {frame} has an incomplete detected checkerboard.")
    local = []
    for xy, k, d in zip(observed, K, D):
        ok, omega, center = cv2.solvePnP(grid, xy, k, d, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise ValueError(f"Could not initialize frame {frame} from its raw image.")
        local.append((omega.ravel(), center.ravel()))

    def residuals(parameters):
        omega = parameters[:3]
        center = parameters[3:]
        left = transform(grid, cv2.Rodrigues(omega)[0], center)
        right = transform(left, R, T)
        return np.stack([cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), k, d)[0][:, 0] - xy
                         for xyz, k, d, xy in zip((left, right), K, D, observed)])

    fit = least_squares(lambda p: residuals(p).ravel(), np.concatenate(local[0]),
                        method="lm", ftol=1e-12, xtol=1e-12, gtol=1e-12)
    if not fit.success:
        raise RuntimeError(f"Joint fit for frame {frame} failed: {fit.message}")
    rotation = cv2.Rodrigues(fit.x[:3])[0]
    center = fit.x[3:]
    pts = transform(grid, rotation, center)
    if np.min(pts[:, 2]) <= 0 or np.min(transform(pts, R, T)[:, 2]) <= 0:
        raise ValueError(f"Frame {frame} projects behind a camera.")
    norm_errors = np.linalg.norm(residuals(fit.x), axis=2)
    corners = dict(zip("ABCD", [0, cols-1, cols*rows-1, (rows-1)*cols]))
    bounds = grid_points(np.arange(-1, cols+1), np.arange(-1, rows+1))
    camera_coords = np.stack([(c["center"]-center) @ rotation for c in cameras])
    right_pnp_in_left = R.T @ (local[1][1] - T.ravel())
    pose_delta = cv2.Rodrigues(local[0][0])[0].T @ R.T @ cv2.Rodrigues(local[1][0])[0]
    images = [str((raw_dir/sources[f"{s}_file"]).resolve(strict=True)) for s in ("left", "right")]
    return dict(frame=frame, center=center, board_to_left_rotation=rotation,
                grid_vertices_mm=transform(bounds, rotation, center),
                corner_marks={k: pts[i] for k, i in corners.items()},
                corner_pixels={s: {k: xy[i] for k, i in corners.items()}
                               for s, xy in zip(("left", "right"), observed)},
                observed_centroid_pixel_note="Center overlay is the projection of the rigid board center.",
                image_center_pixels=[cv2.projectPoints(x.reshape(1, 3), np.zeros(3), np.zeros(3), k, d)[0][0, 0]
                                     for x, k, d in zip((center, R @ center + T.ravel()), K, D)],
                left_file=images[0], right_file=images[1],
                distance_left_mm=np.linalg.norm(camera_coords[0]), distance_right_mm=np.linalg.norm(camera_coords[1]),
                camera_centers_board_mm=camera_coords, distance_to_plane_mm=np.abs(camera_coords[:, 2]),
                joint_rms_px=np.sqrt(np.mean(norm_errors**2)),
                rms_left_right_px=np.sqrt(np.mean(norm_errors**2, axis=1)),
                p95_left_right_px=np.percentile(norm_errors, 95, axis=1),
                independent_pnp_center_delta_mm=np.linalg.norm(local[0][1] - right_pnp_in_left),
                independent_pnp_angle_delta_deg=np.degrees(np.arccos(np.clip((np.trace(pose_delta)-1)/2, -1, 1))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True, help="SUSTech burst-pose metric NPZ")
    parser.add_argument("--raw", type=Path, required=True, help="Directory containing original calibration captures")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path")
    parser.add_argument("--frames", type=int, nargs="+", default=[1429, -1250, 809],
                        help="Signed calibration burst frame numbers, default view first")
    args = parser.parse_args()
    views = args.calibration.with_name(args.calibration.stem + "_views.csv")
    with views.open(encoding="utf-8-sig", newline="") as stream:
        metadata = list(csv.DictReader(stream))
    with np.load(args.calibration) as archive:
        if str(archive["length_unit"]) != "mm" or str(archive["pose_source"]) != "burst":
            raise ValueError("Expected millimeter intrinsics and burst extrinsics.")
        if not np.array_equal(archive["left_files"], [r["left_file"] for r in metadata]) or not np.array_equal(
                archive["right_files"], [r["right_file"] for r in metadata]):
            raise ValueError("The archive and the view table have different image ordering.")
        by_frame = {int(r["key"]): i for i, r in enumerate(metadata) if r["source"].startswith("burst")}
        cameras = camera_geometry(archive)
        poses = []
        for frame in args.frames:
            if frame not in by_frame:
                raise ValueError(f"Frame {frame} was not sampled in the stereo calibration archive.")
            i = by_frame[frame]
            poses.append(estimate_pose(archive, i, metadata[i], frame, args.raw, cameras))
        rig = dict(unit="mm", default_frame=args.frames[0], calibration_file=str(args.calibration.resolve()),
                   coordinates="Left raw camera: +X image right, +Y image down, +Z forward.",
                   board_coordinates="Origin at pattern center. +x=A to B, +y=A to D, +z=x cross y points to board back. C is nearest the handle on frame +1429.",
                   baseline_mm=np.linalg.norm(archive["T"]),
                   axis_angle_deg=np.degrees(np.arccos(np.clip(np.dot(cameras[0]["optical_axis"], cameras[1]["optical_axis"]), -1, 1))),
                   square_mm=float(archive["square_mm"]), cameras=cameras, poses=poses)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rig, default=lambda v: v.tolist(), ensure_ascii=False,
                                      indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
