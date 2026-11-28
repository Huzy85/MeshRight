"""Photo-guided repair: estimate camera pose from 2D-3D correspondences,
project the scan onto the photo, and find regions where the scan is missing
geometry the photo shows as intact.

No OpenCV required — uses DLT camera pose estimation with numpy/scipy and
PIL for image I/O.
"""

from __future__ import annotations

import numpy as np
import trimesh
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image as PilImage


# ---------------------------------------------------------------- camera math


def _normalise_2d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Isotropic normalisation for DLT stability. Returns (pts_norm, T) where T
    is the 3×3 normalisation matrix such that pts_norm = (T @ hom(pts).T).T."""
    c = pts.mean(axis=0)
    scale = np.sqrt(2) / (np.linalg.norm(pts - c, axis=1).mean() + 1e-9)
    T = np.array([[scale, 0, -scale * c[0]],
                  [0, scale, -scale * c[1]],
                  [0, 0, 1]], dtype=np.float64)
    hom = np.column_stack([pts, np.ones(len(pts))])
    return (T @ hom.T).T[:, :2], T


def _normalise_3d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Isotropic normalisation in 3D. Returns (pts_norm, T) where T is 4×4."""
    c = pts.mean(axis=0)
    scale = np.sqrt(3) / (np.linalg.norm(pts - c, axis=1).mean() + 1e-9)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = scale * np.eye(3)
    T[:3, 3] = -scale * c
    return (pts - c) * scale, T


def camera_pose_from_correspondences(
    pts2d: np.ndarray,
    pts3d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate camera intrinsics + pose from ≥4 2D-3D point pairs.

    Parameters
    ----------
    pts2d : (N, 2) image pixel coordinates [x, y]
    pts3d : (N, 3) world / model coordinates [X, Y, Z]

    Returns
    -------
    P   : (3, 4) full projection matrix  (x_h = P @ X_h)
    K   : (3, 3) intrinsic matrix (camera)
    Rt  : (3, 4) extrinsic matrix [R | t]
    """
    pts2d = np.asarray(pts2d, dtype=np.float64)
    pts3d = np.asarray(pts3d, dtype=np.float64)
    assert len(pts2d) >= 4 and len(pts2d) == len(pts3d), \
        "Need at least 4 matching 2D-3D point pairs."

    # Normalise for numerical stability
    p2n, T2 = _normalise_2d(pts2d)
    p3n, T3 = _normalise_3d(pts3d)

    # Build the DLT constraint matrix A (2N × 12)
    N = len(pts2d)
    A = np.zeros((2 * N, 12), dtype=np.float64)
    for i, ((u, v), (X, Y, Z)) in enumerate(zip(p2n, p3n)):
        r = np.array([X, Y, Z, 1.0])
        A[2 * i,     :4]  = r
        A[2 * i,     8:]  = -u * r
        A[2 * i + 1, 4:8] = r
        A[2 * i + 1, 8:]  = -v * r

    # Least-squares solution: last column of V in SVD
    _, _, Vt = np.linalg.svd(A)
    p = Vt[-1].reshape(3, 4)

    # Denormalise: P_orig = T2_inv @ p @ T3
    T3_hom = T3  # already 4×4
    # T2 applied to image: T2_inv is the inverse
    T2_inv = np.linalg.inv(T2)
    P = T2_inv @ p @ T3_hom

    # Decompose P into K and [R | t] via RQ decomposition of the left 3×3
    M = P[:3, :3]
    # RQ decomposition using QR on the reversed matrix
    Q, R = np.linalg.qr(M[::-1, ::-1].T)
    K = R[::-1, ::-1].T
    Rmat = Q[::-1, ::-1].T

    # Enforce positive diagonal on K (canonical form)
    signs = np.sign(np.diag(K))
    K = K * signs[:, None]
    Rmat = Rmat * signs[:, None]

    # Normalise K so K[2,2] == 1
    K /= K[2, 2]

    # Recover t
    t = np.linalg.inv(K) @ P[:3, 3]
    Rt = np.column_stack([Rmat, t])

    return P, K, Rt


def project_vertices(vertices: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Project 3D vertices to 2D image coordinates using projection matrix P."""
    verts_h = np.column_stack([vertices, np.ones(len(vertices))])
    proj_h = (P @ verts_h.T).T  # (N, 3)
    w = proj_h[:, 2:3]
    w = np.where(np.abs(w) < 1e-9, 1e-9, w)
    return proj_h[:, :2] / w


# ---------------------------------------------------------------- silhouette


def extract_object_mask(image: "PilImage.Image", threshold: int = 30) -> np.ndarray:
    """Return a boolean mask (H, W) where True = object (non-background).

    Simple approach: assumes the background is near the image border.
    Works well on a uniform or neutral background (typical product/object photo).
    """
    import numpy as np
    grey = np.asarray(image.convert("L"), dtype=np.uint8)
    # Background sample from the four corners
    h, w = grey.shape
    margin = max(5, min(h, w) // 20)
    corners = np.concatenate([
        grey[:margin, :margin].ravel(),
        grey[:margin, -margin:].ravel(),
        grey[-margin:, :margin].ravel(),
        grey[-margin:, -margin:].ravel(),
    ])
    bg_val = float(np.median(corners))
    diff = np.abs(grey.astype(float) - bg_val)
    # Dilate with a simple box to close small gaps
    from scipy.ndimage import binary_fill_holes, uniform_filter
    soft = uniform_filter(diff, size=5)
    mask = soft > threshold
    return binary_fill_holes(mask)


def silhouette_hull_2d(projected_pts: np.ndarray) -> np.ndarray:
    """Convex hull of the 2D projected scan points (N, 2) → hull vertices."""
    from scipy.spatial import ConvexHull
    try:
        hull = ConvexHull(projected_pts)
        return projected_pts[hull.vertices]
    except Exception:
        return projected_pts


def point_in_hull(pts: np.ndarray, hull_verts: np.ndarray) -> np.ndarray:
    """Return bool array: which of pts (N,2) are inside the convex hull_verts (M,2)."""
    from scipy.spatial import ConvexHull, Delaunay
    try:
        tri = Delaunay(hull_verts)
        return tri.find_simplex(pts) >= 0
    except Exception:
        return np.ones(len(pts), dtype=bool)


# ---------------------------------------------------------------- gap detection


def find_gap_boundary_edges(
    mesh: trimesh.Trimesh,
    P: np.ndarray,
    photo_mask: np.ndarray,
    img_w: int,
    img_h: int,
) -> list[int]:
    """Return indices of boundary-edge vertices that fall inside the photo object
    but are on the open wound boundary of the scan.

    These are the vertices that need to be filled: the scan is intact elsewhere
    but these edges sit inside a region the photo shows as solid material.
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    proj = project_vertices(verts, P)  # (N, 2)

    # Find boundary vertices (appear on only-once edges)
    unique_e, counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    boundary_edges = unique_e[counts == 1]
    if len(boundary_edges) == 0:
        return []
    boundary_verts = np.unique(boundary_edges)

    # Project boundary vertices to image
    bv_proj = proj[boundary_verts]

    # Clamp to image bounds
    px_x = np.clip(bv_proj[:, 0].astype(int), 0, img_w - 1)
    px_y = np.clip(bv_proj[:, 1].astype(int), 0, img_h - 1)

    # Check which boundary vertices land inside the photo's object mask
    inside_mask = photo_mask[px_y, px_x]
    gap_verts = boundary_verts[inside_mask]
    return gap_verts.tolist()


# ---------------------------------------------------------------- camera fit


def _rotation(rvec: np.ndarray) -> np.ndarray:
    """Rotation matrix from an axis-angle vector."""
    angle = float(np.linalg.norm(rvec))
    if angle < 1e-12:
        return np.eye(3)
    k = rvec / angle
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)


def _simple_camera(params: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """An ordinary camera: square pixels, lens centred on the picture."""
    focal = params[0]
    K = np.array([[focal, 0, img_w / 2], [0, focal, img_h / 2], [0, 0, 1.0]])
    return K @ np.column_stack([_rotation(params[1:4]), params[4:7]])


def fit_camera(pts2d: np.ndarray, pts3d: np.ndarray, img_w: int, img_h: int) -> tuple[np.ndarray, float]:
    """Work out where the camera was from four or more matching spots.

    Returns the projection matrix and how far off the clicked spots land, in
    pixels (the typical miss). The camera is assumed to be an ordinary one
    (square pixels, lens centred), which leaves only seven numbers to find,
    so four spots are enough and clicking a few pixels out does not throw the
    answer far off. Several starting views are tried and the best kept.
    """
    from scipy.optimize import least_squares

    pts2d = np.asarray(pts2d, dtype=np.float64)
    pts3d = np.asarray(pts3d, dtype=np.float64)
    centre = pts3d.mean(axis=0)
    spread3 = float(np.linalg.norm(pts3d - centre, axis=1).mean()) or 1.0
    spread2 = float(np.linalg.norm(pts2d - pts2d.mean(axis=0), axis=1).mean()) or 1.0
    focal0 = float(max(img_w, img_h))
    depth0 = focal0 * spread3 / spread2

    def miss(params):
        proj = (_simple_camera(params, img_w, img_h) @ np.column_stack([pts3d, np.ones(len(pts3d))]).T).T
        depth = np.where(np.abs(proj[:, 2]) < 1e-9, 1e-9, proj[:, 2])
        out = (proj[:, :2] / depth[:, None] - pts2d).ravel()
        # A spot behind the camera is not a real answer.
        return np.concatenate([out, np.where(proj[:, 2] <= 0, 1e4, 0.0)])

    starts = []
    for axis in np.vstack([np.eye(3), -np.eye(3)]):
        for turn in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2):
            # A camera looking along ``axis`` at the middle of the spots.
            z = axis
            x = np.cross([0.0, 0.0, 1.0] if abs(z[2]) < 0.9 else [1.0, 0.0, 0.0], z)
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            R = _rotation(np.array([0, 0, turn])) @ np.vstack([x, y, z])
            angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
            if angle < 1e-9:
                rvec = np.zeros(3)
            elif abs(angle - np.pi) < 1e-6:
                w, vecs = np.linalg.eigh(R)
                rvec = vecs[:, np.argmax(w)] * angle
            else:
                rvec = angle / (2 * np.sin(angle)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
            t = -R @ centre + np.array([0, 0, depth0])
            starts.append(np.concatenate([[focal0], rvec, t]))

    best, best_cost = None, np.inf
    for start in starts:
        try:
            fit = least_squares(miss, start, method="lm", max_nfev=400)
        except Exception:  # noqa: BLE001 - a bad start is skipped, others follow
            continue
        if fit.cost < best_cost and fit.x[0] > 0:
            best, best_cost = fit.x, fit.cost
    if best is None:
        raise ValueError("Could not work out where the camera was.")
    P = _simple_camera(best, img_w, img_h)
    left = miss(best)[: 2 * len(pts2d)].reshape(-1, 2)
    return P, float(np.median(np.linalg.norm(left, axis=1)))
