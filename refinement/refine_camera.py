import numpy as np

def robust_refine_camera(s, R, t, cam_sfm, cam_gps):

    # transform cameras
    cam_aligned = (s * (R @ cam_sfm.T)).T + t

    residual = np.linalg.norm(cam_aligned - cam_gps, axis=1)

    # robust threshold
    med = np.median(residual)
    mad = np.median(np.abs(residual - med))

    thresh = med + 2.5 * mad

    mask = residual < thresh

    print("Refinement keep:", np.sum(mask), "/", len(mask))

    X = cam_sfm[mask]
    Y = cam_gps[mask]

    # recompute R,t only (fix scale)
    muX = X.mean(0)
    muY = Y.mean(0)

    Xc = X - muX
    Yc = Y - muY

    H = Yc.T @ Xc

    U, _, Vt = np.linalg.svd(H)

    R_new = U @ Vt

    if np.linalg.det(R_new) < 0:
        Vt[-1] *= -1
        R_new = U @ Vt

    t_new = muY - s * R_new @ muX

    return R_new, t_new