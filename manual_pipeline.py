import argparse
import pandas as pd
import numpy as np
import shutil
from pathlib import Path
import utm
import re
import cv2

from sfm.sfm import run_sfm
from alignment.align_world import run_umeyama_alignment
from refinement.refine_camera import robust_refine_camera


# ==========================================
# USER DEFINED GROUND TRUTH
# ==========================================

GT_LAT = 13.84682465
GT_LON = 100.5653152
GT_ALT = -5.409000397


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_dir", required=True)
    parser.add_argument("--csv_path", required=True)
    parser.add_argument("--output_dir", default="./manual_output")
    return parser.parse_args()


def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split('([0-9]+)', str(s))]


def normalize_name(name):
    return str(name).lower().replace(" ", "").replace("_", "").strip()


def main():

    args = parse_args()

    work_dir = Path(args.output_dir)
    img_dest = work_dir / "images"

    if work_dir.exists():
        shutil.rmtree(work_dir)

    work_dir.mkdir(parents=True)
    img_dest.mkdir()

    # ==========================================
    # READ CSV
    # ==========================================

    df = pd.read_csv(args.csv_path)
    df.columns = [c.strip() for c in df.columns]

    rename_map = {
        'E': 'lon',
        'N': 'lat',
        'H': 'h',
        'image_name': 'filename'
    }

    df.rename(columns=rename_map, inplace=True)

    df['lat'] = pd.to_numeric(df['lat'])
    df['lon'] = pd.to_numeric(df['lon'])
    df['h'] = pd.to_numeric(df['h'])

    df = df.dropna()

    df['filename'] = df['filename'].astype(str).str.strip()
    df['sort_key'] = df['filename'].apply(natural_sort_key)
    df = df.sort_values('sort_key').reset_index(drop=True)

    # ==========================================
    # COPY IMAGES
    # ==========================================

    src_dir = Path(args.img_dir)

    file_map = {}
    for f in src_dir.glob("*"):
        if f.suffix.lower() in ['.jpg', '.jpeg', '.png']:
            file_map[normalize_name(f.name)] = f

    valid_idx = []

    for i, fname in enumerate(df['filename']):
        key = normalize_name(fname)
        if key in file_map:
            shutil.copy(file_map[key], img_dest / file_map[key].name)
            valid_idx.append(i)

    df_use = df.iloc[valid_idx].reset_index(drop=True)

    # ==========================================
    # GPS → UTM
    # ==========================================

    raw_h = df_use['h'].values
    min_h = raw_h.min()

    h_offset = 0
    if min_h < 10:
        h_offset = abs(min_h) + 50
        print(f"🔧 Height offset applied: {h_offset:.2f} m")

    gps_xyz = []

    for _, row in df_use.iterrows():
        e, n, zn, zl = utm.from_latlon(row['lat'], row['lon'])
        gps_xyz.append([e, n, row['h'] + h_offset])

    gps_xyz = np.array(gps_xyz)

    # ==========================================
    # RUN SFM
    # ==========================================

    print("\n🚀 Running SfM")

    if not run_sfm(str(work_dir)):
        print("❌ SfM failed")
        return

    sfm_cam = np.load(work_dir / "sfm" / "camera_centers.npy")
    pts = np.load(work_dir / "sfm" / "points3d.npy")

    print(f"☁ Raw points: {pts.shape[0]}")

    # ==========================================
    # POINT CLOUD CLEANING (OUTLIER REMOVAL)
    # ==========================================

    center = pts.mean(axis=0)
    dist = np.linalg.norm(pts - center, axis=1)

    thr = np.percentile(dist, 95)
    pts_clean = pts[dist < thr]

    print(f"☁ Clean points: {pts_clean.shape[0]}")

    # ==========================================
    # ALIGNMENT
    # ==========================================

    n_align = min(len(sfm_cam), len(gps_xyz))

    s, R, t, rmse = run_umeyama_alignment(
        sfm_cam[:n_align],
        gps_xyz[:n_align]
    )

    print(f"✅ Alignment RMSE: {rmse:.3f} m")

    try:
        R_ref, t_ref = robust_refine_camera(
            s, R, t,
            sfm_cam[:n_align],
            gps_xyz[:n_align]
        )
    except:
        R_ref, t_ref = R, t

    # ==========================================
    # TRANSFORM POINT CLOUD → WORLD
    # ==========================================

    pts_sfm = np.zeros_like(pts_clean)

    pts_sfm[:, 0] = pts_clean[:, 0]
    pts_sfm[:, 1] = pts_clean[:, 2]
    pts_sfm[:, 2] = -pts_clean[:, 1]

    pts_world = (s * (R_ref @ pts_sfm.T)).T + t_ref

    np.save(work_dir / "points3d_clean_world.npy", pts_world)
    np.save(work_dir / "points3d_clean_sfm.npy", pts_clean)


    # ==========================================
    # TARGET EXTRACTION (ROBUST CENTROID)
    # ==========================================

    cloud_center = np.median(pts_world, axis=0)

    dist_w = np.linalg.norm(pts_world - cloud_center, axis=1)

    core_thr = np.percentile(dist_w, 80)   # keep dense core
    core_pts = pts_world[dist_w < core_thr]

    print(f"🎯 Core centroid points: {len(core_pts)}")

    pred_pt = np.median(core_pts, axis=0)

    print("🎯 Using POINT CLOUD CENTROID")

    # ==========================================
    # LAT LON CONVERSION
    # ==========================================

    ref_lat = float(df_use.iloc[0]['lat'])
    ref_lon = float(df_use.iloc[0]['lon'])

    _, _, zn, zl = utm.from_latlon(ref_lat, ref_lon)

    pred_lat, pred_lon = utm.to_latlon(
        pred_pt[0],
        pred_pt[1],
        zn,
        zl
    )

    pred_alt = pred_pt[2] - h_offset

    # ==========================================
    # ERROR EVALUATION
    # ==========================================

    gt_e, gt_n, _, _ = utm.from_latlon(GT_LAT, GT_LON)

    err_e = pred_pt[0] - gt_e
    err_n = pred_pt[1] - gt_n
    err_h = pred_alt - GT_ALT

    horizontal_error = np.sqrt(err_e**2 + err_n**2)
    vertical_error = abs(err_h)
    total_error = np.sqrt(horizontal_error**2 + err_h**2)

    # ==========================================
    # REPORT
    # ==========================================

    print("\n" + "=" * 50)

    print("🎯 PREDICTED POSITION (POINT CLOUD CENTROID)")
    print(f"LAT: {pred_lat:.8f}")
    print(f"LON: {pred_lon:.8f}")
    print(f"ALT: {pred_alt:.2f} m")

    print("\n📌 GROUND TRUTH")
    print(f"LAT: {GT_LAT:.8f}")
    print(f"LON: {GT_LON:.8f}")
    print(f"ALT: {GT_ALT:.2f} m")

    print("\n📊 ERRORS")
    print(f"Horizontal Error : {horizontal_error:.3f} m")
    print(f"Vertical Error   : {vertical_error:.3f} m")
    print(f"3D Error         : {total_error:.3f} m")

    print("=" * 50)


if __name__ == "__main__":
    main()
