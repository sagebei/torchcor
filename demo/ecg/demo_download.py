"""
Download and prepare the heart-torso model used by demo_ecg.py
==============================================================

Data: KCL whole-torso computational models (Qian, Bishop et al., King's
College London; Zenodo 10.5281/zenodo.7253863, CC-BY-4.0).  Torso 3 is used:
of the five it gives the most typical healthy 12-lead ECG with these settings.
The mesh is in .pts/.elem/.lon format (um), with fibres in the
ventricles (tag 34 RV wall, 35 LV wall).

Steps (results written to ~/torchcor_data/input/ecg):
  1. download and unzip KCL_torso3
  2. cut the ventricles out of the torso mesh, keeping the torso node
     ordering, as LeadField requires                    -> ecg/heart/
  3. classify the heart surfaces (LV/RV endocardium, epicardium, base) and
     compute apico-basal and transmural coordinates     -> ecg/fields.npz
  4. tag a fast-conducting sub-endocardial layer (tag 36, a stand-in for the
     Purkinje network) in the heart mesh
  5. four Durrer-type early-activation sites            -> ecg/pacing/*.vtx
  6. place the 10 ECG electrodes (V1-V6 + Mason-Likar limb electrodes) on
     the skin from anatomical landmarks                 -> ecg/electrodes/lf_src.vtx

Run once from anywhere:  python demo/ecg/demo_download.py
"""
import time
import zipfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

DATA = Path.home() / "torchcor_data" / "input" / "ecg"
TORSO = "KCL_torso3"
ZENODO = f"https://zenodo.org/records/7253863/files/{TORSO}.zip?download=1"

TORSO_DIR = DATA / TORSO                 # full heart-torso mesh (.pts/.elem/.lon, um)
HEART_DIR = DATA / "heart"               # extracted ventricles
PACING_DIR = DATA / "pacing"
ELECTRODE_FILE = DATA / "electrodes" / "lf_src.vtx"
FIELDS_FILE = DATA / "fields.npz"

# Region tags of the KCL model (see KCL_TorsoComputationalModels_Info.pdf)
RV_WALL, LV_WALL, FAST_ENDO = 34, 35, 36  # 36 is created here (heart mesh only)
RV_BLOOD, LV_BLOOD, BONE = 24, 25, 3
BASE_TAGS = list(range(9, 24))           # great vessels, valves, atria


# ===========================================================================
# I/O helpers
# ===========================================================================
def download_torso():
    if (TORSO_DIR / f"{TORSO}.elem").exists():
        return
    DATA.mkdir(parents=True, exist_ok=True)
    zpath = DATA / f"{TORSO}.zip"
    part = zpath.with_suffix(".part")
    for attempt in range(1, 6):
        if zpath.exists() and zipfile.is_zipfile(zpath):
            break
        print(f"Downloading {TORSO} from Zenodo (attempt {attempt}) ...")
        try:
            with urllib.request.urlopen(ZENODO, timeout=60) as r, open(part, "wb") as f:
                size = int(r.headers.get("Content-Length", 0))
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if size and part.stat().st_size != size:        # connection dropped
                raise IOError(f"got {part.stat().st_size} of {size} bytes")
            part.replace(zpath)
        except Exception as err:
            print(f"  download failed: {err}")
            time.sleep(10)
    else:
        raise RuntimeError(f"Could not download {ZENODO}")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(DATA)
    zpath.unlink()


def read_carp(base):
    pts = pd.read_csv(f"{base}.pts", sep=r"\s+", skiprows=1, header=None,
                      dtype=np.float64).to_numpy()
    el = pd.read_csv(f"{base}.elem", sep=r"\s+", skiprows=1, header=None,
                     usecols=[1, 2, 3, 4, 5]).to_numpy()
    lon = pd.read_csv(f"{base}.lon", sep=r"\s+", skiprows=1, header=None,
                      dtype=np.float64).to_numpy()[:, :3]
    return pts, el[:, :4].astype(np.int64), el[:, 4].astype(np.int64), lon


def write_vtx(path, ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(f"{len(ids)}\nextra\n")
        np.savetxt(f, np.asarray(ids, dtype=np.int64), fmt="%d")


# ===========================================================================
# Mesh topology
# ===========================================================================
def face_adjacency(tets):
    """All tet faces with owner element and the pairs of coincident faces."""
    faces = np.concatenate([tets[:, [1, 2, 3]], tets[:, [0, 2, 3]],
                            tets[:, [0, 1, 3]], tets[:, [0, 1, 2]]])
    opposite = tets.T.reshape(-1)                 # node opposite each face
    owner = np.tile(np.arange(len(tets)), 4)
    s = np.sort(faces, axis=1)
    key = (s[:, 0] << 42) | (s[:, 1] << 21) | s[:, 2]
    order = np.argsort(key, kind="stable")
    same = key[order[1:]] == key[order[:-1]]
    first, second = order[:-1][same], order[1:][same]
    paired = np.zeros(len(faces), bool)
    paired[first] = paired[second] = True
    return faces, opposite, owner, first, second, paired


def outward_normals(faces, opposite, pts):
    p0, p1, p2 = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
    n = np.cross(p1 - p0, p2 - p0)
    n[np.einsum("ij,ij->i", n, pts[opposite] - p0) > 0] *= -1
    return n / np.linalg.norm(n, axis=1, keepdims=True)


# ===========================================================================
# Pre-processing
# ===========================================================================
def preprocess():
    t0 = time.time()
    print("Pre-processing the KCL heart-torso model ...")
    pts_um, tets, tags, lon = read_carp(TORSO_DIR / TORSO)
    pts = pts_um / 1000.0                                   # mm
    faces, opp, owner, first, second, paired = face_adjacency(tets)

    # ---------------- heart sub-mesh (torso node ordering) ----------------
    heart_el = np.isin(tags, [RV_WALL, LV_WALL])
    h2t = np.unique(tets[heart_el])                         # sorted, as LeadField
    t2h = np.full(len(pts), -1, np.int64)
    t2h[h2t] = np.arange(len(h2t))
    hx = pts[h2t]

    # ---------------- heart surfaces from neighbour tags ------------------
    is_heart = heart_el[owner]
    a, b = first, second
    mask = is_heart[a] ^ is_heart[b]
    hf = np.where(is_heart[a[mask]], a[mask], b[mask])      # heart-side face
    nb_tag = tags[owner[np.where(is_heart[a[mask]], b[mask], a[mask])]]
    surf = {
        "lv_endo": np.unique(faces[hf[nb_tag == LV_BLOOD]]),
        "rv_endo": np.unique(faces[hf[nb_tag == RV_BLOOD]]),
        "base": np.unique(faces[hf[np.isin(nb_tag, BASE_TAGS)]]),
        "epi": np.unique(faces[hf[~np.isin(nb_tag, BASE_TAGS + [LV_BLOOD, RV_BLOOD])]]),
    }
    surf = {k: t2h[v] for k, v in surf.items()}

    # ---------------- apico-basal coordinate ------------------------------
    base_c = hx[surf["base"]].mean(0)
    lv_nodes = np.unique(t2h[tets[tags == LV_WALL]])
    lv_epi = np.intersect1d(surf["epi"], lv_nodes)
    apex = hx[lv_epi[np.argmax(np.linalg.norm(hx[lv_epi] - base_c, axis=1))]]
    axis = (base_c - apex) / np.linalg.norm(base_c - apex)
    # distance ratio rather than a projection on the LV long axis, so that
    # the RV free wall (which bulges far "above" the LV base along that
    # axis) is graded by its distance to the valve rings
    d_apex = np.linalg.norm(hx - apex, axis=1)
    d_base = cKDTree(hx[surf["base"]]).query(hx)[0]
    ab = d_apex / (d_apex + d_base + 1e-9)                  # 0 apex, 1 base

    # ---------------- transmural coordinate -------------------------------
    endo = np.concatenate([surf["lv_endo"], surf["rv_endo"]])
    d_endo = cKDTree(hx[endo]).query(hx)[0]
    d_epi = cKDTree(hx[surf["epi"]]).query(hx)[0]
    tm = d_endo / (d_endo + d_epi + 1e-9)                   # 0 endo, 1 epi

    # ---------------- circumferential angle around the LV -----------------
    def perp(v):
        return v - np.outer(v @ axis, axis)
    lv_c, rv_c = hx[surf["lv_endo"]].mean(0), hx[surf["rv_endo"]].mean(0)
    e_sep = perp((rv_c - lv_c)[None])[0]
    e_sep /= np.linalg.norm(e_sep)
    e_ant = np.cross(axis, e_sep)
    if e_ant @ np.array([0, -1, 0]) < 0:                    # LPS: anterior = -y
        e_ant = -e_ant
    v = perp(hx - lv_c)
    theta = np.degrees(np.arctan2(v @ e_ant, v @ e_sep))    # 0 septum, +90 anterior

    # ---------------- heart mesh with fast endocardial layer --------------
    htets = t2h[tets[heart_el]]
    htags = tags[heart_el].copy()
    fast = (d_endo[htets].mean(1) < 1.0) & (ab[htets].mean(1) < 0.95)
    htags[fast] = FAST_ENDO

    HEART_DIR.mkdir(parents=True, exist_ok=True)
    with open(HEART_DIR / "heart.pts", "w") as f:
        f.write(f"{len(h2t)}\n")
        np.savetxt(f, pts_um[h2t], fmt="%.6f")
    with open(HEART_DIR / "heart.elem", "w") as f:
        f.write(f"{len(htets)}\n")
        np.savetxt(f, np.column_stack([htets, htags]), fmt="Tt %d %d %d %d %d")
    with open(HEART_DIR / "heart.lon", "w") as f:
        f.write("1\n")
        np.savetxt(f, lon[heart_el], fmt="%.6f")

    # ---------------- Durrer early-activation sites -----------------------
    lv_endo, rv_endo = surf["lv_endo"], surf["rv_endo"]
    d_lv = cKDTree(hx[lv_endo]).query(hx)[0]
    rv_sept = rv_endo[d_lv[rv_endo] < 15]
    rv_free = rv_endo[d_lv[rv_endo] > 25]

    def site(cands, ab_t, th_t=None):
        cost = np.abs(ab[cands] - ab_t) / 0.05
        if th_t is not None:
            dth = (theta[cands] - th_t + 180) % 360 - 180
            cost = cost + np.abs(dth) / 15
        c = hx[cands[np.argmin(cost)]]
        return np.where((np.linalg.norm(hx - c, axis=1) < 3.0) & (d_endo < 1.5))[0]

    # LV mid-septal + anterior paraseptal (high), RV septal + moderator band.
    # (Durrer's posterior paraseptal site is not used.)
    sites = {
        "LV_septal":    site(lv_endo, 0.55, 0),
        "LV_anterior":  site(lv_endo, 0.70, 60),
        "RV_septal":    site(rv_sept, 0.50),
        "RV_moderator": site(rv_free, 0.35),
    }
    for name, ids in sites.items():
        write_vtx(PACING_DIR / f"{name}.vtx", ids)

    # ---------------- electrodes on the skin ------------------------------
    bfaces = faces[~paired]
    bnorm = outward_normals(bfaces, opp[~paired], pts)
    side = np.abs(bnorm[:, 2]) < 0.7                        # drop the cut planes
    skin_n = np.zeros_like(pts)
    np.add.at(skin_n, bfaces[side].reshape(-1), np.repeat(bnorm[side], 3, 0))
    skin = np.unique(bfaces[side])
    sx = pts[skin]
    sn = skin_n[skin] / np.linalg.norm(skin_n[skin], axis=1, keepdims=True)

    z_v4 = apex[2] + 5.0                                    # 5th ICS ~ apex beat
    z_v12 = z_v4 + 20.0                                     # 4th ICS
    sl = np.abs(sx[:, 2] - z_v4) < 4
    x_mid = 0.5 * (sx[sl, 0].min() + sx[sl, 0].max())
    bone = pts[np.unique(tets[tags == BONE])]
    st = bone[(np.abs(bone[:, 0] - x_mid) < 40) & (np.abs(bone[:, 2] - z_v12) < 30)]
    x_mid = st[np.argsort(st[:, 1])[:200], 0].mean()        # sternum (most anterior bone)
    half_w = sx[sl, 0].max() - x_mid

    def front(x_t, z_t):                                    # anterior skin node
        c = np.where((np.abs(sx[:, 2] - z_t) < 4) & (sn[:, 1] < -0.3))[0]
        return skin[c[np.argmin(np.abs(sx[c, 0] - x_t))]]

    def lateral(z_t, phi_t):                                # by angle in a slice
        c = np.where(np.abs(sx[:, 2] - z_t) < 4)[0]
        yc = 0.5 * (sx[c, 1].min() + sx[c, 1].max())
        phi = np.degrees(np.arctan2(sx[c, 0] - x_mid, -(sx[c, 1] - yc)))
        return skin[c[np.argmin(np.abs(phi - phi_t))]], yc

    V1, V2 = front(x_mid - 25, z_v12), front(x_mid + 25, z_v12)
    V4 = front(x_mid + 0.55 * half_w, z_v4)
    V3 = front(0.5 * (pts[V2, 0] + pts[V4, 0]), 0.5 * (z_v12 + z_v4))
    V6, yc = lateral(z_v4, 90)
    phi4 = np.degrees(np.arctan2(pts[V4, 0] - x_mid, -(pts[V4, 1] - yc)))
    V5, _ = lateral(z_v4, 0.5 * (phi4 + 90))
    z_top, z_bot = sx[:, 2].max(), sx[:, 2].min()
    RA = front(x_mid - 0.70 * half_w, z_top - 35)
    LA = front(x_mid + 0.70 * half_w, z_top - 35)
    RL = front(x_mid - 0.60 * half_w, z_bot + 35)
    LL = front(x_mid + 0.60 * half_w, z_bot + 35)
    write_vtx(ELECTRODE_FILE, [V1, V2, V3, V4, V5, V6, RA, LA, RL, LL])

    # nodal coordinates used by demo_ecg.py for the ionic heterogeneity
    np.savez_compressed(FIELDS_FILE, ab=ab, tm=tm)
    print(f"  heart: {len(h2t):,} nodes, {len(htets):,} tets "
          f"({fast.sum():,} fast-endocardial) | done in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    download_torso()
    preprocess()
    print(f"Data ready in {DATA}")
