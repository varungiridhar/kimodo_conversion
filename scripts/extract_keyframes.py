#!/usr/bin/env python
"""
Extract 3 critical keyframes from a kimodo-format NPZ (pickup-style motion) and
write a constraints.json + meta.json for a follow-up betweening run.

Critical frames:
  - f_start: an upright/standing frame early in the motion
  - f_pickup: the frame with the lowest pelvis height (deepest squat)
  - f_end: an upright/standing frame after the pickup
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R


def load_parents(skeleton_name):
    if skeleton_name == "smplx22":
        return [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
    if skeleton_name == "somaskel30":
        return [-1, 0, 1, 2, 3, 4, 5, 6, 6, 6, 3, 10, 11, 12, 13, 13, 3, 16, 17, 18, 19, 19, 0, 22, 23, 24, 0, 26, 27, 28]
    raise ValueError(skeleton_name)


def pick_critical_frames(root_y):
    T = len(root_y)
    f_pickup = int(np.argmin(root_y))
    upright_thresh = np.percentile(root_y, 85)
    upright_mask = root_y >= upright_thresh

    pre = np.where(upright_mask[: max(1, f_pickup - 5)])[0]
    f_start = int(pre[0]) if len(pre) else max(0, f_pickup - 50)

    post = np.where(upright_mask[f_pickup + 5 :])[0]
    f_end = int(f_pickup + 5 + post[-1]) if len(post) else min(T - 1, f_pickup + 50)

    return f_start, f_pickup, f_end


def build_constraints(npz_path, skeleton, frames):
    m = np.load(npz_path)
    J = m["posed_joints"]
    Rg = m["global_rot_mats"]
    parents = load_parents(skeleton)
    N = len(parents)

    local_rotvecs, root_positions, smooth_root_2d = [], [], []
    for f in frames:
        rvec = []
        for j in range(N):
            p = parents[j]
            Rl = Rg[f, j] if p < 0 else Rg[f, p].T @ Rg[f, j]
            rvec.append(R.from_matrix(Rl).as_rotvec().tolist())
        local_rotvecs.append(rvec)
        root_positions.append(J[f, 0].tolist())
        smooth_root_2d.append([float(J[f, 0, 0]), float(J[f, 0, 2])])

    return [
        {
            "type": "fullbody",
            "frame_indices": list(frames),
            "local_joints_rot": local_rotvecs,
            "root_positions": root_positions,
            "smooth_root_2d": smooth_root_2d,
        }
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_npz", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--skeleton", default="smplx22", choices=["smplx22", "somaskel30"])
    ap.add_argument("--text", required=True)
    ap.add_argument("--duration", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--diffusion_steps", type=int, default=100)
    args = ap.parse_args()

    m = np.load(args.input_npz)
    root_y = m["posed_joints"][:, 0, 1]
    frames = pick_critical_frames(root_y)
    print(f"Selected keyframes {frames} with root-Y:")
    for f in frames:
        print(f"  f{f}: Y={root_y[f]:.3f}")

    constraints = build_constraints(args.input_npz, args.skeleton, frames)

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "constraints.json").write_text(json.dumps(constraints, indent=2))

    meta = {
        "text": args.text,
        "duration": args.duration,
        "num_samples": 1,
        "seed": args.seed,
        "diffusion_steps": args.diffusion_steps,
        "cfg": {"enabled": True, "text_weight": 2.0, "constraint_weight": 2.0},
    }
    (outdir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {outdir}/constraints.json and meta.json")


if __name__ == "__main__":
    main()
