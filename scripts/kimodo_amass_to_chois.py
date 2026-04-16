"""
Convert a Kimodo AMASS-style NPZ into CHOIS raw pickle format (single sequence).

Schema (matches convert_parahome_to_chois.py):
    seq_name:       str
    trans:          (T, 3)    float32    SMPLX root translation (Z-up)
    root_orient:    (T, 3)    float32    SMPLX root orientation (axis-angle)
    pose_body:      (T, 63)   float64    SMPLX body pose (21 joints * 3)
    betas:          (1, 16)   float32    SMPLX shape
    gender:         np.array(str)
    rest_offsets:   (24, 3)   float32    T-pose parent-relative offsets
    trans2joint:    (3,)      float32    Offset from transl to pelvis joint in T-pose
    obj_trans:      (T, 3, 1) float32    Object center position
    obj_rot:        (T, 3, 3) float32    Object rotation matrix
    obj_scale:      (T,)      float32    Object scale (fixed to 1.0)
    obj_com_pos:    (T, 3)    float32    Object center of mass (== trans for uniform box)

Object trajectory is synthesised:
    * Pre-pickup: box sits on ground (z = box_half_height) at the ground location
      of the wrist midpoint at the pickup frame.
    * Post-pickup: box follows the midpoint between the two wrists (rigidly carried).

Usage:
    python kimodo_amass_to_chois.py \\
        --amass_npz   large/twohand_box/final_amass.npz \\
        --smplx_model /.../omomo_release/data/smpl_all_models \\
        --output      large/twohand_box/twohand_box_chois.p \\
        --seq_name    kimodo_twohand_box_0 \\
        --object_name largebox
"""
import argparse
import pickle
from pathlib import Path

import joblib
import numpy as np
import smplx
import torch


SMPLX_PARENTS_22 = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
LEFT_WRIST_IDX = 20
RIGHT_WRIST_IDX = 21


def compute_rest_offsets_and_trans2joint(smplx_model, betas_16):
    """Compute rest_offsets (24x3) and trans2joint (3,) from SMPLX T-pose (copied from ParaHome converter)."""
    with torch.no_grad():
        tpose = smplx_model(betas=betas_16)
    joints = tpose.joints[0].cpu().numpy()

    trans2joint = joints[0].astype(np.float32)

    rest_offsets = np.zeros((24, 3), dtype=np.float32)
    for i in range(1, 22):
        rest_offsets[i] = joints[i] - joints[SMPLX_PARENTS_22[i]]
    rest_offsets[22] = joints[28] - joints[20]   # L middle finger MCP - L wrist
    rest_offsets[23] = joints[43] - joints[21]   # R middle finger MCP - R wrist

    return rest_offsets, trans2joint


def run_smplx_forward(model, trans, root_orient, pose_body, betas_16):
    """Batched SMPLX forward kinematics → body joint world positions (T, 22, 3)."""
    T = trans.shape[0]
    with torch.no_grad():
        out = model(
            betas=betas_16.expand(T, -1),
            transl=torch.from_numpy(trans).float(),
            global_orient=torch.from_numpy(root_orient).float(),
            body_pose=torch.from_numpy(pose_body).float(),
        )
    return out.joints[:, :22].cpu().numpy()


def find_pickup_frame(wrist_l, wrist_r):
    """Frame where both wrists are low and close (true two-handed pickup)."""
    heights = np.maximum(wrist_l[:, 2], wrist_r[:, 2])
    dist = np.linalg.norm(wrist_l - wrist_r, axis=1)
    score = heights + 0.5 * dist
    return int(np.argmin(score))


def build_object_trajectory(joints_T, pickup_frame, box_halfsize=(0.2, 0.2, 0.15),
                            lift_frames=10):
    """Synthesise a box trajectory carried by the two wrists.

    Pre-pickup:  box stationary on ground, centred at wrist-midpoint xy at `pickup_frame`.
    Transition:  box linearly interpolates from ground to wrist-midpoint over `lift_frames`.
    Post-pickup: box tracks wrist midpoint (+ small offset so box sits between palms).
    """
    T = joints_T.shape[0]
    lw = joints_T[:, LEFT_WRIST_IDX]
    rw = joints_T[:, RIGHT_WRIST_IDX]
    mid = 0.5 * (lw + rw)

    half_h = box_halfsize[2]
    grounded_pos = np.array([mid[pickup_frame, 0], mid[pickup_frame, 1], half_h], dtype=np.float32)

    obj_trans = np.zeros((T, 3), dtype=np.float32)

    # pre-pickup: stationary on ground
    pre_end = max(0, pickup_frame - lift_frames // 2)
    obj_trans[:pre_end] = grounded_pos

    # post-pickup: attached to midpoint
    post_start = min(T, pickup_frame + lift_frames // 2)
    obj_trans[post_start:] = mid[post_start:]

    # transition: linear blend
    if post_start > pre_end:
        alphas = np.linspace(0.0, 1.0, post_start - pre_end, dtype=np.float32)[:, None]
        obj_trans[pre_end:post_start] = (1 - alphas) * grounded_pos + alphas * mid[pre_end:post_start]

    obj_rot = np.tile(np.eye(3, dtype=np.float32)[None], (T, 1, 1))
    obj_scale = np.ones((T,), dtype=np.float32)
    obj_com_pos = obj_trans.copy()  # uniform box: centroid == translation

    return obj_trans, obj_rot, obj_scale, obj_com_pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--amass_npz', required=True)
    ap.add_argument('--smplx_model', required=True,
                    help='Directory containing smplx/ subdir with SMPLX_{NEUTRAL,MALE,FEMALE}.npz')
    ap.add_argument('--output', required=True)
    ap.add_argument('--seq_name', default='kimodo_twohand_box_0')
    ap.add_argument('--object_name', default='largebox')
    ap.add_argument('--box_halfsize', type=float, nargs=3, default=[0.2, 0.2, 0.15],
                    help='Box half-extents (x, y, z) in metres')
    ap.add_argument('--lift_frames', type=int, default=10,
                    help='Transition duration around the pickup frame (frames)')
    args = ap.parse_args()

    amass = np.load(args.amass_npz, allow_pickle=True)
    trans = amass['trans'].astype(np.float32)              # (T, 3)
    root_orient = amass['root_orient'].astype(np.float32)  # (T, 3)
    pose_body = amass['pose_body'].astype(np.float32)      # (T, 63)

    betas_all = np.array(amass['betas']).reshape(-1)
    betas_16 = torch.from_numpy(betas_all[:16].astype(np.float32)).float().unsqueeze(0)  # (1, 16)
    gender = str(amass['gender'])

    T = trans.shape[0]
    print(f'Loaded {args.amass_npz}: T={T}, gender={gender}, betas_shape={betas_16.shape}')

    # SMPLX forward kinematics to recover joint world positions
    model = smplx.create(args.smplx_model, model_type='smplx',
                         gender=gender if gender in ('male', 'female') else 'neutral',
                         num_betas=16, use_pca=False, batch_size=T)
    joints_world = run_smplx_forward(model, trans, root_orient, pose_body, betas_16)

    # Also compute rest_offsets / trans2joint with a single-frame model
    tpose_model = smplx.create(args.smplx_model, model_type='smplx',
                               gender=gender if gender in ('male', 'female') else 'neutral',
                               num_betas=16)
    rest_offsets, trans2joint = compute_rest_offsets_and_trans2joint(tpose_model, betas_16)

    pickup_frame = find_pickup_frame(joints_world[:, LEFT_WRIST_IDX], joints_world[:, RIGHT_WRIST_IDX])
    print(f'Detected pickup frame: {pickup_frame}  '
          f'(LWrist_z={joints_world[pickup_frame, LEFT_WRIST_IDX, 2]:.2f}, '
          f'RWrist_z={joints_world[pickup_frame, RIGHT_WRIST_IDX, 2]:.2f})')

    obj_trans, obj_rot, obj_scale, obj_com_pos = build_object_trajectory(
        joints_world, pickup_frame,
        box_halfsize=tuple(args.box_halfsize),
        lift_frames=args.lift_frames,
    )

    entry = {
        'seq_name': args.seq_name,
        'betas': betas_16.numpy().astype(np.float32),            # (1, 16)
        'gender': np.array(gender),
        'trans2joint': trans2joint,                              # (3,)
        'rest_offsets': rest_offsets,                            # (24, 3)
        'trans': trans,                                          # (T, 3)
        'root_orient': root_orient,                              # (T, 3)
        'pose_body': pose_body.astype(np.float64),               # (T, 63)
        'obj_scale': obj_scale,                                  # (T,)
        'obj_trans': obj_trans[:, :, np.newaxis],                # (T, 3, 1)
        'obj_rot': obj_rot,                                      # (T, 3, 3)
        'obj_com_pos': obj_com_pos,                              # (T, 3)
    }
    data_dict = {0: entry}

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(data_dict, out_path)
    print(f'Wrote CHOIS pickle: {out_path}')
    print(f'  seq_name: {entry["seq_name"]}')
    print(f'  num_frames: {T}   object: {args.object_name}')
    print(f'  box_halfsize: {args.box_halfsize}   lift_frames: {args.lift_frames}')


if __name__ == '__main__':
    main()
