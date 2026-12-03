"""SMPL/SMPL-X 24 关节 → MMD 32 标准骨骼（CANONICAL_DANCE_BONES）重定向与 VMD 写出器。

核心数学与工程保障：
  1. 正向运动学（FK）计算 24 关节世界坐标与世界旋转矩阵；
  2. 地面归零 + 绕 +Y 旋转 180°（使人物在 Three.js mirror=true 右手系下面朝 -Z、头顶 +Y、左侧 -X）；
  3. 足底接触检测与防滑步锁死（Foot Contact Lock + 4 帧余弦过渡）；
  4. T-Pose -> 标准 Tda A-Pose (35.44°) 静止绑骨正交基共轭变换：
       R_local_RH(b) = (R_world(p) @ Q_bind(p))^T @ (R_world(b) @ Q_bind(b))
  5. 契约 13 骨盆-双足水平跨距保护（中点距 < 4.5、单足跨距 <= 7.0 PMX 单位）；
  6. 严格对齐 pmxmodel/virtual_and_grant.js::applyBoneSample 的右手系 -> MMD 左手系逆变换写出 6 段 EOF 守恒 VMD 0002。
"""
from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

# 32 根标准舞蹈骨骼（与 vmd_studio_repo CANONICAL_DANCE_BONES 一致）
CANONICAL_DANCE_BONES = (
    "全ての親", "センター", "グルーブ", "腰", "下半身",
    "上半身", "上半身2", "首", "頭", "両目",
    "左肩", "左腕", "左腕捩", "左ひじ", "左手首",
    "右肩", "右腕", "右腕捩", "右ひじ", "右手首",
    "左足", "左ひざ", "左足首", "右足", "右ひざ", "右足首",
    "左足IK親", "右足IK親", "左足ＩＫ", "右足ＩＫ", "左つま先ＩＫ", "右つま先ＩＫ",
)

# SMPL 24 关节父节点表
SMPL_PARENTS = (
    -1,  # 0: Pelvis
    0,   # 1: L_Hip
    0,   # 2: R_Hip
    0,   # 3: Spine1
    1,   # 4: L_Knee
    2,   # 5: R_Knee
    3,   # 6: Spine2
    4,   # 7: L_Ankle
    5,   # 8: R_Ankle
    6,   # 9: Spine3
    7,   # 10: L_Foot
    8,   # 11: R_Foot
    9,   # 12: Neck
    9,   # 13: L_Collar
    9,   # 14: R_Collar
    12,  # 15: Head
    13,  # 16: L_Shoulder
    14,  # 17: R_Shoulder
    16,  # 18: L_Elbow
    17,  # 19: R_Elbow
    18,  # 20: L_Wrist
    19,  # 21: R_Wrist
    20,  # 22: L_Hand
    21,  # 23: R_Hand
)

# 中性标准 SMPL 24 关节静止模板坐标（米，ayfz 右手系：+X 左、+Y 上、+Z 前）
DEFAULT_SMPL_J_TEMPLATE = np.array([
    [ 0.000,  0.940,  0.000],  # 0 Pelvis
    [ 0.085,  0.860,  0.000],  # 1 L_Hip
    [-0.085,  0.860,  0.000],  # 2 R_Hip
    [ 0.000,  1.050, -0.015],  # 3 Spine1
    [ 0.095,  0.480,  0.010],  # 4 L_Knee
    [-0.095,  0.480,  0.010],  # 5 R_Knee
    [ 0.000,  1.180, -0.010],  # 6 Spine2
    [ 0.090,  0.085, -0.025],  # 7 L_Ankle
    [-0.090,  0.085, -0.025],  # 8 R_Ankle
    [ 0.000,  1.300, -0.020],  # 9 Spine3
    [ 0.105,  0.025,  0.105],  # 10 L_Foot
    [-0.105,  0.025,  0.105],  # 11 R_Foot
    [ 0.000,  1.470, -0.010],  # 12 Neck
    [ 0.085,  1.390, -0.020],  # 13 L_Collar
    [-0.085,  1.390, -0.020],  # 14 R_Collar
    [ 0.000,  1.560,  0.015],  # 15 Head
    [ 0.175,  1.400, -0.025],  # 16 L_Shoulder
    [-0.175,  1.400, -0.025],  # 17 R_Shoulder
    [ 0.435,  1.400, -0.030],  # 18 L_Elbow
    [-0.435,  1.400, -0.030],  # 19 R_Elbow
    [ 0.685,  1.400, -0.020],  # 20 L_Wrist
    [-0.685,  1.400, -0.020],  # 21 R_Wrist
    [ 0.770,  1.400, -0.020],  # 22 L_Hand
    [-0.770,  1.400, -0.020],  # 23 R_Hand
], dtype=np.float64)

# 标准 Tda A-Pose 上臂下垂角（与 virtual_and_grant.js STD_TDA_UPPER_ARM_RAD 一致）
STD_TDA_UPPER_ARM_RAD = math.radians(35.44)
MMD_STANDARD_LEG_LEN = 10.2  # 标准 Tda 腿长（PMX 单位）

VMD_HEADER_0002 = b"Vocaloid Motion Data 0002".ljust(30, b"\x00")


def _build_linear_interp64() -> bytes:
    """构造 MMD 标准线性 64 字节骨骼插值块。"""
    buf = bytearray(64)
    for axis in range(4):
        base = axis * 16
        buf[base + 0] = 20
        buf[base + 4] = 20
        buf[base + 8] = 107
        buf[base + 12] = 107
    return bytes(buf)


DEFAULT_INTERP_64 = _build_linear_interp64()


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_y_pi() -> np.ndarray:
    """绕 +Y 旋转 180°（行列式 +1，保持右手系手性不变）。"""
    return np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)


def _smpl_fk(
    global_orient: np.ndarray,
    body_pose: np.ndarray,
    transl: np.ndarray,
    j_template: np.ndarray = DEFAULT_SMPL_J_TEMPLATE,
) -> tuple[np.ndarray, np.ndarray]:
    """纯 NumPy SMPL 24 关节正向运动学，返回 (J_world (L,24,3), R_world (L,24,3,3))。"""
    L = global_orient.shape[0]
    pose_aa = np.zeros((L, 24, 3), dtype=np.float64)
    pose_aa[:, 0, :] = global_orient
    n_body = min(21, body_pose.shape[1] // 3)
    pose_aa[:, 1 : 1 + n_body, :] = body_pose[:, : n_body * 3].reshape(L, n_body, 3)

    # 批量轴角 -> 旋转矩阵
    R_local = Rotation.from_rotvec(pose_aa.reshape(-1, 3)).as_matrix().reshape(L, 24, 3, 3)

    # 父子局部静止偏移向量
    offsets = np.zeros((24, 3), dtype=np.float64)
    offsets[0] = j_template[0]
    for j in range(1, 24):
        offsets[j] = j_template[j] - j_template[SMPL_PARENTS[j]]

    R_world = np.zeros((L, 24, 3, 3), dtype=np.float64)
    J_world = np.zeros((L, 24, 3), dtype=np.float64)

    R_world[:, 0] = R_local[:, 0]
    J_world[:, 0] = transl + offsets[0][None, :]

    for j in range(1, 24):
        p = SMPL_PARENTS[j]
        R_world[:, j] = R_world[:, p] @ R_local[:, j]
        J_world[:, j] = J_world[:, p] + np.einsum("lij,j->li", R_world[:, p], offsets[j])

    return J_world, R_world


def _lock_foot_contacts(
    ankle_pos: np.ndarray,
    toe_pos: np.ndarray,
    fps: float = 30.0,
    vel_thresh: float = 0.085,
    height_quantile: float = 0.25,
    blend_frames: int = 4,
) -> tuple[np.ndarray, float]:
    """足底接触检测与防滑步锁死，返回 (锁死后脚踝位置 (L,3), 平均接触滑移米/帧)。"""
    L = ankle_pos.shape[0]
    if L < 5:
        return ankle_pos.copy(), 0.0

    # 计算帧间三维速度（米/秒）与脚底高度
    vel_a = np.linalg.norm(np.diff(ankle_pos, axis=0, prepend=ankle_pos[:1]), axis=-1) * fps
    vel_t = np.linalg.norm(np.diff(toe_pos, axis=0, prepend=toe_pos[:1]), axis=-1) * fps
    speed = 0.5 * (vel_a + vel_t)

    min_y = np.minimum(ankle_pos[:, 1], toe_pos[:, 1])
    h_thresh = float(np.quantile(min_y, height_quantile)) + 0.045
    contact = (speed < vel_thresh) & (min_y <= h_thresh)

    out = ankle_pos.copy()
    # 找出连续接触段并锁定 XZ 水平位置
    i = 0
    while i < L:
        if not contact[i]:
            i += 1
            continue
        j = i
        while j < L and contact[j]:
            j += 1
        if j - i >= 2:
            anchor_xz = np.median(ankle_pos[i:j, [0, 2]], axis=0)
            out[i:j, 0] = anchor_xz[0]
            out[i:j, 2] = anchor_xz[1]
            # 段前后 4 帧余弦平滑过渡避免瞬移
            b_pre = min(blend_frames, i)
            for k in range(1, b_pre + 1):
                w = 0.5 * (1.0 - math.cos(math.pi * (b_pre - k + 1) / (b_pre + 1)))
                out[i - k, [0, 2]] = (1.0 - w) * out[i - k, [0, 2]] + w * anchor_xz
            b_post = min(blend_frames, L - j)
            for k in range(b_post):
                w = 0.5 * (1.0 - math.cos(math.pi * (b_post - k) / (b_post + 1)))
                out[j + k, [0, 2]] = (1.0 - w) * out[j + k, [0, 2]] + w * anchor_xz
        i = j

    # 计算锁死后接触帧平均水平滑移
    if np.any(contact):
        xz_step = np.linalg.norm(np.diff(out[:, [0, 2]], axis=0, prepend=out[:1, [0, 2]]), axis=-1)
        slip = float(np.mean(xz_step[contact]))
    else:
        slip = 0.0
    return out, slip


def _smooth_series(arr: np.ndarray, alpha: float = 0.65) -> np.ndarray:
    """轻量零相位双向指数平滑（去单目动捕高频抖动，不引入相位延迟）。"""
    L = arr.shape[0]
    if L < 3 or alpha >= 0.999:
        return arr.copy()
    fwd = arr.copy()
    for t in range(1, L):
        fwd[t] = alpha * arr[t] + (1.0 - alpha) * fwd[t - 1]
    bwd = fwd.copy()
    for t in range(L - 2, -1, -1):
        bwd[t] = alpha * fwd[t] + (1.0 - alpha) * bwd[t + 1]
    return bwd


def _rotmat_to_continuous_quat_xyzw(mats: np.ndarray, smooth_alpha: float = 0.72) -> np.ndarray:
    """旋转矩阵序列 (L,3,3) -> 半球连续且轻量平滑的单位四元数 (L,4) [qx,qy,qz,qw]。"""
    q = Rotation.from_matrix(mats).as_quat()  # scipy 输出 [x, y, z, w]
    for t in range(1, len(q)):
        if float(np.dot(q[t], q[t - 1])) < 0.0:
            q[t] = -q[t]
    if len(q) >= 3 and smooth_alpha < 0.999:
        q = _smooth_series(q, alpha=smooth_alpha)
        norms = np.linalg.norm(q, axis=-1, keepdims=True)
        q = np.where(norms > 1e-8, q / np.maximum(norms, 1e-8), np.array([0.0, 0.0, 0.0, 1.0]))
    return q


def _rh_to_mmd_pos(pos_rh: np.ndarray) -> np.ndarray:
    """Three.js mirror=true 右手系位移 -> MMD 左手系 VMD 位移 (-x, y, z)。"""
    out = pos_rh.copy()
    out[..., 0] = -out[..., 0]
    return out


def _rh_to_mmd_quat(q_rh_xyzw: np.ndarray) -> np.ndarray:
    """Three.js mirror=true 右手系四元数 -> MMD 左手系 VMD 四元数 (qx, -qy, -qz, qw)。"""
    out = q_rh_xyzw.copy()
    out[..., 1] = -out[..., 1]
    out[..., 2] = -out[..., 2]
    return out


def verify_vmd_6section_eof_bytes(data: bytes) -> tuple[bool, dict[str, int]]:
    """校验 VMD 0002 二进制完整 6 段结构且末尾严格对齐 EOF。"""
    n = len(data)
    if n < 50 + 24 or not data.startswith(b"Vocaloid Motion Data 0002"):
        return False, {"bytes": n}
    pos = 50
    counts: dict[str, int] = {}
    for name, stride in (("bone", 111), ("morph", 23), ("camera", 61), ("light", 28), ("shadow", 9)):
        if pos + 4 > n:
            return False, counts
        cnt = struct.unpack_from("<I", data, pos)[0]
        pos += 4 + cnt * stride
        counts[name] = cnt
        if pos > n:
            return False, counts
    if pos + 4 > n:
        return False, counts
    show_ik_cnt = struct.unpack_from("<I", data, pos)[0]
    pos += 4
    for _ in range(show_ik_cnt):
        if pos + 9 > n:
            return False, counts
        ik_n = struct.unpack_from("<I", data, pos + 5)[0]
        pos += 9 + ik_n * 21
        if pos > n:
            return False, counts
    counts["show_ik"] = show_ik_cnt
    return pos == n, counts


def write_vmd_0002(
    bone_tracks: dict[str, np.ndarray],
    out_path: Path | str,
    *,
    model_name: str = "GVHMR_Mocap",
) -> dict[str, Any]:
    """将 {bone_name: (L, 7) [px,py,pz,qx,qy,qz,qw]} 写出为 6 段 EOF 守恒标准 VMD 0002。"""
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    chunks: list[bytes] = []
    total_records = 0
    for bone_name, arr in bone_tracks.items():
        if arr is None or len(arr) == 0:
            continue
        name_b = bone_name.encode("shift_jis", errors="replace")[:15].ljust(15, b"\x00")
        for f_idx in range(len(arr)):
            px, py, pz, qx, qy, qz, qw = [float(v) for v in arr[f_idx]]
            qnorm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
            if qnorm < 1e-8 or not math.isfinite(qnorm):
                qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
            else:
                qx, qy, qz, qw = qx / qnorm, qy / qnorm, qz / qnorm, qw / qnorm
            chunks.append(
                name_b
                + struct.pack("<I7f", f_idx, px, py, pz, qx, qy, qz, qw)
                + DEFAULT_INTERP_64
            )
            total_records += 1

    model_b = model_name.encode("shift_jis", errors="replace")[:20].ljust(20, b"\x00")
    payload = b"".join([
        VMD_HEADER_0002,
        model_b,
        struct.pack("<I", total_records),
        b"".join(chunks),
        struct.pack("<IIIII", 0, 0, 0, 0, 0),  # morph=0, cam=0, light=0, shadow=0, show_ik=0
    ])
    eof_ok, stats = verify_vmd_6section_eof_bytes(payload)
    if not eof_ok:
        raise ValueError(f"VMD 6 段 EOF 校验失败: {stats}")
    dst.write_bytes(payload)
    return {"path": str(dst), "bytes": len(payload), "eof_ok": True, **stats}


def retarget_smpl_to_vmd(
    global_orient: np.ndarray,
    body_pose: np.ndarray,
    transl: np.ndarray,
    out_vmd_path: Path | str,
    *,
    fps: float = 30.0,
    j_template: np.ndarray | None = None,
    mmd_leg_len: float = MMD_STANDARD_LEG_LEN,
    smooth_alpha: float = 0.72,
    model_name: str = "GVHMR_Mocap",
) -> dict[str, Any]:
    """将 GVHMR 输出的 SMPL 全局参数重定向为标准 32 骨 MMD VMD，并返回量化体检报告。"""
    jt = DEFAULT_SMPL_J_TEMPLATE if j_template is None else np.asarray(j_template, dtype=np.float64)
    L = int(global_orient.shape[0])
    if L < 1:
        raise ValueError("SMPL 序列帧数必须 >= 1")

    # 1. FK 得到 ayfz 世界关节与世界旋转矩阵
    J_ay, R_ay = _smpl_fk(
        np.asarray(global_orient, dtype=np.float64),
        np.asarray(body_pose, dtype=np.float64),
        np.asarray(transl, dtype=np.float64),
        j_template=jt,
    )

    # 2. 对齐原点（第 0 帧骨盆 XZ 归零、全序列最低脚底归零）并绕 +Y 转 180° 面向 -Z
    pelvis0_xz = np.array([J_ay[0, 0, 0], 0.0, J_ay[0, 0, 2]], dtype=np.float64)
    foot_min_y = float(np.min(J_ay[:, [7, 8, 10, 11], 1]))
    J_centered = J_ay - pelvis0_xz[None, None, :]
    J_centered[:, :, 1] -= foot_min_y

    R_flip = _rot_y_pi()
    J_rh = np.einsum("ij,lkj->lki", R_flip, J_centered)
    # 旋转相似变换：R_rh = R_flip @ R_ay @ R_flip^T 保持局部坐标系右手法则且人物面向 -Z
    R_rh = np.einsum("ij,lkjm,mn->lkin", R_flip, R_ay, R_flip.T)

    # 3. 足底接触防滑步锁死
    l_ankle_locked, l_slip = _lock_foot_contacts(J_rh[:, 7], J_rh[:, 10], fps=fps)
    r_ankle_locked, r_slip = _lock_foot_contacts(J_rh[:, 8], J_rh[:, 11], fps=fps)

    # 4. 米制 -> PMX 单位比例缩放（按真实腿长比）
    smpl_leg_len = float(
        0.5 * (
            np.linalg.norm(jt[4] - jt[1]) + np.linalg.norm(jt[7] - jt[4])
            + np.linalg.norm(jt[5] - jt[2]) + np.linalg.norm(jt[8] - jt[5])
        )
    )
    scale = float(mmd_leg_len) / max(smpl_leg_len, 0.3)

    # 静止参考高度（米 -> PMX）
    rest_pelvis_rh = R_flip @ (jt[0] - np.array([jt[0, 0], min(jt[7, 1], jt[10, 1]), jt[0, 2]]))
    rest_l_ankle_rh = R_flip @ (jt[7] - np.array([jt[0, 0], min(jt[7, 1], jt[10, 1]), jt[0, 2]]))
    rest_r_ankle_rh = R_flip @ (jt[8] - np.array([jt[0, 0], min(jt[8, 1], jt[11, 1]), jt[0, 2]]))

    center_pos_rh = _smooth_series((J_rh[:, 0] - rest_pelvis_rh[None, :]) * scale, alpha=smooth_alpha)
    l_ik_pos_rh = _smooth_series((l_ankle_locked - rest_l_ankle_rh[None, :]) * scale, alpha=smooth_alpha)
    r_ik_pos_rh = _smooth_series((r_ankle_locked - rest_r_ankle_rh[None, :]) * scale, alpha=smooth_alpha)

    # 5. 契约 13 骨盆-双足水平跨距保护（消除单目极端畸变导致的 18s 塌地）
    # 脚底绝对高度不低于 0
    l_ik_pos_rh[:, 1] = np.maximum(l_ik_pos_rh[:, 1], 0.0)
    r_ik_pos_rh[:, 1] = np.maximum(r_ik_pos_rh[:, 1], 0.0)
    max_single_reach = 7.0
    max_mid_detach = 4.2
    clamped_frames = 0
    for f in range(L):
        c_xz = center_pos_rh[f, [0, 2]]
        # 限制单足相对骨盆水平距离 <= 7.0
        for ik_arr in (l_ik_pos_rh, r_ik_pos_rh):
            diff = ik_arr[f, [0, 2]] - c_xz
            dist = float(np.linalg.norm(diff))
            if dist > max_single_reach:
                ik_arr[f, [0, 2]] = c_xz + diff * (max_single_reach / dist)
                clamped_frames += 1
        # 限制双足中点相对骨盆水平距离 <= 4.2
        mid_xz = 0.5 * (l_ik_pos_rh[f, [0, 2]] + r_ik_pos_rh[f, [0, 2]])
        mdiff = mid_xz - c_xz
        mdist = float(np.linalg.norm(mdiff))
        if mdist > max_mid_detach:
            pull = mdiff * ((mdist - max_mid_detach) / mdist)
            center_pos_rh[f, [0, 2]] += pull

    # 6. T-Pose -> Tda A-Pose (35.44°) 正交基共轭旋转映射
    # 在右手系 mirror=true 下，人物左侧为 -X，左上臂从 -X 向下垂 35.44° = 绕 +Z 轴转 +35.44°；
    # 人物右侧为 +X，右上臂从 +X 向下垂 35.44° = 绕 +Z 轴转 -35.44°。
    I3 = np.eye(3, dtype=np.float64)
    Q_L_ARM = _rot_z(+STD_TDA_UPPER_ARM_RAD)
    Q_R_ARM = _rot_z(-STD_TDA_UPPER_ARM_RAD)

    bind_map: dict[int, np.ndarray] = {j: I3 for j in range(24)}
    for j in (16, 18, 20):  # 左肩下臂链
        bind_map[j] = Q_L_ARM
    for j in (17, 19, 21):  # 右肩下臂链
        bind_map[j] = Q_R_ARM

    def _rel_rot(parent_idx: int | None, child_idx: int) -> np.ndarray:
        Qc_inv = bind_map[child_idx].T
        if parent_idx is None:
            return np.einsum("lij,jk->lik", R_rh[:, child_idx], Qc_inv)
        Qp_inv = bind_map[parent_idx].T
        Rp_eff = np.einsum("lij,jk->lik", R_rh[:, parent_idx], Qp_inv)
        Rc_eff = np.einsum("lij,jk->lik", R_rh[:, child_idx], Qc_inv)
        return np.einsum("lji,ljk->lik", Rp_eff, Rc_eff)

    # 组装 32 根标准骨骼轨道（先全部初始化为单位轨）
    ident = np.zeros((L, 7), dtype=np.float64)
    ident[:, 6] = 1.0
    tracks: dict[str, np.ndarray] = {b: ident.copy() for b in CANONICAL_DANCE_BONES}

    # 根位移与双足 IK 位移
    tracks["センター"][:, :3] = _rh_to_mmd_pos(center_pos_rh)
    tracks["左足ＩＫ"][:, :3] = _rh_to_mmd_pos(l_ik_pos_rh)
    tracks["右足ＩＫ"][:, :3] = _rh_to_mmd_pos(r_ik_pos_rh)

    # 提取左右足水平朝向 Yaw 写入 左/右足ＩＫ 旋转（防止人物转身 180° 时脚尖原地反拧）
    for ik_name, ankle_idx in (("左足ＩＫ", 7), ("右足ＩＫ", 8)):
        fwd_rh = R_rh[:, ankle_idx, :, 2]  # 局部 +Z 轴在世界空间的方向
        yaw = np.arctan2(fwd_rh[:, 0], fwd_rh[:, 2])
        c_y = np.cos(0.5 * yaw)
        s_y = np.sin(0.5 * yaw)
        q_yaw_rh = np.stack([np.zeros(L), s_y, np.zeros(L), c_y], axis=-1)
        for t in range(1, L):
            if float(np.dot(q_yaw_rh[t], q_yaw_rh[t - 1])) < 0.0:
                q_yaw_rh[t] = -q_yaw_rh[t]
        tracks[ik_name][:, 3:7] = _rh_to_mmd_quat(q_yaw_rh)

    # 躯干与四肢旋转（注意 MMD 标准骨架中 上半身 的父骨为 腰 而非 下半身，必须承接世界旋转）
    rot_specs: list[tuple[str, int | None, int]] = [
        ("下半身", None, 0),
        ("上半身", None, 6),    # 上半身父骨为 腰(单位阵)，直接承接 Spine2 世界旋转防转身断腰
        ("上半身2", 6, 9),      # Spine3 -> 上半身2
        ("首", 9, 12),
        ("頭", 12, 15),
        ("左肩", 9, 13),
        ("左腕", 13, 16),
        ("左ひじ", 16, 18),
        ("左手首", 18, 20),
        ("右肩", 9, 14),
        ("右腕", 14, 17),
        ("右ひじ", 17, 19),
        ("右手首", 19, 21),
        ("左足", 0, 1),
        ("左ひざ", 1, 4),
        ("右足", 0, 2),
        ("右ひざ", 2, 5),
    ]
    for bone_name, p_idx, c_idx in rot_specs:
        R_loc = _rel_rot(p_idx, c_idx)
        q_rh = _rotmat_to_continuous_quat_xyzw(R_loc, smooth_alpha=smooth_alpha)
        tracks[bone_name][:, 3:7] = _rh_to_mmd_quat(q_rh)

    # 脚踝 IK 旋转保持水平柔和（由 IK 链解算位置，踝角交由 pmxmodel 生理钳制兜底）
    write_info = write_vmd_0002(tracks, out_vmd_path, model_name=model_name)

    # 统计契约 13 核心指标：骨盆与双足中点水平最大距离
    c_xz_all = tracks["センター"][:, [0, 2]]
    mid_xz_all = 0.5 * (tracks["左足ＩＫ"][:, [0, 2]] + tracks["右足ＩＫ"][:, [0, 2]])
    max_pelvis_foot_detach = float(np.max(np.linalg.norm(mid_xz_all - c_xz_all, axis=-1)))

    return {
        **write_info,
        "frames": L,
        "duration_sec": round(L / fps, 3),
        "scale_pmx_per_meter": round(scale, 4),
        "avg_foot_slip_m_per_frame": round(0.5 * (l_slip + r_slip), 5),
        "max_pelvis_foot_detach_pmx": round(max_pelvis_foot_detach, 4),
        "clamped_ik_frames": clamped_frames,
    }


def generate_mock_smpl_dance(n_frames: int, fps: float = 30.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """生成物理合规的合成 SMPL 律动舞蹈参数（专供 --mock 模式与离线测试）。"""
    t = np.arange(n_frames, dtype=np.float64) / max(fps, 1.0)
    beat = 2.0 * math.pi * 2.0 * t  # 120 BPM

    global_orient = np.zeros((n_frames, 3), dtype=np.float64)
    global_orient[:, 1] = 0.18 * np.sin(0.5 * beat)  # 柔和转身

    body_pose = np.zeros((n_frames, 63), dtype=np.float64)
    # 躯干律动（Spine1=idx 2, Spine2=idx 5, Spine3=idx 8 in body_pose 0..20）
    body_pose[:, 2 * 3 + 2] = 0.08 * np.sin(beat)
    body_pose[:, 5 * 3 + 0] = 0.06 * np.sin(2.0 * beat)
    # 手臂自然下垂并随节拍挥舞（L_Shoulder=15, R_Shoulder=16, L_Elbow=17, R_Elbow=18）
    body_pose[:, 15 * 3 + 2] = -0.55 + 0.35 * np.sin(beat)
    body_pose[:, 16 * 3 + 2] = +0.55 - 0.35 * np.sin(beat)
    body_pose[:, 17 * 3 + 1] = -0.35 - 0.20 * np.cos(beat)
    body_pose[:, 18 * 3 + 1] = +0.35 + 0.20 * np.cos(beat)
    # 轻微屈膝律动（L_Hip=0, R_Hip=1, L_Knee=3, R_Knee=4）
    knee = 0.12 * (0.5 - 0.5 * np.cos(2.0 * beat))
    body_pose[:, 0 * 3 + 0] = -0.5 * knee
    body_pose[:, 1 * 3 + 0] = -0.5 * knee
    body_pose[:, 3 * 3 + 0] = knee
    body_pose[:, 4 * 3 + 0] = knee

    transl = np.zeros((n_frames, 3), dtype=np.float64)
    transl[:, 0] = 0.08 * np.sin(0.5 * beat)
    transl[:, 1] = -0.03 * (0.5 - 0.5 * np.cos(2.0 * beat))
    return global_orient, body_pose, transl
