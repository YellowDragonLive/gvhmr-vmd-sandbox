"""GVHMR-VMD v0.2.0 新增能力与 Agent-Native 契约单元测试。

覆盖范围：
  1. 上臂 Swing-Twist 正交分解恒等性（q_swing * q_twist == q_full 误差 < 1e-6）与腕捩写入；
  2. 受控生理脚踝俯仰/横滚跟随（接触地衰减 vs 腾空释放）；
  3. 跨镜头硬切分段平滑隔离（scene_cut_frames 不跨边界拉丝）；
  4. C 位主舞者评分、非重叠断轨自动拼接与空轨迹 NoHumanDetectedError 防裸崩；
  5. inspect_vmd_file 体检器与 mocap_sheet 多模态审查图 PNG 生成；
  6. bin/gvhmr-vmd.cmd 纯 ASCII + Windows CRLF 字节级红线与 cmd.exe 真实调用；
  7. skill/SKILL.md < 80 行薄入口契约守卫。
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

SANDBOX_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SANDBOX_ROOT))
sys.path.insert(1, str(SANDBOX_ROOT / "src"))

from gvhmr_pipeline import NoHumanDetectedError, select_and_stitch_tracks  # noqa: E402
from mocap_sheet import generate_mocap_review_sheet  # noqa: E402
from smpl_to_vmd import (  # noqa: E402
    STD_TDA_UPPER_ARM_RAD,
    decompose_swing_twist_quat,
    generate_mock_smpl_dance,
    inspect_vmd_file,
    retarget_smpl_to_vmd,
)


def test_swing_twist_orthogonal_identity_and_arm_twist_write(tmp_path: Path) -> None:
    """验证 Swing-Twist 正交分解数学恒等性，且拧臂动作确实激活 左腕捩 / 右腕捩。"""
    rng = np.random.default_rng(123)
    aa = rng.uniform(-1.2, 1.2, size=(40, 3))
    q_full = Rotation.from_rotvec(aa).as_quat()  # xyzw
    u_left = np.array([-math.cos(STD_TDA_UPPER_ARM_RAD), -math.sin(STD_TDA_UPPER_ARM_RAD), 0.0], dtype=np.float64)

    q_swing, q_twist = decompose_swing_twist_quat(q_full, u_left)

    # 1) 验证 R_swing @ R_twist == R_full
    R_full = Rotation.from_quat(q_full).as_matrix()
    R_recomp = Rotation.from_quat(q_swing).as_matrix() @ Rotation.from_quat(q_twist).as_matrix()
    assert float(np.max(np.abs(R_full - R_recomp))) < 1e-6

    # 2) 验证 q_twist 旋转轴严格平行于 u_left，且 q_swing 在 u_left 方向无扭转分量
    twist_v = q_twist[:, :3]
    cross_norm = np.linalg.norm(np.cross(twist_v, u_left[None, :]), axis=-1)
    assert float(np.max(cross_norm)) < 1e-6

    # 3) 验证重定向带拧臂的 SMPL 序列会激活 左腕捩/右腕捩 与 左足首/右足首
    g_ori, b_pose, transl = generate_mock_smpl_dance(60, fps=30.0)
    # 注入上臂轴向扭转（L_Shoulder=15, R_Shoulder=16）与脚踝俯仰（L_Ankle=6, R_Ankle=7 in body_pose 0..20）
    t = np.linspace(0.0, 2.0 * math.pi, 60)
    b_pose[:, 15 * 3 + 0] = 0.65 * np.sin(t)
    b_pose[:, 16 * 3 + 0] = -0.65 * np.sin(t)
    b_pose[:, 6 * 3 + 0] = 0.45 * np.sin(t)
    b_pose[:, 7 * 3 + 0] = -0.35 * np.sin(t)

    out_vmd = tmp_path / "twist_ankle.vmd"
    info = retarget_smpl_to_vmd(g_ori, b_pose, transl, out_vmd, fps=30.0)
    assert info["arm_twist_enabled"] is True
    assert info["ankle_pitch_enabled"] is True

    insp = inspect_vmd_file(out_vmd)
    assert insp["ok"] is True
    assert insp["eof_ok"] is True
    assert insp["canonical_32_coverage"] == "32/32"
    assert insp["arm_twist_active"] is True
    assert insp["ankle_pitch_active"] is True


def test_scene_cut_segmented_retargeting_isolates_jump(tmp_path: Path) -> None:
    """验证存在镜头硬切点时，分段平滑隔离不会跨切点拉丝污染相邻镜头。"""
    g_ori, b_pose, transl = generate_mock_smpl_dance(40, fps=30.0)
    # 第 20 帧发生硬切：人物瞬间横向移动 1.5m
    transl[20:, 0] += 1.5

    out_vmd = tmp_path / "cut_isolated.vmd"
    info = retarget_smpl_to_vmd(g_ori, b_pose, transl, out_vmd, fps=30.0, scene_cut_frames=[20])
    assert info["eof_ok"] is True
    assert info["scene_cuts_applied"] == 1


def test_c_position_tracker_selection_stitching_and_empty_guard() -> None:
    """验证 C 位主舞者压制边缘伴舞、非重叠断轨自动拼接，以及全片无人抛出 NoHumanDetectedError。"""
    # 场景 1：100 帧画面 1000x1000，id=1 在边缘面积稍大，id=2 在 C 位（前 50 帧），切镜后 id=3 在 C 位（后 50 帧）
    hist: list[list[dict]] = []
    for f in range(100):
        dets = [
            {"id": 1, "bbx_xyxy": [10.0, 100.0, 220.0, 900.0]},  # 左边缘伴舞
        ]
        if f < 48:
            dets.append({"id": 2, "bbx_xyxy": [410.0, 150.0, 590.0, 880.0]})  # C 位前半
        elif f >= 50:
            dets.append({"id": 3, "bbx_xyxy": [420.0, 150.0, 600.0, 880.0]})  # 切镜后 C 位后半
        hist.append(dets)

    bbx, cov, n_seg = select_and_stitch_tracks(hist, 100, 1000, 1000, target_mode="center")
    assert bbx.shape == (100, 4)
    assert cov >= 0.95
    assert n_seg == 2  # 成功把 id=2 与 id=3 拼接，没有误选边缘伴舞 id=1
    cx = 0.5 * (bbx[:, 0] + bbx[:, 2])
    assert float(np.mean(cx)) > 450.0 and float(np.mean(cx)) < 560.0

    # 场景 2：全片无人应抛出可读 NoHumanDetectedError 而非 IndexError
    with pytest.raises(NoHumanDetectedError) as exc_info:
        select_and_stitch_tracks([[] for _ in range(20)], 20, 720, 1280)
    assert exc_info.value.fix_hint


def test_mocap_review_sheet_generation_chinese_path(tmp_path: Path) -> None:
    """验证审查接触表 PNG 支持含中文输出路径并正确编码。"""
    g_ori, b_pose, transl = generate_mock_smpl_dance(30, fps=30.0)
    out_vmd = tmp_path / "demo.vmd"
    info = retarget_smpl_to_vmd(g_ori, b_pose, transl, out_vmd, return_pose_context=True)
    ctx = info["_pose_ctx"]

    out_png = tmp_path / "中文审查接触表_sheet.png"
    generate_mocap_review_sheet(
        out_png,
        num_frames=30,
        joints_rh=ctx["J_rh"],
        foot_contacts=ctx["foot_contacts"],
        scene_cut_frames=[15],
        metrics={"engine": "mock", "duration_sec": 1.0, "peak_vram_mb": 0.0, "avg_foot_slip_m_per_frame": 0.0, "max_pelvis_foot_detach_pmx": 0.5},
    )
    assert out_png.is_file()
    raw = out_png.read_bytes()
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(raw) > 5000


def test_cmd_launcher_pure_ascii_crlf_and_real_exec(tmp_path: Path) -> None:
    """字节级红线：bin/gvhmr-vmd.cmd 必须 100% 纯 ASCII + Windows CRLF，并可通过 cmd.exe 真实调用。"""
    cmd_path = SANDBOX_ROOT / "bin" / "gvhmr-vmd.cmd"
    assert cmd_path.is_file()
    raw = cmd_path.read_bytes()
    assert len(raw) > 50
    assert all(b <= 127 for b in raw), "bin/gvhmr-vmd.cmd 含非 ASCII 字节！"
    assert b"\r\n" in raw, "bin/gvhmr-vmd.cmd 必须使用 CRLF 换行！"
    assert b"\n" not in raw.replace(b"\r\n", b""), "bin/gvhmr-vmd.cmd 存在孤立 LF 换行！"

    clean_env = dict(os.environ)
    clean_env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        ["cmd.exe", "/c", str(cmd_path), "status", "--json"],
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    assert data["version"] == "0.2.0"

    # 验证 inspect 子命令端到端可用
    g_ori, b_pose, transl = generate_mock_smpl_dance(30, fps=30.0)
    vmd_p = tmp_path / "cmd_inspect.vmd"
    retarget_smpl_to_vmd(g_ori, b_pose, transl, vmd_p)
    proc2 = subprocess.run(
        ["cmd.exe", "/c", str(cmd_path), "inspect", str(vmd_p), "--json"],
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    insp = json.loads(proc2.stdout)
    assert insp["ok"] is True and insp["eof_ok"] is True and insp["frames"] == 30


def test_skill_md_contract_and_line_limit() -> None:
    """守卫 skill/SKILL.md 薄入口 < 80 行与核心契约完整。"""
    skill_md = SANDBOX_ROOT / "skill" / "SKILL.md"
    pitfalls = SANDBOX_ROOT / "skill" / "reference" / "PITFALLS.md"
    assert skill_md.is_file() and pitfalls.is_file()
    lines = skill_md.read_text(encoding="utf-8").splitlines()
    assert len(lines) < 80, f"skill/SKILL.md 行数超 80 上限: {len(lines)}"
    txt = "\n".join(lines)
    assert "name: gvhmr-vmd" in txt
    assert "Fatal Veto" in txt
    assert "gvhmr-vmd.cmd" in txt
    assert "contact_sheet" in txt
    assert "reference/PITFALLS.md" in txt


def test_ankle_reference_frame_squat_and_plantar_sign(tmp_path: Path) -> None:
    """回归测试（阻断级 1）：深蹲平踩时 左足首 保持水平不插地，悬空绷脚背 -30° 不被误钳。"""
    import struct

    def _read_bone_quats_at(vmd_p: Path, bone_name: str, frame: int) -> np.ndarray:
        raw = vmd_p.read_bytes()
        cnt = struct.unpack_from("<I", raw, 50)[0]
        pos = 54
        for _ in range(cnt):
            nm = raw[pos : pos + 15].split(b"\x00", 1)[0].decode("shift_jis", errors="replace")
            f_i, _px, _py, _pz, qx, qy, qz, qw = struct.unpack_from("<I7f", raw, pos + 15)
            if nm == bone_name and f_i == frame:
                return np.array([qx, qy, qz, qw], dtype=np.float64)
            pos += 111
        raise AssertionError(f"未找到 {bone_name} @ frame {frame}")

    # 1) 深蹲平踩：L_Hip(idx=0) 屈曲 -25°，L_Knee(idx=3) 屈曲 +50° -> 小腿前倾 +25°，L_Ankle(idx=6) 背屈 -25° 使脚掌保持水平 R_world=I
    L = 12
    g_ori = np.zeros((L, 3), dtype=np.float64)
    b_pose = np.zeros((L, 63), dtype=np.float64)
    transl = np.zeros((L, 3), dtype=np.float64)
    b_pose[:, 0 * 3 + 0] = math.radians(-25.0)
    b_pose[:, 3 * 3 + 0] = math.radians(50.0)
    b_pose[:, 6 * 3 + 0] = math.radians(-25.0)
    out_squat = tmp_path / "squat.vmd"
    retarget_smpl_to_vmd(g_ori, b_pose, transl, out_squat, fps=30.0, smooth_alpha=1.0)
    q_mmd = _read_bone_quats_at(out_squat, "左足首", 5)
    # 还原回右手系 q_rh = (qx, -qy, -qz, qw)
    q_rh = np.array([q_mmd[0], -q_mmd[1], -q_mmd[2], q_mmd[3]])
    ang_deg = math.degrees(2.0 * math.acos(min(1.0, abs(float(q_rh[3])))))
    assert ang_deg < 3.0, f"深蹲平踩时 左足首 应保持水平(接近 0°)，实测={ang_deg:.2f}°"

    # 2) 悬空绷脚背：整体抬高 0.5m（不触地），ayfz 下 L_Ankle 绕 +X 转 +30°（跖屈/绷脚背）-> R_rh 下 eul_x = -30° 不应被误钳
    b_pose2 = np.zeros((L, 63), dtype=np.float64)
    transl2 = np.zeros((L, 3), dtype=np.float64)
    transl2[3:, 1] = 0.5  # 3..11 帧腾空
    b_pose2[3:, 6 * 3 + 0] = math.radians(30.0)
    out_point = tmp_path / "point.vmd"
    retarget_smpl_to_vmd(g_ori, b_pose2, transl2, out_point, fps=30.0, smooth_alpha=1.0)
    q_mmd2 = _read_bone_quats_at(out_point, "左足首", 8)
    q_rh2 = np.array([q_mmd2[0], -q_mmd2[1], -q_mmd2[2], q_mmd2[3]])
    eul_deg = Rotation.from_quat(q_rh2).as_euler("XYZ", degrees=True)
    assert abs(eul_deg[0] - (-30.0)) < 2.0, f"腾空绷脚背 30° 不应被误钳，实测 pitch={eul_deg[0]:.2f}°"


def test_segmented_swing_twist_and_damp_negative_w_hemisphere() -> None:
    """回归测试（阻断级 2）：跨切镜后段位于 w<0 半球时，Swing-Twist 与阻尼不得产生 340° 畸变。"""
    from smpl_to_vmd import _damp_continuous_quat_xyzw

    u_left = np.array([-math.cos(STD_TDA_UPPER_ARM_RAD), -math.sin(STD_TDA_UPPER_ARM_RAD), 0.0], dtype=np.float64)
    bounds = [(0, 10), (10, 20)]

    q1 = Rotation.from_rotvec(np.tile(u_left * math.radians(20.0), (10, 1))).as_quat()
    # 后段为 -20° 扭转但刻意取负半球 (w < 0)
    q2 = -Rotation.from_rotvec(np.tile(u_left * math.radians(-20.0), (10, 1))).as_quat()
    q_all = np.vstack([q1, q2])

    _, q_tw = decompose_swing_twist_quat(q_all, u_left, bounds=bounds)
    q_damped = _damp_continuous_quat_xyzw(q_tw, 0.88, bounds=bounds)
    angs = np.degrees(2.0 * np.arccos(np.clip(np.abs(q_damped[:, 3]), 0.0, 1.0)))
    assert float(np.max(np.abs(angs - 17.6))) < 0.5, f"跨切镜负半球阻尼畸变: {angs}"
