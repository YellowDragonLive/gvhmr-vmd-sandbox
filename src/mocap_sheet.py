"""多模态动捕视觉审查接触表生成器（零重型 GUI 依赖，仅使用 cv2 + numpy）。

为 Agent 与人类提供一眼自检的动捕诊断接触表 PNG：
  - 顶栏：关键体检指标（帧数、时长、峰值显存 VRAM、足底滑移 SLIP、契约 13 跨距 DETACH、切镜数 CUTS）；
  - 上排（5 帧）：原片关键帧叠加主舞者追踪框（绿）与 ViTPose 17 点 2D 彩色骨架连线；
  - 下排（5 帧）：同帧重定向后的 3D 骨架正视投影（左肢冰青、右肢暖橙、躯干纯白 + 地面 y=0 基准线）；
  - 底栏：全片左/右足底接触锁死状态条与镜头硬切红线标记。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

# COCO-17 骨骼连线（用于上排 2D 关键点叠加）
_COCO17_EDGES: tuple[tuple[int, int, tuple[int, int, int]], ...] = (
    (5, 6, (240, 240, 240)),
    (5, 11, (220, 220, 220)),
    (6, 12, (220, 220, 220)),
    (11, 12, (240, 240, 240)),
    (5, 7, (255, 220, 90)),   # L arm (cyan-ish in BGR -> (255,220,90))
    (7, 9, (255, 220, 90)),
    (11, 13, (255, 220, 90)),
    (13, 15, (255, 220, 90)),
    (6, 8, (90, 175, 255)),   # R arm (warm orange in BGR)
    (8, 10, (90, 175, 255)),
    (12, 14, (90, 175, 255)),
    (14, 16, (90, 175, 255)),
    (0, 5, (220, 220, 220)),
    (0, 6, (220, 220, 220)),
)

# SMPL-24 骨架连线（下排 3D 重定向正视图）
_SMPL24_EDGES: tuple[tuple[int, int, tuple[int, int, int]], ...] = (
    (0, 3, (245, 245, 245)),
    (3, 6, (245, 245, 245)),
    (6, 9, (245, 245, 245)),
    (9, 12, (245, 245, 245)),
    (12, 15, (245, 245, 245)),
    (0, 1, (255, 220, 80)),
    (1, 4, (255, 220, 80)),
    (4, 7, (255, 220, 80)),
    (7, 10, (255, 220, 80)),
    (9, 13, (255, 220, 80)),
    (13, 16, (255, 220, 80)),
    (16, 18, (255, 220, 80)),
    (18, 20, (255, 220, 80)),
    (0, 2, (80, 170, 255)),
    (2, 5, (80, 170, 255)),
    (5, 8, (80, 170, 255)),
    (8, 11, (80, 170, 255)),
    (9, 14, (80, 170, 255)),
    (14, 17, (80, 170, 255)),
    (17, 19, (80, 170, 255)),
    (19, 21, (80, 170, 255)),
)


def _sample_indices(num_frames: int, k: int = 5) -> list[int]:
    if num_frames <= 1:
        return [0] * k
    start = min(num_frames - 1, max(0, int(round(num_frames * 0.06))))
    end = max(start, int(round((num_frames - 1) * 0.94)))
    return [int(round(v)) for v in np.linspace(start, end, k)]


def _read_video_frames_at(video_path: Path | None, indices: Sequence[int]) -> dict[int, np.ndarray]:
    if video_path is None or not Path(video_path).is_file():
        return {}
    out: dict[int, np.ndarray] = {}
    target_set = set(int(i) for i in indices)
    max_idx = max(target_set) if target_set else 0
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}
    cur = 0
    try:
        while cur <= max_idx:
            ok, frame = cap.read()
            if not ok:
                break
            if cur in target_set:
                out[cur] = frame
            cur += 1
    finally:
        cap.release()
    return out


def _fit_letterbox(img: np.ndarray, tw: int, th: int) -> tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    scale = min(tw / max(w, 1), th / max(h, 1))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((th, tw, 3), (20, 24, 32), dtype=np.uint8)
    ox = (tw - nw) // 2
    oy = (th - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas, scale, ox, oy


def _render_2d_panel(
    frame_bgr: np.ndarray | None,
    f_idx: int,
    bbx_xyxy: np.ndarray | None,
    kp2d: np.ndarray | None,
    pw: int,
    ph: int,
) -> np.ndarray:
    if frame_bgr is None:
        panel = np.full((ph, pw, 3), (22, 26, 36), dtype=np.uint8)
        cv2.putText(panel, f"FRAME #{f_idx} (NO VIDEO)", (14, ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 175, 195), 1, cv2.LINE_AA)
        return panel

    panel, sc, ox, oy = _fit_letterbox(frame_bgr, pw, ph)
    if bbx_xyxy is not None and f_idx < len(bbx_xyxy):
        x1, y1, x2, y2 = bbx_xyxy[f_idx]
        p1 = (int(round(x1 * sc + ox)), int(round(y1 * sc + oy)))
        p2 = (int(round(x2 * sc + ox)), int(round(y2 * sc + oy)))
        cv2.rectangle(panel, p1, p2, (90, 235, 130), 2)

    if kp2d is not None and f_idx < len(kp2d):
        pts = kp2d[f_idx]  # (17, 3) [x, y, conf]
        for a, b, col in _COCO17_EDGES:
            if a < len(pts) and b < len(pts) and pts[a, 2] > 0.25 and pts[b, 2] > 0.25:
                pa = (int(round(pts[a, 0] * sc + ox)), int(round(pts[a, 1] * sc + oy)))
                pb = (int(round(pts[b, 0] * sc + ox)), int(round(pts[b, 1] * sc + oy)))
                cv2.line(panel, pa, pb, col, 2, cv2.LINE_AA)
        for j in range(min(17, len(pts))):
            if pts[j, 2] > 0.25:
                pj = (int(round(pts[j, 0] * sc + ox)), int(round(pts[j, 1] * sc + oy)))
                cv2.circle(panel, pj, 3, (255, 255, 255), -1, cv2.LINE_AA)

    cv2.rectangle(panel, (0, 0), (112, 22), (16, 20, 28), -1)
    cv2.putText(panel, f"F#{f_idx} ({f_idx/30.0:.2f}s)", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 240, 250), 1, cv2.LINE_AA)
    return panel


def _render_3d_panel(
    joints_rh: np.ndarray | None,
    f_idx: int,
    pw: int,
    ph: int,
) -> np.ndarray:
    """在深色网格底板上渲染同帧重定向后 3D 骨架正视投影（右手系：-X 左、+Y 上、-Z 正面）。"""
    panel = np.full((ph, pw, 3), (18, 22, 30), dtype=np.uint8)
    ground_y_px = int(ph * 0.88)
    cv2.line(panel, (12, ground_y_px), (pw - 12, ground_y_px), (70, 95, 110), 1)
    cv2.putText(panel, "Y=0", (pw - 38, ground_y_px - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (100, 130, 145), 1, cv2.LINE_AA)

    if joints_rh is None or f_idx >= len(joints_rh):
        cv2.putText(panel, "NO 3D JOINTS", (24, ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 150, 170), 1, cv2.LINE_AA)
        return panel

    j = joints_rh[f_idx]  # (24, 3) meters, centered around pelvis xz
    pelvis_x = float(j[0, 0])
    # 画面正视：屏幕右方向 = -X（因 Three.js mirror=true 人物面向 -Z，左臂在 -X）
    scale_px = ph * 0.42
    cx = pw // 2

    def _proj(pt: np.ndarray) -> tuple[int, int]:
        u = int(round(cx - (float(pt[0]) - pelvis_x) * scale_px))
        v = int(round(ground_y_px - float(pt[1]) * scale_px))
        return max(4, min(pw - 5, u)), max(4, min(ph - 5, v))

    for a, b, col in _SMPL24_EDGES:
        if a < len(j) and b < len(j):
            cv2.line(panel, _proj(j[a]), _proj(j[b]), col, 2, cv2.LINE_AA)
    for k in range(min(22, len(j))):
        cv2.circle(panel, _proj(j[k]), 3, (245, 248, 255), -1, cv2.LINE_AA)

    # 朝向指示（骨盆面对方向：用双髋叉乘或肩线估算面向是否朝前）
    l_sh, r_sh = j[16], j[17]
    facing_txt = "FRONT" if float(l_sh[0] - r_sh[0]) < 0.0 else "BACK"
    col_f = (110, 240, 160) if facing_txt == "FRONT" else (100, 140, 255)
    cv2.putText(panel, f"3D {facing_txt}", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col_f, 1, cv2.LINE_AA)
    return panel


def generate_mocap_review_sheet(
    out_png: Path | str,
    *,
    num_frames: int,
    video_path: Path | str | None = None,
    bbx_xyxy: np.ndarray | None = None,
    kp2d: np.ndarray | None = None,
    joints_rh: np.ndarray | None = None,
    foot_contacts: tuple[np.ndarray, np.ndarray] | None = None,
    scene_cut_frames: Sequence[int] | None = None,
    metrics: dict[str, Any] | None = None,
) -> Path:
    """生成 5 帧双排（上排原片+2D追踪，下排3D骨架正视）+ 底部接触条的多模态审查接触表 PNG。"""
    n_cols = 5
    pw, ph_top, ph_bot = 240, 320, 240
    header_h = 54
    footer_h = 46
    pad = 4
    total_w = n_cols * pw + (n_cols + 1) * pad
    total_h = header_h + ph_top + ph_bot + footer_h + 4 * pad

    canvas = np.full((total_h, total_w, 3), (12, 15, 22), dtype=np.uint8)
    canvas[:header_h, :] = (22, 27, 38)

    m = metrics or {}
    fps = float(m.get("fps", 30.0) or 30.0)
    dur = float(m.get("duration_sec", num_frames / max(fps, 1.0)))
    vram = float(m.get("peak_vram_mb", 0.0) or 0.0)
    slip = float(m.get("avg_foot_slip_m_per_frame", 0.0) or 0.0)
    detach = float(m.get("max_pelvis_foot_detach_pmx", 0.0) or 0.0)
    n_cuts = len(scene_cut_frames or [])
    eng = str(m.get("engine", "gvhmr"))

    title1 = f"GVHMR-VMD REVIEW SHEET | ENGINE={eng.upper()} | {num_frames}F ({dur:.2f}s) | VRAM={vram:.0f}MB"
    title2 = f"SLIP={slip:.5f}m/f | DETACH={detach:.2f}pmx | CUTS={n_cuts} | LEFT=CYAN  RIGHT=ORANGE"
    cv2.putText(canvas, title1, (14, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (100, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, title2, (14, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 245, 185), 1, cv2.LINE_AA)

    indices = _sample_indices(num_frames, k=n_cols)
    v_frames = _read_video_frames_at(Path(video_path) if video_path else None, indices)

    y_top = header_h + pad
    y_bot = y_top + ph_top + pad
    for col_i, f_idx in enumerate(indices):
        x0 = pad + col_i * (pw + pad)
        p_top = _render_2d_panel(v_frames.get(f_idx), f_idx, bbx_xyxy, kp2d, pw, ph_top)
        p_bot = _render_3d_panel(joints_rh, f_idx, pw, ph_bot)
        canvas[y_top : y_top + ph_top, x0 : x0 + pw] = p_top
        canvas[y_bot : y_bot + ph_bot, x0 : x0 + pw] = p_bot

    # 底栏：左右足底接触状态带 + 切镜竖线
    y_ft = y_bot + ph_bot + pad
    bar_x0, bar_x1 = 70, total_w - 16
    bar_w = max(1, bar_x1 - bar_x0)
    cv2.putText(canvas, "L-FOOT", (10, y_ft + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 220, 80), 1, cv2.LINE_AA)
    cv2.putText(canvas, "R-FOOT", (10, y_ft + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (80, 170, 255), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (bar_x0, y_ft + 4), (bar_x1, y_ft + 17), (32, 38, 50), -1)
    cv2.rectangle(canvas, (bar_x0, y_ft + 24), (bar_x1, y_ft + 37), (32, 38, 50), -1)

    if foot_contacts is not None and num_frames > 0:
        lc, rc = foot_contacts
        for px in range(bar_w):
            fi = min(num_frames - 1, int(px * num_frames / bar_w))
            if fi < len(lc) and bool(lc[fi]):
                canvas[y_ft + 5 : y_ft + 16, bar_x0 + px] = (230, 200, 70)
            if fi < len(rc) and bool(rc[fi]):
                canvas[y_ft + 25 : y_ft + 36, bar_x0 + px] = (75, 160, 235)

    for cut_f in scene_cut_frames or []:
        cx = bar_x0 + int(round((cut_f / max(num_frames, 1)) * bar_w))
        cx = max(bar_x0, min(bar_x1 - 1, cx))
        cv2.line(canvas, (cx, y_ft + 2), (cx, y_ft + 39), (90, 90, 255), 2)

    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    # 兼容中文路径：使用 imencode + write_bytes 避开 cv2.imwrite Windows 非 ASCII 路径坑
    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError(f"PNG 编码失败: {out_p}")
    out_p.write_bytes(buf.tobytes())
    return out_p
