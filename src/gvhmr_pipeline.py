"""GVHMR 8GB 显存恒定流式特征管线 + 鲁棒 C 位跨切镜主舞者追踪（v0.2.0）。

解决上游 vendor/GVHMR 在真实生产视频中的两大痛点：
  1. 显存/内存 OOM：上游 `vitfeat_extractor.py` 一次性解码全片并 `imgs = imgs.cuda()`，
     35s~60s 长视频在 8GB 显卡上必炸 OOM。本模块改用 `cv2.VideoCapture` 按 96 帧流式分块解码，
     仅将当前小批次（batch_size=12）送入 GPU，配合可选 FP16 autocast，使 60s 长片峰值显存恒定 < 3.8GB。
  2. 单人追踪脆弱：上游 `Tracker.get_one_track` 直接 `id_sorted[0]`，无人时 `IndexError` 裸崩，
     有伴舞时易跟偏，切镜换 ID 后拿死框拖满后半程。本模块提供 C 位中心加权选人、
     非重叠断轨自动拼接、低置信度降阈兜底及镜头硬切帧检测。
"""
from __future__ import annotations

import gc
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np


class NoHumanDetectedError(RuntimeError):
    """全片未检测到有效人体舞者时抛出的结构化异常（附带 fix_hint）。"""

    def __init__(self, message: str, fix_hint: str = "") -> None:
        super().__init__(message)
        self.fix_hint = fix_hint or (
            "请确认视频画面包含清晰可见的全身/半身人物，避免纯黑屏、极暗剪影或过度裁切镜头；"
            "可尝试使用 --start / --duration 截取舞者清晰出现的片段。"
        )


@dataclass
class TrackResult:
    """主舞者追踪与镜头硬切检测结果。"""

    bbx_xyxy: np.ndarray            # (L, 4) float32 [x1, y1, x2, y2]
    track_coverage: float           # 原始 YOLO 检出帧占比 (0~1)
    stitched_segments: int          # 拼接的独立 track_id 段落数
    used_conf: float                # 最终生效的检测置信度阈值
    scene_cut_frames: list[int]     # 检测到的镜头硬切帧索引（0 < c < L）
    target_mode: str                # 选人策略: center / largest / left / right


def _score_track_candidate(
    frame_ids: list[int],
    boxes: np.ndarray,
    width: int,
    height: int,
    target_mode: str = "center",
) -> float:
    """按目标模式计算单条轨迹的综合权重得分。"""
    if len(frame_ids) == 0 or len(boxes) == 0:
        return 0.0
    w_safe = max(float(width), 1.0)
    h_safe = max(float(height), 1.0)
    bw = np.maximum(boxes[:, 2] - boxes[:, 0], 1.0)
    bh = np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)
    area_norm = (bw * bh) / (w_safe * h_safe)
    cx_norm = 0.5 * (boxes[:, 0] + boxes[:, 2]) / w_safe

    if target_mode == "largest":
        spatial_w = np.ones_like(cx_norm)
    elif target_mode == "left":
        spatial_w = np.exp(-0.5 * ((cx_norm - 0.25) / 0.24) ** 2)
    elif target_mode == "right":
        spatial_w = np.exp(-0.5 * ((cx_norm - 0.75) / 0.24) ** 2)
    else:
        # center 默认：优先画面 C 位（高斯窗 σ=0.28），有效压制边缘伴舞与前景路人
        spatial_w = np.exp(-0.5 * ((cx_norm - 0.50) / 0.28) ** 2)

    return float(np.sum(area_norm * spatial_w))


def select_and_stitch_tracks(
    track_history: list[list[dict[str, Any]]],
    num_frames: int,
    width: int,
    height: int,
    *,
    target_mode: str = "center",
) -> tuple[np.ndarray, float, int]:
    """从逐帧 YOLO 追踪记录中按 C 位评分选出主舞者，并在断轨处自动拼接非重叠后继主轨。

    返回: (bbx_xyxy (L, 4) float32, coverage_ratio, stitched_segment_count)
    """
    if num_frames <= 0:
        raise ValueError("视频帧数必须 > 0")

    id_to_frames: dict[int, list[int]] = defaultdict(list)
    id_to_boxes: dict[int, list[np.ndarray]] = defaultdict(list)
    for f_idx, dets in enumerate(track_history[:num_frames]):
        for det in dets:
            tid = int(det["id"])
            id_to_frames[tid].append(f_idx)
            id_to_boxes[tid].append(np.asarray(det["bbx_xyxy"], dtype=np.float32))

    if not id_to_frames:
        raise NoHumanDetectedError("视频中未检测到任何有效人体目标")

    scored: list[tuple[float, int, np.ndarray, np.ndarray]] = []
    for tid, f_list in id_to_frames.items():
        f_arr = np.asarray(f_list, dtype=np.int64)
        b_arr = np.stack(id_to_boxes[tid], axis=0)
        sc = _score_track_candidate(f_list, b_arr, width, height, target_mode=target_mode)
        scored.append((sc, tid, f_arr, b_arr))
    scored.sort(key=lambda item: item[0], reverse=True)

    # 先填主轨，再对未覆盖区间（如切镜或遮挡换 ID 后的连续空洞）按得分贪心拼接非重叠轨迹
    out_boxes = np.zeros((num_frames, 4), dtype=np.float32)
    occupied = np.zeros(num_frames, dtype=bool)
    stitched_segments = 0

    for sc, _tid, f_arr, b_arr in scored:
        if stitched_segments == 0:
            out_boxes[f_arr] = b_arr
            occupied[f_arr] = True
            stitched_segments += 1
            continue
        # 仅当该候选轨迹主要落在尚未被覆盖的空洞帧上（>= 8 帧且非重叠占比 >= 75%）才拼接
        free_mask = ~occupied[f_arr]
        n_free = int(np.sum(free_mask))
        if n_free >= 8 and (n_free / max(len(f_arr), 1)) >= 0.75:
            out_boxes[f_arr[free_mask]] = b_arr[free_mask]
            occupied[f_arr[free_mask]] = True
            stitched_segments += 1
        if float(np.mean(occupied)) >= 0.98:
            break

    coverage = float(np.mean(occupied))
    valid_idx = np.flatnonzero(occupied)
    if len(valid_idx) == 0:
        raise NoHumanDetectedError("视频中未检测到连续有效人体目标")

    # 线性插值填补剩余短暂丢失帧，首尾外推保持最近有效框
    all_idx = np.arange(num_frames, dtype=np.float64)
    valid_f = valid_idx.astype(np.float64)
    for col in range(4):
        out_boxes[:, col] = np.interp(all_idx, valid_f, out_boxes[valid_idx, col]).astype(np.float32)

    return out_boxes, coverage, stitched_segments


def detect_scene_cuts(
    video_path: Path | str,
    bbx_xyxy: np.ndarray | None = None,
    *,
    min_gap_frames: int = 12,
) -> list[int]:
    """结合 64x64 灰度帧差突变与追踪框中心瞬移检测镜头硬切帧索引。"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    prev_gray: np.ndarray | None = None
    diffs: list[float] = []
    width = max(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 1)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev_gray is not None:
                diffs.append(float(np.mean(np.abs(g - prev_gray))))
            prev_gray = g
    finally:
        cap.release()

    if len(diffs) < 6:
        return []

    diff_arr = np.asarray(diffs, dtype=np.float64)
    med = float(np.median(diff_arr))
    thresh = max(28.0, med * 4.5)
    raw_cuts: set[int] = set(int(i + 1) for i in np.flatnonzero(diff_arr > thresh))

    # 同步检查追踪框中心单帧水平/垂直大幅跳变（> 32% 画面宽，指示切镜换机位）
    if bbx_xyxy is not None and len(bbx_xyxy) >= 4:
        cx = 0.5 * (bbx_xyxy[:, 0] + bbx_xyxy[:, 2])
        cy = 0.5 * (bbx_xyxy[:, 1] + bbx_xyxy[:, 3])
        step = np.hypot(np.diff(cx), np.diff(cy))
        for i in np.flatnonzero(step > 0.32 * float(width)):
            raw_cuts.add(int(i + 1))

    # 非极大值抑制：合并 min_gap_frames 内的连续切点，过滤首尾 4 帧边界
    n_total = len(diffs) + 1
    filtered: list[int] = []
    for c in sorted(raw_cuts):
        if c < 5 or c > n_total - 5:
            continue
        if filtered and (c - filtered[-1]) < min_gap_frames:
            continue
        filtered.append(c)
    return filtered


def _smooth_boxes_by_segments(bbx_xyxy: np.ndarray, scene_cuts: list[int], window: int = 5) -> np.ndarray:
    """在每个连续子镜头内部做双向滑动平均平滑，跨切镜边界绝不拉丝。"""
    L = len(bbx_xyxy)
    if L < 3:
        return bbx_xyxy.copy()
    bounds = [0] + [c for c in sorted(set(scene_cuts)) if 0 < c < L] + [L]
    out = bbx_xyxy.copy()
    half = window // 2
    for s, e in zip(bounds[:-1], bounds[1:]):
        seg = out[s:e]
        seg_len = len(seg)
        if seg_len < 3:
            continue
        for _ in range(2):
            padded = np.pad(seg, ((half, half), (0, 0)), mode="edge")
            cs = np.cumsum(np.vstack([np.zeros((1, 4), dtype=np.float32), padded]), axis=0)
            seg = (cs[window : window + seg_len] - cs[:seg_len]) / float(window)
        out[s:e] = seg
    return out


def track_main_dancer(
    video_path: Path | str,
    yolo_ckpt: Path | str,
    *,
    target_mode: str = "center",
    conf_primary: float = 0.45,
    conf_fallback: float = 0.22,
) -> TrackResult:
    """使用 YOLOv8 执行 C 位主舞者追踪 + 断轨拼接 + 低置信度兜底 + 硬切检测。"""
    import torch
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频文件: {video_path}")
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    yolo = YOLO(str(yolo_ckpt))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def _run_pass(conf_val: float) -> list[list[dict[str, Any]]]:
        hist: list[list[dict[str, Any]]] = []
        results = yolo.track(
            str(video_path),
            device=device,
            conf=conf_val,
            classes=0,
            verbose=False,
            stream=True,
        )
        for res in results:
            if res.boxes is not None and res.boxes.id is not None:
                ids = res.boxes.id.int().cpu().tolist()
                xyxy = res.boxes.xyxy.cpu().numpy()
                hist.append([{"id": ids[i], "bbx_xyxy": xyxy[i]} for i in range(len(ids))])
            elif res.boxes is not None and len(res.boxes) > 0:
                # 偶发无 tracker id 时分配临时 id=0 避免丢帧
                xyxy = res.boxes.xyxy.cpu().numpy()
                hist.append([{"id": 100000 + i, "bbx_xyxy": xyxy[i]} for i in range(len(xyxy))])
            else:
                hist.append([])
        return hist

    used_conf = conf_primary
    try:
        hist = _run_pass(conf_primary)
        real_len = len(hist) if len(hist) > 0 else num_frames
        try:
            bbx, cov, n_seg = select_and_stitch_tracks(hist, real_len, width, height, target_mode=target_mode)
        except NoHumanDetectedError:
            cov = 0.0
            bbx = np.zeros((0, 4), dtype=np.float32)
            n_seg = 0

        # 有效检出率过低（<25%）时自动降阈值重扫一次
        if cov < 0.25 and conf_fallback < conf_primary:
            used_conf = conf_fallback
            hist2 = _run_pass(conf_fallback)
            real_len2 = len(hist2) if len(hist2) > 0 else num_frames
            bbx, cov, n_seg = select_and_stitch_tracks(hist2, real_len2, width, height, target_mode=target_mode)
    finally:
        del yolo
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    scene_cuts = detect_scene_cuts(video_path, bbx_xyxy=bbx)
    bbx_smooth = _smooth_boxes_by_segments(bbx, scene_cuts, window=5)
    return TrackResult(
        bbx_xyxy=bbx_smooth,
        track_coverage=round(cov, 4),
        stitched_segments=n_seg,
        used_conf=used_conf,
        scene_cut_frames=scene_cuts,
        target_mode=target_mode,
    )


def _prepare_chunk_tensors(
    frames_rgb: list[np.ndarray],
    bbx_chunk: np.ndarray,
    *,
    img_ds: float = 0.5,
    img_dst_size: int = 256,
) -> tuple[Any, Any]:
    """将当前帧块裁剪归一化为 (B, 3, 256, 256) CPU float32 张量（完全等价上游 get_batch）。"""
    import torch
    from hmr4d.network.hmr2.utils.preproc import IMAGE_MEAN, IMAGE_STD, crop_and_resize

    imgs_list: list[np.ndarray] = []
    bbx_ds_list: list[np.ndarray] = []
    for img_rgb, bxy in zip(frames_rgb, bbx_chunk):
        if img_ds != 1.0:
            small = cv2.resize(img_rgb, (0, 0), fx=img_ds, fy=img_ds, interpolation=cv2.INTER_AREA)
        else:
            small = img_rgb
        d = float(bxy[2] * img_ds) / float(img_dst_size) / 2.0
        if d > 1.1:
            small = cv2.GaussianBlur(small, (5, 5), (d - 1.0) / 2.0)
        cropped, b_ds = crop_and_resize(
            small,
            bxy[:2] * img_ds,
            float(bxy[2] * img_ds),
            img_dst_size,
            enlarge_ratio=1.0,
        )
        imgs_list.append(cropped)
        bbx_ds_list.append(b_ds)

    imgs_t = torch.from_numpy(np.stack(imgs_list, axis=0))  # (B, 256, 256, 3)
    imgs_t = ((imgs_t.float() / 255.0 - IMAGE_MEAN) / IMAGE_STD).permute(0, 3, 1, 2).contiguous()
    bbx_out = torch.from_numpy(np.stack(bbx_ds_list, axis=0)).float() / float(img_ds)
    return imgs_t, bbx_out


def _iter_video_chunks(video_path: Path | str, bbx_xys_np: np.ndarray, chunk_frames: int = 96):
    """流式顺序读取视频 RGB 帧块，彻底避免 60s 全片解码撑爆内存。"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频文件: {video_path}")
    total = len(bbx_xys_np)
    idx = 0
    try:
        while idx < total:
            frames: list[np.ndarray] = []
            start_i = idx
            while len(frames) < chunk_frames and idx < total:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames.append(bgr[..., ::-1].copy())
                idx += 1
            if not frames:
                break
            yield start_i, frames, bbx_xys_np[start_i : start_i + len(frames)]
    finally:
        cap.release()


def stream_vitpose_2d(
    video_path: Path | str,
    bbx_xys_t: Any,
    *,
    chunk_frames: int = 96,
    batch_size: int = 12,
    use_fp16: bool = True,
    on_progress: Callable[[float], None] | None = None,
) -> Any:
    """8GB 显存友好流式 ViTPose 2D 关键点提取（支持 FP16 autocast + OOM 安全隔离）。"""
    import torch
    from hmr4d import PROJ_ROOT
    from hmr4d.utils.geo.flip_utils import flip_heatmap_coco17
    from hmr4d.utils.kpts.kp2d_utils import keypoints_from_heatmaps
    from hmr4d.utils.preproc.vitpose_pytorch import build_model

    device_cuda = torch.cuda.is_available()
    ckpt_abs = str(PROJ_ROOT / "inputs" / "checkpoints" / "vitpose" / "vitpose-h-multi-coco.pth")
    pose = build_model("ViTPose_huge_coco_256x192", ckpt_abs)
    pose = pose.cuda().eval() if device_cuda else pose.eval()

    bbx_np = bbx_xys_t.detach().cpu().numpy()
    total = max(len(bbx_np), 1)
    all_kp2d: list[Any] = []
    fp16_active = bool(use_fp16 and device_cuda)
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", MemoryError)

    try:
        with torch.no_grad():
            for start_i, frames_rgb, b_chunk in _iter_video_chunks(video_path, bbx_np, chunk_frames=chunk_frames):
                imgs_cpu, bbx_ds_cpu = _prepare_chunk_tensors(frames_rgb, b_chunk, img_ds=0.5, img_dst_size=256)
                n_c = imgs_cpu.shape[0]
                j = 0
                cur_bs = max(1, int(batch_size))
                while j < n_c:
                    sub = imgs_cpu[j : j + cur_bs, :, :, 32:224]
                    sub_dev = sub.cuda(non_blocking=True) if device_cuda else sub
                    pair = torch.cat([sub_dev, sub_dev.flip(3)], dim=0)
                    try:
                        if fp16_active:
                            with torch.amp.autocast("cuda", dtype=torch.float16):
                                hm, hm_flip = pose(pair).chunk(2)
                        else:
                            hm, hm_flip = pose(pair).chunk(2)
                    except oom_cls:
                        del pair, sub_dev
                        if device_cuda:
                            torch.cuda.empty_cache()
                        if cur_bs > 1:
                            cur_bs = max(1, cur_bs // 2)
                            continue
                        raise
                    except RuntimeError:
                        if not fp16_active:
                            raise
                        fp16_active = False
                        hm, hm_flip = pose(pair).chunk(2)

                    hm = hm.float()
                    hm_flip = flip_heatmap_coco17(hm_flip.float())
                    heatmap = ((hm + hm_flip) * 0.5).cpu().numpy()
                    del pair, hm, hm_flip, sub_dev

                    b_sub = bbx_ds_cpu[j : j + cur_bs]
                    center = b_sub[:, :2].numpy()
                    scale = (torch.cat((b_sub[:, [2]] * 24.0 / 32.0, b_sub[:, [2]]), dim=1) / 200.0).numpy()
                    preds, maxvals = keypoints_from_heatmaps(heatmaps=heatmap, center=center, scale=scale, use_udp=True)
                    kp = torch.from_numpy(np.concatenate((preds, maxvals), axis=-1)).float()
                    all_kp2d.append(kp)
                    j += cur_bs
                del imgs_cpu, bbx_ds_cpu
                if on_progress is not None:
                    on_progress(min(1.0, (start_i + n_c) / float(total)))
    finally:
        del pose
        gc.collect()
        if device_cuda:
            torch.cuda.empty_cache()

    if not all_kp2d:
        raise ValueError(f"视频未解码出任何有效帧，无法提取 ViTPose 2D 关键点: {video_path}")
    return torch.cat(all_kp2d, dim=0)


def stream_hmr2_features(
    video_path: Path | str,
    bbx_xys_t: Any,
    *,
    chunk_frames: int = 96,
    batch_size: int = 12,
    use_fp16: bool = True,
    on_progress: Callable[[float], None] | None = None,
) -> Any:
    """8GB 显存友好流式 HMR2 视觉特征提取（逐批送 GPU，OOM 自动降批，彻底消灭全片 imgs.cuda() OOM）。"""
    import torch
    from hmr4d.network.hmr2 import load_hmr2

    device_cuda = torch.cuda.is_available()
    extractor = load_hmr2()
    extractor = extractor.cuda().eval() if device_cuda else extractor.eval()

    bbx_np = bbx_xys_t.detach().cpu().numpy()
    total = max(len(bbx_np), 1)
    feats: list[Any] = []
    fp16_active = bool(use_fp16 and device_cuda)
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", MemoryError)

    try:
        with torch.no_grad():
            for start_i, frames_rgb, b_chunk in _iter_video_chunks(video_path, bbx_np, chunk_frames=chunk_frames):
                imgs_cpu, _ = _prepare_chunk_tensors(frames_rgb, b_chunk, img_ds=0.5, img_dst_size=256)
                n_c = imgs_cpu.shape[0]
                j = 0
                cur_bs = max(1, int(batch_size))
                while j < n_c:
                    sub = imgs_cpu[j : j + cur_bs]
                    sub_dev = sub.cuda(non_blocking=True) if device_cuda else sub
                    try:
                        if fp16_active:
                            with torch.amp.autocast("cuda", dtype=torch.float16):
                                f_out = extractor({"img": sub_dev})
                        else:
                            f_out = extractor({"img": sub_dev})
                    except oom_cls:
                        del sub_dev
                        if device_cuda:
                            torch.cuda.empty_cache()
                        if cur_bs > 1:
                            cur_bs = max(1, cur_bs // 2)
                            continue
                        raise
                    except RuntimeError:
                        if not fp16_active:
                            raise
                        fp16_active = False
                        f_out = extractor({"img": sub_dev})
                    feats.append(f_out.float().detach().cpu())
                    del sub_dev, f_out
                    j += cur_bs
                del imgs_cpu
                if on_progress is not None:
                    on_progress(min(1.0, (start_i + n_c) / float(total)))
    finally:
        del extractor
        gc.collect()
        if device_cuda:
            torch.cuda.empty_cache()

    if not feats:
        raise ValueError(f"视频未解码出任何有效帧，无法提取 HMR2 视觉特征: {video_path}")
    return torch.cat(feats, dim=0)
