# gvhmr-vmd 进阶参考与排障手册（按需加载）

本手册沉淀自 Windows 11 + NVIDIA RTX 3060 Ti 8GB 真实单目舞蹈动捕实战。

---

## 一、8GB 显存长视频防 OOM 铁律

1. **为什么上游 `vendor/GVHMR` 超过 35s 会炸 OOM**：
   - 上游 `vitfeat_extractor.py` 一次性解码全片并执行 `imgs = imgs.cuda()`，将 `(F, 3, 256, 256) float32` 整块塞入显存（60s = 1800 帧仅输入图就占 `1.42 GB`），叠加 `2.7 GB` HMR2 权重与 `batch=16` 前向激活必破 8GB。
2. **本引擎的解法（`src/gvhmr_pipeline.py`）**：
   - 使用 `cv2.VideoCapture` 按 `chunk_frames=96` 流式读帧，CPU 完成抗锯齿与裁剪，仅将当前 `batch_size=12` 小批次送入 GPU，配合 `torch.amp.autocast("cuda", dtype=torch.float16)`（遇不支持算子自动无感回退 FP32），无论 10s 还是 60s 长片峰值显存均恒定在 `< 3.8 GB`。
3. **如果仍遇显存紧张**：检查后台是否同时开着 3D 渲染或 ComfyUI，可先运行 `gvhmr-vmd status --json` 查看 `vram_free_mb`，或加 `--no-fp16` 排查数值异常。

---

## 二、坐标系、朝向与相机对齐四大坑

1. **GV0(ay) → ayfz 180° 朝向对齐**：GVHMR 输出的 `smpl_params_global` 相机位于 `-Z` 看向 `+Z`；必须经 `gv_ay_to_ayfz` 绕 `+Y` 左乘 `180°`（`det=+1` 保持右手系手性不镜像），否则舞者背对镜头且左右脚交叉。
2. **`SMPLX_NEUTRAL.npz` 负 Y 骨盆原点**：真实 `SMPLX_NEUTRAL.npz` 骨盆原点在 `y ≈ -0.3514m`，而非默认模板 `+0.94m`；不加载真实 `SMPLX_NEUTRAL.npz + betas` 会导致反解原片相机整体向上飞天 `+17.0` PMX 单位。
3. **`cam_angvel` 6D 单位阵**：GVHMR 静态相机输入必须是 `[1, 0, 0, 0, 1, 0]`（6D 旋转单位阵），绝不可填全零向量。
4. **上臂 Swing-Twist 解耦（`左/右腕捩`）**：沿 Tda `35.44°` 上臂静止轴正交分解 `q_full = q_swing * q_twist`，带腕捩二游模型消除肩腋“糖果纸坍缩”，无腕捩精简模型由 `virtual_and_grant.js` 自动右乘合并恒等还原。

---

## 三、多人伴舞与镜头硬切排障

- **群舞跟错人**：默认 `--target center` 采用画面水平中心高斯加权（`σ=0.28`）；若主舞者偏左/偏右或面积最大，可显式指定 `--target left|right|largest`。
- **有切镜的视频**：`track_main_dancer` 会自动拼接非重叠后继轨迹，并通过 `detect_scene_cuts` 输出 `scene_cut_frames` 传给 `retarget_smpl_to_vmd`，在硬切边界自动断开 1€ 滤波与足底接触锁死，消除跨切镜滑冰拉丝。
- **全片无人告警（`NoHumanDetectedError`）**：内置从 `conf=0.45` 自动降级 `0.22` 重扫兜底；若仍报错，请用 `--start` 与 `--duration` 跳过片头黑场或纯景空镜。
