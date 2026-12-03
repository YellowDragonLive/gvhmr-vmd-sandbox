# GVHMR-VMD 独立动捕引擎（v0.2.0 · `X:\ai_tool\gvhmr-vmd-sandbox`）

> **用途**：VMD Studio `[VX-01]` 的独立外置 **Agent-Native 单目视频 3D 动捕转 MMD VMD 武器库**，彻底物理隔离 PyTorch/CUDA 与 5.8GB 预训练权重，零污染主仓 `X:\ai_tool\vmd_studio_repo\backend\.venv`。
> **硬件适配**：Windows 11 + NVIDIA RTX 3060 Ti 8GB（96 帧流式分块 + `batch=12` FP16 特征提取，60s 长视频显存峰值恒定 `< 3.8 GB`；纯 PyTorch 零 C++ 编译 `pytorch3d` 兼容层）。

---

## 一、目录与核心架构（v0.2.0）

- `bin/gvhmr-vmd.cmd`：纯 ASCII + CRLF 零配置一键启动器（自动挂载 `.venv`、UTF-8 与 `PYTHONPATH`）。
- `src/gvhmr_vmd_cli.py`：Agent-Native 多子命令 CLI（`status` / `extract` / `inspect` / `sheet`，统一支持 `--json` 与错误自愈 `fix_hint`）。
- `mocap_cli.py`：核心管道与 100% 向后兼容 `vmd_studio_repo/backend/app/services/mocap_service.py` 的 CLI 入口（新增 `--start-sec`、`--duration`、`--target`、`--fp16`、`--sheet`）。
- `src/gvhmr_pipeline.py`：8GB 显存恒定流式 ViTPose/HMR2 特征提取 + C 位主舞者追踪 + 非重叠断轨拼接 + 镜头硬切帧检测 + `NoHumanDetectedError` 防裸崩。
- `src/smpl_to_vmd.py`：SMPL-X 24 关节 → MMD 32 标准骨重定向（真实 `SMPLX_NEUTRAL.npz + betas` 原点、`gv_ay_to_ayfz` 180° 朝向对齐、原生 `static_conf` 足底锁死、上臂 **Swing-Twist 正交分解写入 `左/右腕捩`**、受控生理 **脚踝俯仰写入 `左/右足首`**、跨切镜分段 1€ 零相位滤波、同源原片相机反解与 `inspect_vmd_file` 体检器）。
- `src/mocap_sheet.py`：多模态 2D 追踪框/骨架 + 3D 正视投影 + 足底接触带审查接触表 PNG 生成器。
- `skill/SKILL.md` 与 `skill/reference/PITFALLS.md`：Agent 薄入口技能规范与排障手册。
- `src/pytorch3d/` & `src/chumpy/`：免 C++ 编译纯 PyTorch 旋转算子与反序列化兼容桩。
- `vendor/GVHMR/`：上游 `zju3dv/GVHMR` 浅克隆（保持零侵入）。

---

## 二、常用命令

```powershell
# 1. 检查 GPU 显存与 5 大权重状态
X:\ai_tool\gvhmr-vmd-sandbox\bin\gvhmr-vmd.cmd status --json

# 2. 真实 GPU 动捕（支持 --start / --duration 精准截取高光段，默认生成 *_sheet.png 审查图）
X:\ai_tool\gvhmr-vmd-sandbox\bin\gvhmr-vmd.cmd extract "X:\ai_tool\video\douyin_11s.mp4" `
  -o "X:\ai_tool\gvhmr-vmd-sandbox\outputs\dance.vmd" `
  --cam-vmd "X:\ai_tool\gvhmr-vmd-sandbox\outputs\dance_cam.vmd" `
  --wav "X:\ai_tool\gvhmr-vmd-sandbox\outputs\dance.wav" `
  --target center --json

# 3. 体检任意 .vmd（6 段 EOF、32 骨覆盖、契约 13、腕捩/踝角激活、角速度跳变）
X:\ai_tool\gvhmr-vmd-sandbox\bin\gvhmr-vmd.cmd inspect "X:\ai_tool\gvhmr-vmd-sandbox\outputs\dance.vmd" --json

# 4. 离线 Mock 快速联调
X:\ai_tool\gvhmr-vmd-sandbox\bin\gvhmr-vmd.cmd extract "X:\ai_tool\video\douyin_11s.mp4" `
  -o "X:\ai_tool\gvhmr-vmd-sandbox\outputs\mock.vmd" --mock --json

# 5. 运行全量沙盒单元测试
X:\ai_tool\gvhmr-vmd-sandbox\.venv\Scripts\python.exe -m pytest X:\ai_tool\gvhmr-vmd-sandbox\tests -v
```
