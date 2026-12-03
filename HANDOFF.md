# GVHMR-VMD 独立动捕沙盒（`X:\ai_tool\gvhmr-vmd-sandbox`）

> **用途**：VMD Studio `[VX-01]` 的独立外置动捕推理沙盒，彻底物理隔离 PyTorch/CUDA 与 5.8GB 预训练权重，零污染主仓 `X:\ai_tool\vmd_studio_repo\backend\.venv`。
> **硬件适配**：Windows 11 + NVIDIA RTX 3060 Ti 8GB（默认静态机位 `-s` 跳过 DPVO、分阶段释放 CUDA 显存、纯 PyTorch 零 C++ 编译 `pytorch3d` 兼容层）。

---

## 一、环境与目录结构

- `.venv/`：基于 `C:\Users\13410\.conda\envs\flashhead\python.exe --system-site-packages` 派生（继承 `Python 3.10.19 + PyTorch 2.7.1+cu128` CUDA 能力）。
- `src/pytorch3d/`：纯 PyTorch 零编译兼容包（`transforms` 全套旋转算子 + `ops.knn` 稠密回退，经 `tests/test_sandbox.py` 对照 `scipy.spatial.transform.Rotation` 误差 `< 1e-5`）。
- `src/chumpy/`：免编译轻量 `Ch` 反序列化兼容桩。
- `src/smpl_to_vmd.py`：SMPL 24 关节 → MMD 32 标准骨骼（`CANONICAL_DANCE_BONES`）重定向核心（正向运动学、地面归零 + 绕 Y 旋转 180° 面向 `-Z`、足底接触防滑锁死、T-Pose → Tda A-Pose `35.44°` 共轭基变换、契约 13 骨盆-双足水平跨距保护、6 段 EOF 守恒 VMD 0002 写出）。
- `vendor/GVHMR/`：上游 `zju3dv/GVHMR` 浅克隆。
- `scripts/setup_checkpoints.py`：支持 HTTP Range 断点续传 + `huggingface.co` / `hf-mirror.com` 自动回退的权重下载器。
- `mocap_cli.py`：供主仓 `backend/app/services/mocap_service.py` 子进程调用的统一 CLI。

---

## 二、常用命令

```powershell
# 1. 运行沙盒单元测试
X:\ai_tool\gvhmr-vmd-sandbox\.venv\Scripts\python.exe -m pytest X:\ai_tool\gvhmr-vmd-sandbox\tests\test_sandbox.py -v

# 2. 检查或断点续传下载 GVHMR 静态机位所需权重（约 5.8GB）
X:\ai_tool\gvhmr-vmd-sandbox\.venv\Scripts\python.exe X:\ai_tool\gvhmr-vmd-sandbox\scripts\setup_checkpoints.py --check-only
X:\ai_tool\gvhmr-vmd-sandbox\.venv\Scripts\python.exe X:\ai_tool\gvhmr-vmd-sandbox\scripts\setup_checkpoints.py

# 3. 真实 GPU 动捕（静态机位 -s，默认上限 60s）
X:\ai_tool\gvhmr-vmd-sandbox\.venv\Scripts\python.exe X:\ai_tool\gvhmr-vmd-sandbox\mocap_cli.py `
  --video "X:\ai_tool\video\V348_配音_GPU后期_12s.mp4" `
  --out-vmd "X:\ai_tool\gvhmr-vmd-sandbox\outputs\v348_gvhmr.vmd" `
  --out-wav "X:\ai_tool\gvhmr-vmd-sandbox\outputs\v348_gvhmr.wav" `
  --static-cam --max-sec 60

# 4. 离线 Mock 快速联调（零显存、秒出合规 32 骨 .vmd）
X:\ai_tool\gvhmr-vmd-sandbox\.venv\Scripts\python.exe X:\ai_tool\gvhmr-vmd-sandbox\mocap_cli.py `
  --video "X:\ai_tool\video\V348_配音_GPU后期_12s.mp4" `
  --out-vmd "X:\ai_tool\gvhmr-vmd-sandbox\outputs\v348_mock.vmd" `
  --out-wav "X:\ai_tool\gvhmr-vmd-sandbox\outputs\v348_mock.wav" --mock
```
