# GVHMR-VMD (`gvhmr-vmd-sandbox`)

**独立跨平台单目视频 3D 动捕转 MMD `.vmd` 引擎**（物理隔离 PyTorch / CUDA 与 5.8GB 权重，零污染主仓环境）。

---

## 🧭 五仓星型架构定位与职责边界（Architecture & Boundaries）

- **本仓唯一职责（动捕采集厂 / Motion Capture Producer）**：将单目真人舞蹈视频 `.mp4` 转化为带足底锁死、腕捩正交分解与 6 段完整 EOF 的干净 MMD 人体骨骼 `.vmd`（及同源参考相机与 2D/3D 审查接触表）。
- **标准输入契约**：真人舞蹈视频 `.mp4/.mov` + 可选起止秒数 `--start` / `--duration`。
- **标准输出契约**：干净的人体骨骼 `.vmd` + 同源原片相机 `.vmd` + 体检 JSON 报告 + 接触表 `.png`。
- **绝对禁区（绝不越界）**：**绝不碰音乐节拍/副歌选窗（归 `cadence-cut`）、绝不碰积木运镜设计（归 `cadence-cam`）、绝不碰 3D 舞台渲染（归 `vmd_studio_repo`）、绝不碰 2D 后期滤镜与收尾特效（归 `cadence-post`）**。
- **双平台统一入口**：`bin/gvhmr-vmd`（POSIX）/ `bin/gvhmr-vmd.cmd`（Windows）。详细研发交接见 [HANDOFF.md](HANDOFF.md) 与 [skill/SKILL.md](skill/SKILL.md)。
