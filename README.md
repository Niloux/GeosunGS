# GeoSunGS

基于 gsplat 的模块化、单 GPU 3D Gaussian Splatting 训练框架。第一阶段提供 COLMAP → 训练 → 评估 → 检查点／恢复 → PLY 的完整路径。

上游使用 [`main@28e794ca`](https://github.com/nerfstudio-project/gsplat/tree/28e794ca44a4c25ffc39175370c5ee7b38bfcc36)，固定提交和 `uv.lock`，不随每次安装浮动更新。该提交附带两处 CUDA event API 构建修复，由启动脚本校验并自动应用，见 [补丁说明](docs/engineering.md)。Python 3.12、PyTorch 2.7.1 cu128。Linux + NVIDIA CUDA GPU；首次导入 gsplat 会编译 CUDA 扩展，需要 CUDA Toolkit 和兼容的 C++ 编译器。

## 安装与检查

```bash
UV_PYTHON_INSTALL_DIR="$PWD/.cache/python" uv sync --locked --managed-python --python 3.12
scripts/run.sh geosungs doctor
```

`scripts/run.sh` 使用项目 `.venv` 和 `.cache/torch_extensions`，默认限制编译并行数为 4，并优先使用本机 GCC 14。使用带开发头文件的 uv Python，避免系统 Python 缺少 `Python.h` 导致扩展编译失败。它不修改系统 Python 或 CUDA。

前景和天空统一固定 `model.sh_degree: 0`，只训练 DC 颜色，不启用高阶 SH；`sh_interval` 在 0 阶配置下不产生作用。

## 数据与训练

完整配置模板见 [configs/full.yaml](configs/full.yaml)，包含当前所有配置字段及中文注释，目前保存的是 G203 展厅配置（LiDAR PCA、MCMC Eval3D、组合曝光补偿、全训练集评估）。其他场景使用前修改数据和输出路径。

```text
scene/
  images/                 # 原始图像，尺寸必须与 COLMAP 相机一致；支持子目录
  sparse/0/               # cameras、images、points3D，COLMAP bin 或 txt
  masks/                  # 可选；对应 images 相对路径，扩展名换成 .png 或原文件名追加 .png（如 .JPG.png）
```

支持 `PINHOLE`、`SIMPLE_PINHOLE`、`SIMPLE_RADIAL`、`RADIAL`、`OPENCV`、`OPENCV_FISHEYE`。未知相机模型会报错。保留世界坐标，不自动归一化或去畸变；默认使用 SfM 点及颜色初始化，KNN 距离初始化尺度；另支持 LiDAR PLY／KNN-PCA 初始化与独立天空，见 [使用说明](docs/lidar_sky.md) 和 [配置](configs/full.yaml)。`data.downsample` 在加载时同步缩放图像、内参与掩码。

配置中的 `data.path`、`output` 相对于 **YAML 所在目录** 解析；命令行覆盖也遵循此规则。建议 CLI 使用绝对路径。`data.images/sparse/masks` 相对于数据目录。

```bash
# 检查相机、图像、掩码及切分，不需要 GPU
scripts/run.sh geosungs inspect --config configs/full.yaml \
  --set data.path=/absolute/path/to/scene

# 针孔 SfM 基线：覆盖全量配置中的 LiDAR、Eval3D 和外观选项
scripts/run.sh geosungs train --config configs/full.yaml \
  --set data.path=/absolute/path/to/scene --set output=/absolute/path/to/run \
  --set train.strategy=default --set train.eval3d=false \
  --set init.source=sfm --set init.pca=false --set sky.enabled=false --set appearance.mode=off

# 原始鱼眼：UT + Eval3D + MCMC；160° 有效 FOV
scripts/run.sh geosungs train --config configs/full.yaml \
  --set data.path=/absolute/path/to/scene --set output=/absolute/path/to/fisheye-run
```

可选掩码通过 `--set data.masks=masks` 指定，白色／非零代表有效。外部掩码与硬 FOV 掩码取交集。L1、PSNR 仅计有效像素，SSIM 仅计完整有效的 11×11 窗口。`data.test_every=8` 时按排序后的图像序号每 8 张留出一张；`data.test_every=0` 使用全部图像训练，并明确将评估标为 `train`。这是简单图像级切分，不是时间段或 rig 级切分。

`DefaultStrategy` 没有硬数量上限；`train.max_gaussians` 仅用于 MCMC。上游的 [3DGUT 文档](https://github.com/nerfstudio-project/gsplat/blob/28e794ca44a4c25ffc39175370c5ee7b38bfcc36/docs/3dgut.md)说明完整 3DGUT 使用 MCMC，训练入口也提示 Default 与 Eval3D 不兼容。框架只禁止 `eval3d=true + strategy=default`；不将该限制泛化为所有鱼眼投影。

## 曝光与颜色补偿

提供 `appearance.mode=off/global/global_local`，默认关闭。全局补偿含每图曝光／色度和相机共享渐晕，局部模式增加延迟开启的 9 通道网格。可在任何现有配置中开启，与 LiDAR 和天空兼容：

```bash
scripts/run.sh geosungs train --config configs/full.yaml \
  --set data.path=/absolute/path/to/scene \
  --set appearance.mode=global_local --set output=/absolute/path/to/exposure-run
```

示例见 [full.yaml](configs/full.yaml)，相机分组、评估和恢复边界见 [使用说明](docs/appearance.md)。不新增 CUDA 依赖；PLY 保留原始 Gaussian 颜色。

## 产物与恢复

每次运行写入新目录，拒绝覆盖非空目录：

- `config.yaml`、`environment.json`、`dataset.json`：有效配置、后端版本、相机和图像切分。
- `train.jsonl`、`eval.jsonl`：训练日志与逐次评估汇总。
- `stats.csv`：训练、检查点大小／资源统计、各评估分支指标。
- `eval/<step>/`：逐图 L1／PSNR／SSIM／LPIPS、对比图、误差图、前景深度／alpha 和文件清单；评估时 RGB 截断到 `[0,1]`。
- `checkpoints/step_*.pt`：前景／天空 Gaussian、优化器、策略、随机数和采样器状态，步数表示已完成更新次数。
- `sky.ply`：启用天空时额外导出的独立天空资产。
- `model.ply`：标准 Gaussian PLY，保持世界坐标，固定导出 SH 0 阶（DC 颜色）。

```bash
# 短跑仍保留 30000 步的原始学习率计划
scripts/run.sh geosungs train --config configs/full.yaml \
  --set data.path=/absolute/path/to/scene --set output=/absolute/path/to/short \
  --stop-after 100

# 恢复必须使用相同数据／模型／训练参数，并指定新的输出目录
scripts/run.sh geosungs train --config /absolute/path/to/short/config.yaml \
  --resume /absolute/path/to/short/checkpoints/step_000100.pt \
  --set output=/absolute/path/to/resumed

scripts/run.sh geosungs export \
  --checkpoint /absolute/path/to/resumed/checkpoints/step_030000.pt \
  --output /absolute/path/to/export.ply
```

检查点包含 Python 状态，只加载可信来源文件。恢复要求输入数据未变化；当前不会对全部图像内容计算哈希。CUDA 并行归约不承诺跨硬件逐位一致。

## 开发与验证

```bash
.venv/bin/ruff check src scripts
scripts/run.sh python scripts/smoke.py
```

冒烟脚本生成 4 视角、80 个 SfM 点的合成 COLMAP 场景，分别执行针孔 Default 和鱼眼 MCMC 的短训练，触发结构更新、评估、PLY 导出，并对照连续运行与断点恢复的参数。它检查工程连通性，不证明真实场景的收敛、性能或重建质量。日常修改不默认增加单元测试，见 [AGENTS.md](AGENTS.md)。

当前不含 viewer、多 GPU、LPIPS、数据预取／图像缓存或旧框架的自定义 CUDA 功能。下一阶段迁移计划见 [工程说明](docs/engineering.md)。

评估与导出的完整配置及命令见 [评估、统计与导出](docs/evaluation_export.md)。所有指标统一使用 masks 有效区域（与相机有效视域取交集），不按是否启用天空拆分指标。
