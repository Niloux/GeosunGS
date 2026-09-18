# LiDAR 初始化与独立天空

这两个模块可分别启用：`init.source=lidar` 不要求天空；`sky.enabled=true` 也可配合 SfM 初始化。原有 baseline／fisheye 配置默认不启用它们。

## 数据约定

```text
scene/
  images/                 # 原始图像
  sparse/0/               # COLMAP 相机和位姿；LiDAR 模式允许 points3D 为空
  lidar.ply               # 已对齐到 COLMAP 世界坐标系的彩色点云
  sky_masks/              # 与 images 相同相对路径，扩展名换成 .png 或原文件名追加 .png（如 .JPG.png）
  masks/                  # 可选：额外有效区域掩码
```

LiDAR 支持 ASCII／二进制 PLY，要求 `vertex` 中存在有限的 `x/y/z` 和 uint8 `red/green/blue`，至少 4 点。不自动缩放、配准、居中、丢点或猜测颜色范围；无颜色／浮点颜色需显式预处理。PLY 路径相对于 `data.path`，也可使用绝对路径。相机、图像和 SfM 输入文件保持不变。

天空掩码非零表示天空，零表示非天空；其原始尺寸必须与图像一致。训练分辨率下采用最近邻缩放，再与 FOV 和有效区域掩码取交集。每个注册视图都必须有对应掩码，可以是全黑；训练集整体必须至少有有效天空像素。鱼眼默认 FOV 仍为 160°。

## LiDAR 初始化

- `init.source: lidar`：用 PLY 位置与颜色替代 SfM 点作为前景 Gaussian 起点。
- `init.pca: false`：使用近邻距离建立各向同性尺度。
- `init.pca: true`：分块查询 KNN 并对局部协方差做 PCA。可靠平面采用表面朝向、切向尺度与压缩后的法线厚度；非平面和退化邻域回退为各向同性尺度、单位旋转。
- 默认邻居数 24，平面性阈值 0.30，曲率阈值 0.10，法线尺度比例 0.25，对齐旧工程参数。保留原始点位置，不将其投影到估计平面。
- 查询和特征分解按 `chunk_size` 分块，避免一次生成整个点云的 N×K 邻域数组。

`initialization.json` 记录来源、点数与 PCA 接受数量；首次初始化的 `lidar_surface_priors.npz` 保存局部平面中心、法线、置信度、邻域半径和接受标记。该 sidecar 属于初始 LiDAR 点，不与训练增密后的 Gaussian 行号一一对应；恢复训练沿用检查点模型，不重新做 PCA。当前没有持续的 LiDAR 几何监督。

## 天空模型和监督

天空是独立的 Fibonacci 半球 Gaussian 集合，中心放在输入相机中心的均值，`sky.up_axis` 指定世界上方向（`+x/-x/+y/-y/+z/-z`），半径使用原始世界单位。没有自动推断重力；默认 `+z`，需要与数据坐标约定一致。半径必须大于初始前景／相机相对球心的最大距离。

天空的位置、尺度、旋转和透明度固定，仅优化 SH 颜色。它不参与 Default/MCMC 增密、重定位、剪枝或前景的透明度／尺度正则，也不计入 `train.max_gaussians`。前景和天空统一采用 `model.sh_degree: 0`，仅 DC 颜色参与优化，没有高阶 SH；0 阶下不执行阶数递增。

前景与天空分别通过同一相机模型渲染，再按下式合成：

```text
RGB = foreground_RGB + (1 - foreground_alpha) × sky_RGB
```

图像损失监督有效区域内的合成结果；额外的 `sky.alpha_weight × mean(foreground_alpha[sky_mask])` 抑制天空区域的前景遮挡。这沿用旧工程的合成和天空 alpha 约束，并非只在天空区域才渲染天空。天空每次优化器更新后，将 DC 对应的 RGB 投影到 `[1/255, 1]`（与旧工程范围一致）；直接原地限制 DC，保留 Adam 参数对象及动量，不修改前景颜色或天空几何。初始化／恢复时也执行该投影，因此旧检查点中越界的天空 DC 会在继续训练前修正。该约束作用于补偿前的单个天空高斯颜色，不能保证 alpha 合成后的像素亮度下限或曝光补偿后的输出范围。评估可视化仍截断到 `[0,1]`。

检查点版本 2 保存天空所有参数及颜色优化器状态；版本 1 的无天空检查点仍可读取和恢复。`train.jsonl` 增加 `sky_gaussians` 和 `sky_alpha_loss`，评估图和指标使用合成结果。

## 使用

```bash
scripts/run.sh geosungs inspect --config configs/full.yaml \
  --set data.path=/absolute/path/to/scene --set sky.enabled=true --set data.sky_masks=sky_masks

scripts/run.sh geosungs train --config configs/full.yaml \
  --set data.path=/absolute/path/to/scene \
  --set sky.enabled=true --set data.sky_masks=sky_masks \
  --set output=/absolute/path/to/new-run

# 只使用 LiDAR，不启用天空
scripts/run.sh geosungs train --config configs/full.yaml \
  --set data.path=/absolute/path/to/scene \
  --set init.source=lidar --set init.pca=true --set sky.enabled=false \
  --set output=/absolute/path/to/new-run
```

结束时生成 `model.ply`（前景）和 `sky.ply`（天空）。它们是独立资产；简单合并 PLY 不保证重现训练时的分层 alpha 合成。导出检查点中的天空：

```bash
scripts/run.sh geosungs export --checkpoint /path/to/checkpoint.pt \
  --component sky --output /path/to/sky.ply
```

## 验证

```bash
# 无需 CUDA 编译：数据、PCA、掩码、冻结几何与保存恢复检查
scripts/run.sh python scripts/smoke.py --lidar-sky --cpu-only

# CUDA 扩展编译完成后：针孔／鱼眼短训练、前景增密、天空梯度、评估、双 PLY、恢复对照
scripts/run.sh python scripts/smoke.py --lidar-sky
```

CPU 冒烟使用彩色 ASCII／二进制 PLY、平面与退化点、空 SfM 点集、天空／有效区域掩码。GPU 和真实场景质量验证应单独报告，不能由这些 CPU 检查推断。

### 2026-09-18 GPU 验证结果

RTX 4090、PyTorch 2.7.1 cu128，gsplat 完整通道构建（含工程说明中的两处 CUDA event API 修复）已完成。

- 无天空基线：针孔 Default 和鱼眼 UT + Eval3D + MCMC 均通过 6 步合成训练、结构更新、评估、PLY 和恢复对照；产物 `runs/smoke-yxzmhu2h/`。
- LiDAR + PCA + 天空：两条路径均通过，前景点数分别从 96 增长至 288／105，天空始终为 128；天空几何保持不变，颜色确实更新。前景／天空 PLY 全部字段有限，点数与检查点一致；产物 `runs/smoke-1dzb7p7e/`。
- 恢复检查比较采样／CUDA 随机状态、Gaussian 位置／尺度／透明度／SH、实际协方差及逐图指标。近球形 Gaussian 的旋转不唯一，Eval3D 重复完整训练也存在四元数差异，因此不对该原始参数作严格相等要求；几何和指标仍使用数值容差检查。

这些是小型合成场景的工程验证，不代表真实数据上的质量收益、长时间收敛或性能结论。

当前项目固定使用 SH 0 阶的配置，因此天空每步截断是每个高斯 RGB 的范围约束。启用天空的训练／恢复要求 `model.sh_degree: 0`，高阶天空会明确报错；历史高阶检查点仍可读取，但当前 SH0 导出明确拒绝高阶模型，不会自动丢弃高阶颜色。

SH 0 阶专项验证：`runs/smoke-xoewnqbo/` 的针孔／鱼眼 LiDAR＋天空＋组合曝光短训练、开启前后恢复通过；前景和天空检查点的高阶参数均为空，两个 PLY 均不含高阶 SH 字段。
