# 曝光和颜色补偿

已移植旧工程的纯 PyTorch 组合模型，提供 `off`、`global`、`global_local` 三种互斥模式，默认 off。没有引入外部 PPISP 包、可训练 CRF/controller 或新的 CUDA 扩展。可以配合 SfM、LiDAR、天空、Default 或 MCMC 使用。

## 补偿链

```text
前景＋天空原始 RGB
  → 每训练图曝光
  → 相机组共享的 RGB 渐晕
  → 每训练图 PPISP 色度变换 → [0,1] 截断
  → 可选 (x,y,亮度) 局部网格：1 曝光＋8 色度参数 → [0,1] 截断
  → 原有 FOV／有效掩码下的图像损失
```

保留旧公式、渐晕正则、全局曝光／色度的跨训练图零均值投影、局部网格的逐图逐通道零均值投影，以及整个网格表的平方 TV。网格不是 12 参数 RGB 仿射 Bilateral Grid。天空 alpha 约束及 Gaussian 正则继续作用于原始几何参数。

参数更新前检查梯度有限性，初始化／恢复／更新后检查参数有限性；不会仅靠旧公式内部的 `nan_to_num` 隐藏异常。单张训练图会提示：零均值投影将其全局曝光／色度固定为零。

## 配置

[全量配置](../configs/full.yaml)。也可以在任意现有 YAML 中增加：

```yaml
appearance:
  mode: global_local
  lr: 0.002
  grid_lr: 0.002
  grid_shape: [16, 16, 8]
  grid_start: 1000
  warmup: 500
  tv_weight: 10.0
  camera_groups: {}
  eval_train_views: 8
```

- `off`：不创建补偿模型，使用原有图像损失和导出。
- `global`：仅全局曝光／色度／渐晕，不分配网格。
- `global_local`：两级补偿。`grid_start` 使用零起始 step，因此 1000 对应日志中第 1001 次更新；若总步数不超过该值，网格整轮不更新。
- 全局和局部使用独立 Adam，线性 warmup 后指数衰减到基础 LR 的 1%；局部调度只在网格开启后推进。短训练自动缩短 warmup，与旧公式一致。
- `grid_shape` 每个维度至少 2。float32 参数＋梯度＋两个 Adam 矩约 288 KiB/图（默认尺寸），不含渲染／插值中间量。
- 为兼容 PyYAML，`mode: off`／`--set appearance.mode=off` 会正规化为关闭；写 `mode: "off"` 也可。

## 相机分组与稳定索引

默认按 COLMAP `camera_id` 共享渐晕。曝光、色度和网格各自按训练图存储，不把同编号 L/R 图像绑在一起。若多个 COLMAP 相机属于同一个物理镜头，可显式配置完整映射：

```yaml
appearance:
  mode: global_local
  camera_groups: {1: left, 2: right, 3: left}
```

映射必须恰好覆盖所有注册视图使用的相机 ID，每个组都必须有训练视图；否则启动时报错。不会按文件名猜测左右镜头。`geosungs inspect`、`dataset.json` 和 `appearance.json` 会给出相机组和有序训练图映射。恢复时严格比较映射及配置，防止参数绑定到错误图像。

## 评估、日志和导出

原有 `psnr/ssim/l1` 仍表示原始渲染。评估的 `appearance` 字段明确区分：

| 分支 | 使用范围 | 内容 |
| --- | --- | --- |
| `global` | 训练图 | 本图曝光／色度＋共享渐晕 |
| `global_local` | 训练图、组合模式 | 全局＋局部网格；网格未开启时等于 global |
| `shared_vignetting` | 留出图 | 仅所属相机组的渐晕 |

留出图不会创建或拟合专属曝光／网格，也不会使用 GT 估计补偿。留出集模式下额外均匀抽取最多 `eval_train_views` 张固定训练视图，输出到 `eval/<step>/train/`；`eval.jsonl` 的 `training_sample` 单独记录其汇总，避免混入验证指标。全图训练模式直接评估训练图。对比 PNG 的列顺序写在每图 `columns` 中：GT、raw、随后各补偿分支。

训练日志 `psnr` 是当前采样图的原始渲染 PSNR，`appearance_psnr` 是补偿结果；另外记录 mode、实际使用的全局／网格 LR、网格启用状态、渐晕正则、加权 TV 和有效像素上的输出饱和通道比例。`loss` 是补偿图像损失加各项正则。

PLY 仍导出原始前景／天空 Gaussian，逐图补偿不烘焙进 PLY。现已加入 LPIPS；所有分支统一为 masks 有效区域指标，不提供独立“去天空”指标，详见 [评估与导出](evaluation_export.md)。训练补偿指标提升本身不能证明几何或原始模型质量提升。

## 检查点和恢复

检查点版本 3 增加 appearance 子状态（版本 1），保存全局／网格权重、两个优化器与调度器、相机／图像映射和更新计数。按绝对 step 推导网格开启状态，并核对恢复计数；旧 v1/v2 无补偿检查点仍支持在 off 模式下恢复。恢复必须使用同一配置，仅输出目录可以改变。PLY 导出不依赖恢复补偿模型。

## 验证范围

2026-09-18 在 RTX 4090 上完成：

- 组合模式：双相机、针孔 Default／鱼眼 UT + Eval3D + MCMC、LiDAR PCA＋天空、6 步训练和实际增密。网格 step 3 开始，分别从完成第 3 步和第 4 步的检查点恢复，权重、计数、几何及原始指标对照通过。产物 `runs/smoke-ufb990v0/`。
- 仅全局：全图训练，无网格状态；针孔／鱼眼短训练与恢复通过。产物 `runs/smoke-shr4ynlj/`。
- 默认 off：针孔／鱼眼基线回归通过，产物 `runs/smoke-bk8proa2/`。
- 开启前后恢复的原始及补偿逐图指标通过数值对照；PLY DC 与原始 Gaussian 参数逐位相同。
- 有针对性地验证训练图参数发生更新和零均值、网格未开启时不更新、留出图不受训练图曝光／网格篡改影响。旧数学模块与移植模块在一组非零参数 CPU 输入上的输出、输入和参数梯度逐位一致。

使用已有冒烟入口复现，不新增单元测试套件：

```bash
scripts/run.sh python scripts/smoke.py --lidar-sky --appearance global_local
scripts/run.sh python scripts/smoke.py --appearance global --all-train
scripts/run.sh python scripts/smoke.py
```

这些是工程连通性和状态恢复检查，尚未完成真实场景质量／性能对比。第三方公式来源和许可见 [NOTICE](../licenses/NOTICE-exposure.md)。
