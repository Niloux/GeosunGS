# 增密策略：default、MCMC 与 ADC

`train.strategy` 三选一。它们决定「什么时候复制／分裂／剪枝 Gaussian」，与损失、外观补偿、天空和导出无关。

| 策略 | 增密信号 | 与 Eval3D（3DGUT 3D 响应） | 数量上限 | 实现位置 |
| --- | --- | --- | --- | --- |
| `default` | 屏幕空间 2D 均值梯度 `info["means2d"].grad` | **不兼容** | 无硬上限 | 上游 gsplat `DefaultStrategy` |
| `mcmc` | 不透明度采样重定位 + 位置噪声 | 兼容 | `train.max_gaussians` | 上游 gsplat `MCMCStrategy` |
| `adc` | 3D 位置梯度 `params["means"].grad`（可选屏幕尺寸分支） | 兼容 | `train.max_gaussians` | 本项目 `strategy.py`（3dgrut `GSStrategy` 移植） |

## 为什么 default 不能配 Eval3D

不是本项目的保守限制，是上游接口冲突：

1. 上游 `DefaultStrategy.step_pre_backward` 对 `info["means2d"]` 调 `retain_grad()`，增密判据读 `info["means2d"].grad`，即高斯在**像平面**上的梯度。
2. Eval3D 渲染路径调用的是 `rasterize_to_pixels_eval3d(means=..., quats=..., scales=..., ...)`，签名里没有 `means2d`；响应按世界空间射线计算。`meta["means2d"]` 只是 UT 投影出来供分块求交使用，渲染损失不流经它，backward 之后该梯度为空。
3. `absgrad` 在 Eval3D 下被上游显式关闭（`if absgrad and not with_eval3d`）。

因此 `train.eval3d: true` 只接受 `mcmc` 或 `adc`（`config.py` 校验）。

UT 投影与 Eval3D 是两件事：`with_ut=True, with_eval3d=False`（UT 处理畸变、响应仍在 2D 像平面）时 `means2d` 梯度存在，`default` 机制上可跑；这条路径与 Eval3D 的差别是像平面边缘的线性化近似。本项目的三种组合都通过 `train.eval3d` 与相机模型决定，不要互相泛化。

## ADC 的实现

`src/geosungs/strategy.py` 的 `GSStrategy`，逐条对应 3dgrut `threedgrut/strategy/gs.py`：

- **梯度缓冲**：`step < refine_stop` 时每步把 `params["means"].grad` 的二范数累加到 `grad_norm_accum`，除以该 Gaussian 被看到的视图数 `grad_norm_denom`；`train.distance_weighted_grad: true`（默认，贴近 3dgrut）时乘相机距离。
- **可见性**：用 `info["radii"] > 0`（UT 投影在 Eval3D 路径同样返回）；没有 radii 时退回 3dgrut 的 `grad != 0` 代理。
- **复制／分裂**：梯度均值 ≥ `clone_grad_threshold` 且最大尺度 ≤ `relative_size_threshold × 场景尺度` → 复制；梯度均值 ≥ `split_grad_threshold` 且尺度更大 → 分裂成 2 个（沿自身旋转轴采样偏移，尺度除以 1.6）。复制出来的 Gaussian 不在同一趟里再分裂。
- **剪枝**：`sigmoid(opacities) < prune_opacity` 即删除。
- **不透明度重置**：每 `reset_every` 步把不透明度在 sigmoid 空间压到不超过 `reset_opacity`，并清空该参数的优化器状态（3DGS 的 opacity reset）。
- 参数与优化器状态的增删改由 gsplat 上游的 `gsplat.strategy.ops.duplicate / split / remove / reset_opa` 完成，与 `DefaultStrategy` 共用同一套实现。
- 调度以**从零计数**的 `step` 判断：`refine_start < step < refine_stop` 且 `step % refine_every == 0` 时增密／剪枝；`step > 0`、`step < refine_stop` 且 `step % reset_every == 0` 时重置。日志里的步数是完成次数（`step + 1`）。

- **屏幕尺寸分支**（可选，`refine_scale2d_stop_iter > 0` 时生效）：`info["radii"]` 在 Eval3D 路径同样可用，按图像长边归一后，屏幕半径 > `grow_scale2d` 的 Gaussian 也参与分裂（屏幕尺寸优先于复制），> `prune_scale2d` 的直接剪枝。它描述的是鱼眼边缘的 footprint，比 3D 尺度更准；缓冲区是「上次增密以来的最大值」，每次增密后清零。`refine_scale2d_stop_iter: 0` 关闭（gsplat 默认）。
- **数量上限**：`train.max_gaussians` 对 ADC 同样生效。候选数（复制 + 分裂）超过剩余额度时，按梯度均值从高到低只保留额度内的候选，其余本轮不增密；已在额度之上（例如续训自更大的检查点）时本轮只剪枝不增密。触发时额外打印一行 `ADC 数量上限 | step=... | 候选=... | 上限=...`。

与 3dgrut 的有意差异：

- 增密与剪枝共用 `train.refine_every`（3dgrut 的默认是增密 300 步一次、剪枝 100 步一次）。
- 分裂个数固定为 2（3dgrut 的 `densify.split.n_gaussians` 可调），因为 gsplat 的分裂算子写死了 2。
- 3dgrut 的相机法向尺度剪枝和权重剪枝没有移植；两者在 3dgrut 里默认也是关闭的，且权重剪枝依赖一个当前 3dgrut main 里没有写入方的缓冲区。
- 屏幕尺寸分支和数量上限是本项目在 gsplat 公式上补的（3dgrut 没有）。与 gsplat 的差别是：被屏幕尺寸判为分裂的 Gaussian 不会在同一轮里又被复制。
- 可见性来源不同（见上），分母因此比 3dgrut 更精确。

## 使用与调参

配置见 `configs/adc.yaml`（其余字段与 `configs/mcmc.yaml` 保持一致，便于对比）：

```bash
scripts/run.sh geosungs train --config configs/adc.yaml \
  --set data.path=/absolute/path/to/scene --set output=/absolute/path/to/adc-run
```

- `train.clone_grad_threshold` / `split_grad_threshold` 的默认值取自 3dgrut，但那里的量纲是「3D 梯度范数 × 相机距离」，与 `default` 策略的屏幕空间阈值**不可互换**，换数据集或换 `distance_weighted_grad` 时必须重新标定。
- ADC 的增减由 `train.max_gaussians` 约束（与 MCMC 同一个字段）。增密期间仍请关注显存、单步耗时和 `ply/step_*.ply` 的体积；`relative_size_threshold`、`prune_opacity`、`prune_scale2d` 和 `reset_every` 是主要的结构约束手段。
- 屏幕尺寸分支在 `configs/adc.yaml` 里默认关闭（`refine_scale2d_stop_iter: 0`），这样第一轮 ADC 结果与 3dgrut 原版可比。要单独看它对鱼眼边缘的作用，加 `--set train.refine_scale2d_stop_iter=15000`（或写进配置）再跑一轮。上游 gsplat 也把它默认关着：这一支来自官方 3DGS 代码里实际未生效的屏幕尺寸剪枝，`grow_scale2d` / `prune_scale2d` 的取值要按自己的分辨率验证，别直接照搬。
- 每次增密／剪枝会写一行 `ADC | step=... | 复制／分裂／剪枝／Gaussian` 日志，触及 `max_gaussians` 时再多一行 `ADC 数量上限 | ...`，两者都可与 `stats.csv` 的 `gaussians` 列对照。
- 梯度缓冲存在 `strategy_state` 里，随检查点保存与恢复。续训换成另一种策略时，检查点里不适用的状态会被忽略并打印警告，因此可以跑通，但那不是同一条训练轨迹，不能当作同一实验的延续。

参考上游：3dgrut commit `7397cc9` 的 `threedgrut/strategy/{base,gs}.py`、`configs/strategy/gs.yaml`、`configs/apps/colmap_3dgut.yaml`（3DGUT 默认就用 GSStrategy）。gsplat 侧对照 `gsplat/strategy/{default,ops}.py` 与 `gsplat/rendering.py` 的 eval3d 分支。
