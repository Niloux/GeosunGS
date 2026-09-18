# 评估、统计与导出

## 统一的有效区域

所有 raw／外观补偿指标统一标记 `region: mask_valid`：`data.masks` 的非零像素与相机有效视域取交集（鱼眼默认 160°）。不读取 sky mask 来扣除评估区域；无论是否启用独立天空，都使用同一规则。未提供 `data.masks` 时使用相机有效视域。天空开启时，RGB 使用训练时的前景＋天空合成结果，但只在这个有效区域内评价；不额外提供“全图／去天空”两套指标。

- L1、PSNR：仅有效像素；PSNR 的 MSE 下限为 `1e-12`。
- SSIM：仅完全位于有效区域内的 11×11 高斯窗口。
- LPIPS：AlexNet 预训练网络及 LPIPS 权重，掩码外预测与 GT 都置黑，对空间距离图使用有效掩码加权并归一化。掩码外原图内容不影响结果，但卷积感受野仍存在掩码边界效应，也不能与旧版“置黑后全图平均”的数值直接比较。图像至少 64×64；不满足时明确报错，可关闭此项，不自动缩放。
- 评估前预测 RGB 截断到 `[0,1]`；外观补偿接收未截断渲染值，完成补偿后再截断计分。
- 总结为各图指标的算术平均，`aggregation: image_mean`；同时记录每张图和总计的有效像素数。
- 外观分支沿用现有规则：训练图可使用已训练的帧参数；验证图只使用共享的相机暗角，不拟合验证 GT。

```yaml
data:
  masks: masks
  test_every: 0  # 不留出测试集：所有图训练，并评估全部训练图

evaluation:
  lpips: true
  artifacts: true
  artifact_queue: 2
  depth_max: 100.0  # 深度灰度图上限，世界坐标单位；不改变保存的原始深度
```

`test_every: 8` 表示每 8 张留出一张，主评估标记为 `val`。启用外观补偿时，额外评估固定的训练图子集，数量由 `appearance.eval_train_views` 控制。`test_every: 0` 时主评估是全部训练图，标记 `train`，不是泛化指标。

LPIPS 默认开启，首次运行可能由 torchvision 下载 AlexNet 权重至 Torch Hub 缓存；LPIPS 标定权重由 lpips 包提供。`evaluation.lpips: false` 可禁用感知指标；`evaluation.artifacts: false` 只保留指标和清单，跳过图片和深度渲染。

## 产物

- `train.jsonl`、`eval.jsonl` 保留现有接口。
- `stats.csv` 追加训练、检查点与评估记录：step、split、region、branch、图像／高斯数量、指标、耗时、峰值显存、检查点文件大小；额外字段放在 details JSON。评估每个外观分支单独一行。恢复到新目录后只记录续训区间，原目录不改动。显存为当前进程的累计分配峰值，时间是当前训练／评估调用的墙钟时间。
- `eval/<step>/metrics.json` 包含逐图指标及汇总；`manifest.json` 记录掩码语义、可视化范围和每张图对应的文件。
- `000000.png`：带标签的 GT／raw／外观补偿拼图；另存各分支 PNG 和误差图。掩码外统一黑色；误差图为 RGB 平均绝对误差，蓝到红，固定在 0.25 饱和。
- `*_mask.png`：实际评估掩码。
- `*_depth.png`、`*_alpha.png`：前景预期相机深度和前景 alpha 灰度图。深度不含天空层，便于检查前景几何；这不是深度准确度评价。
- `*_geometry.npz`：float32 depth／alpha 和 bool mask；掩码外置零，alpha≤1e-8 或非有限深度置零。不要将零值当作测量深度。

后台只有一个 CPU 写图线程，待处理任务数量由 `artifact_queue` 限制；队列满时阻塞提交，评估结束等待全部写入并传播异常。不会把整个评估集的图像留在内存里。检查点仍在评估前保存。

可独立重新评估检查点，使用其中记录的配置和切分，不修改原训练目录：

```bash
scripts/run.sh geosungs evaluate --checkpoint runs/example/checkpoints/step_030000.pt --output runs/example-evaluation
```

输出目录必须不存在，需要 GPU；输出 `source.json` 记录检查点来源及配置。

## SH 0 阶 PLY

训练只接受 SH 0 阶，导出也固定为 0 阶，无导出 SH 参数。PLY 包含位置、DC、opacity logit、log scale、归一化 WXYZ 四元数，不写高阶 SH，不烘焙逐帧曝光／网格补偿。二进制小端标准 Gaussian PLY 可供 SuperSplat 等查看器读取。历史高阶检查点明确拒绝导出，不静默丢弃高阶颜色。

训练结束继续自动输出 `model.ply` 和可选的 `sky.ply`。手动导出无需 GPU：

```bash
scripts/run.sh geosungs export --checkpoint runs/example/checkpoints/step_030000.pt --output exports/model.ply
scripts/run.sh geosungs export --checkpoint runs/example/checkpoints/step_030000.pt --component sky --output exports/sky.ply
scripts/run.sh geosungs export --checkpoint runs/example/checkpoints/step_030000.pt --component combined --output exports/combined.ply
# 可选世界坐标 AABB，以高斯中心是否在框内选点，不修改保留点的几何
scripts/run.sh geosungs export --checkpoint runs/example/checkpoints/step_030000.pt --bounds -5 -5 -2 5 5 4 --output exports/roi.ply
```

手动导出同时写 `<output>.json`，包含来源、step、组件、选框、数量和 SH 阶数。拒绝覆盖已有文件，空选区明确报错。combined 要求检查点包含天空，拼接两层 Gaussian 仅用于查看，不能保证复现训练时固定前景／天空分层 alpha 合成。

## 旧版 SuperSplat 局部消融的含义

本次按用户决定暂缓移植该工具。旧工具选取局部圆柱区域，生成四份对照 PLY：原始、限制高斯长宽比、按 LiDAR 局部平面对齐、组合清理（还可能删点）。用于判断针状、漂浮或重影伪影是否与形状／几何偏离有关。只改导出副本，不更新训练检查点，也不代表修改后的几何已经通过质量验证。普通 ROI 导出只是选点，和这种几何消融不同。

旧目录历史统计文件格式转换不接入新训练运行；旧工具继续可在旧项目中使用。

## 当前验证

- GPU 合成针孔 Default／鱼眼 UT + Eval3D MCMC，6 步 LiDAR＋天空＋global_local 训练及恢复：留出集 `runs/smoke-x057cpf3/`，全训练集 `runs/smoke-ctlsxcuu/`。
- 全训练集冒烟检查 CSV、逐图有效像素数、LPIPS 有限值、图片／清单存在、深度与 alpha 的无效区域归零。
- 同一 masks 的关闭天空全训练集短跑通过；独立检查点评估与训练时各分支指标一致。
- 掩码外 RGB 扰动不改变四项指标，LPIPS 初始化不推进训练 RNG。
- CPU 导出的合并／天空／局部选区点数及 DC 字段、无高阶字段、拒绝覆盖和空选区行为通过。

以上是工程连通性验证，未验证真实场景质量或 SuperSplat UI 的实际导入显示。
