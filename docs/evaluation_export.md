# 评估、统计与导出

## 统一的有效区域

所有 raw／外观补偿指标在有效区域计算：`data.masks` 的非零像素与相机有效视域取交集（鱼眼默认 160°）。不读取 sky mask 来扣除评估区域；无论是否启用独立天空，都使用同一规则。未提供 `data.masks` 时使用相机有效视域。天空开启时，RGB 使用训练时的前景＋天空合成结果，但只在这个有效区域内评价；不额外提供“全图／去天空”两套指标。

- L1、PSNR：仅有效像素；PSNR 的 MSE 下限为 `1e-12`。
- SSIM：仅完全位于有效区域内的 11×11 高斯窗口。
- LPIPS：AlexNet 预训练网络及 LPIPS 权重，掩码外预测与 GT 都置黑，对空间距离图使用有效掩码加权并归一化。掩码外原图内容不影响结果，但卷积感受野仍存在掩码边界效应，也不能与旧版“置黑后全图平均”的数值直接比较。图像至少 64×64；不满足时明确报错，可关闭此项，不自动缩放。
- 评估前预测 RGB 截断到 `[0,1]`；外观补偿接收未截断渲染值，完成补偿后再截断计分。
- 总结为各图指标的算术平均，`aggregation: image_mean`；同时记录每张图和总计的有效像素数。
- 外观分支沿用现有规则：训练图可使用已训练的帧参数；验证图只使用共享的相机暗角，不拟合验证 GT。

```yaml
data:
  masks: masks
  use_test_split: false  # 全部图参与训练
  test_every: 8          # 按图像名排序，第 1、9、17…张参与训练集评估

train:
  eval_steps: [3000, 7000]  # 完成的更新次数，不是从零开始的索引
  save_steps: [3000, 7000, 30000]  # 明确指定检查点与前景 PLY 保存步数

evaluation:
  lpips: true
  artifacts: true
  artifact_views: 0  # 保存所有评估图，支持完整浏览；正数限制图片数
  artifact_queue: 2
  artifact_workers: 2
  png_compress_level: 1  # 无损，较低压缩级别减少 CPU 时间，但文件可能增大
  depth_max: 100.0  # 深度灰度图上限，世界坐标单位；不改变保存的原始深度
```

`use_test_split: true` 配合 `test_every: 8` 表示每 8 张留出一张，主评估标记为 `val`。启用外观补偿时，额外评估固定的训练图子集，数量由 `appearance.eval_train_views` 控制。`test_every: 0` 时主评估是全部训练图，标记 `train`，不是泛化指标。`use_test_split: false` 时全部图参与训练，`test_every` 只控制训练图评估采样间隔（允许 1，即全部）。

`train.eval_steps` 和 `train.save_steps` 分别指定评估与检查点保存步数，两者独立。只在完成指定更新次数时执行，训练末步或 `--stop-after` 不隐式追加；需要末步检查点时将该步写入 `save_steps`。空列表 `[]` 关闭对应操作，不接受 `null`。恢复训练只执行恢复点之后的指定步数。省略字段时两者默认均为 `[7000, 30000]`；步数必须位于 `1..train.steps`。训练结束的 PLY 导出保留。每个 `save_steps` 步数除检查点外还导出前景 PLY 到 `ply/step_<步数>.ply`（见下节）。

LPIPS 默认开启，首次运行可能由 torchvision 下载 AlexNet 权重至 Torch Hub 缓存；LPIPS 标定权重由 lpips 包提供。`evaluation.lpips: false` 可禁用感知指标；`evaluation.artifacts: false` 只保留指标和清单，跳过图片和深度渲染。

续训允许修改评估／检查点保存步数、评估产物／指标选项及抽样间隔，但必须保持实际训练图成员和顺序不变。例如旧配置 `test_every: 0` 可以改成 `use_test_split: false, test_every: 8` 后续训；已留出的验证图不能借此加入训练。续训仍必须使用新的输出目录。

## 产物

- 结构化时间序列只写 `stats.csv`，不再重复生成训练／评估 JSONL。终端与 `runtime.log` 供人阅读。
- `stats.csv` 追加训练、检查点与评估记录：step、split、branch、图像／高斯数量、指标、耗时、峰值显存、检查点文件大小；额外字段放在 details JSON。同一步导出的前景 PLY 路径与大小作为 `ply`、`ply_bytes` 记在该检查点记录的 details 中。评估每个外观分支单独一行。恢复到新目录后只记录续训区间，原目录不改动。显存为当前进程的累计分配峰值，时间是当前训练／评估调用的墙钟时间。
- 直接用浏览器打开 `eval/index.html`，按步数选择报告。报告无需网络或 HTTP 服务；复制整个 eval 目录仍可浏览。
- `eval/<step>/index.html` 集中显示总体指标和 L／R 缩略图分组，支持按原图名搜索、按 PSNR／LPIPS 排序。点击图像可并排或滑动对比 GT 与渲染、切换补偿分支、查看误差图，支持上一张／下一张及键盘左右键、原始像素尺寸滚动查看。
- 每张图显示原图相对名称、完整来源路径、相机编号和逐分支指标。分组优先识别原图路径中的 L／R，其次识别文件名末尾的 `-L`／`-R` 或 `_L`／`_R`；无法识别时明确按 `camera_<id>` 分类，不猜测左右镜头。
- 产物按 `images/<镜头>/<原图相对路径>/` 保存，路径已有同名镜头前缀时不重复。例如 `L/xxx-L.JPG` 对应 `images/L/xxx-L.JPG/`，目录内含 `comparison.png`、各分支 PNG、误差图及 `thumbnail.jpg`。浏览报告无需逐个打开文件。
- `metrics.json` 保存汇总与逐图指标，`manifest.json` 记录图像来源和对应产物路径。额外训练图子集有独立报告，由评估记录入口访问。
- 误差图为 RGB 平均绝对误差，蓝到红，固定在 0.25 饱和。掩码外统一黑色。
- 前景深度／alpha 及 geometry NPZ 保留在各图目录；深度不含天空，单位为世界坐标单位。NPZ 的无效区域或 alpha≤1e-8、非有限深度置零，不应将零值作为测量深度。
- 缩略图及上一张／下一张只包含保存了 GT 和当前分支渲染图的视图，限制 `artifact_views` 时不显示空白卡片。页面分别显示对比图数量和全部评估图数量；总体指标始终基于全部评估图。底部可展开完整逐图指标（含未保存图片的视图），支持相同的筛选、分支与排序条件，悬停原图名称可查看来源和相机编号。
- `artifacts: false` 时报告保留总体与逐图指标，并提示未保存对比图。`artifact_views` 默认 0 保存所有评估图，正数仅限制图片产物数量。

后台默认两个 CPU 写图线程，运行中和排队的任务总数由 `artifact_queue` 限制；实际并发数为 `min(artifact_workers, artifact_queue)`。队列满时阻塞提交，评估结束等待全部写入并传播异常。PNG 默认无损压缩级别 1，像素内容和指标不变，代价是文件可能增大；NPZ 仍使用原有压缩。`artifact_workers: 1, png_compress_level: 6` 可恢复原写图设置。结束日志记录主线程等待写图的总时间（含队列满和末尾等待），以及可重叠的写图任务累计时间；后者不能与评估墙钟时间相加。对应数值保存在 metrics.json 和 stats.csv 的 details 中。不会把整个评估集的图像留在内存里。同一步需要保存检查点时，仍先保存再评估。CPU 解码按 `data.workers` 和 `data.prefetch` 有界预取；`workers=0` 保留同步路径。需要图片产物的视角一次渲染 RGB＋前景深度，复用 RGB 计分；有天空时再按原规则合成天空。`artifact_views: 0` 保留全部产物，正数只限制保存图片数量，所有选中的评估图仍计算全部指标。

可独立重新评估检查点，使用其中记录的配置和切分，不修改原训练目录：

```bash
scripts/run.sh geosungs evaluate --checkpoint runs/example/checkpoints/step_030000.pt --output runs/example-evaluation
```

输出目录必须不存在，需要 GPU；输出 `source.json` 记录检查点来源及有效配置。终端和 `runtime.log` 输出初始化阶段、完成张数／速度／ETA，以及 raw 和补偿分支指标表。

独立评估支持 `--set evaluation.artifact_views=8` 等 `evaluation.*` 覆盖。旧的全训练图检查点可加 `--set data.use_test_split=false --set data.test_every=8` 只评估每八张中的一张。不得通过覆盖改变检查点原来的训练成员，以免改变训练／验证含义或使外观帧参数错位。

## SH 0 阶 PLY

训练只接受 SH 0 阶，导出也固定为 0 阶，无导出 SH 参数。PLY 包含位置、DC、opacity logit、log scale、归一化 WXYZ 四元数，不写高阶 SH，不烘焙逐帧曝光／网格补偿。二进制小端标准 Gaussian PLY 可供 SuperSplat 等查看器读取。历史高阶检查点明确拒绝导出，不静默丢弃高阶颜色。

训练结束继续自动输出 `model.ply` 和可选的 `sky.ply`。另外每个 `train.save_steps` 步数在保存检查点后导出同状态的前景 PLY 到 `ply/step_<步数>.ply`；这是标准前景文件，不含天空，也不烘焙外观补偿。该步同时出现在保存步数列表和末步时，`model.ply` 仍照常写出，两者内容相同、路径不同。手动导出无需 GPU：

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
