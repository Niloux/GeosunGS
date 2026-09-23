# GeosunGS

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

完整配置模板见 [configs/adc.yaml](configs/adc.yaml)，包含当前所有配置字段及中文注释，目前是 G203 展厅 ADC 训练配置（LiDAR PCA、Eval3D、组合曝光补偿、训练集抽样评估）。其他场景使用前修改数据和输出路径。

```text
scene/
  images/                 # 原始图像，尺寸必须与 COLMAP 相机一致；支持子目录
  sparse/0/               # cameras、images、points3D，COLMAP bin 或 txt
  masks/                  # 可选；对应 images 相对路径，扩展名换成 .png 或原文件名追加 .png（如 .JPG.png）
```

支持 `PINHOLE`、`SIMPLE_PINHOLE`、`SIMPLE_RADIAL`、`RADIAL`、`OPENCV`、`OPENCV_FISHEYE`。未知相机模型会报错。保留世界坐标，不自动归一化或去畸变；默认使用 SfM 点及颜色初始化，KNN 距离初始化尺度；另支持 LiDAR PLY／KNN-PCA 初始化与独立天空，见 [使用说明](docs/lidar_sky.md) 和 [配置](configs/adc.yaml)。`data.downsample` 在加载时同步缩放图像、内参与掩码。

配置中的 `data.path`、`output` 相对于 **YAML 所在目录** 解析；命令行覆盖也遵循此规则。建议 CLI 使用绝对路径。`data.images/sparse/masks` 相对于数据目录。

```bash
# 检查相机、图像、掩码及切分，不需要 GPU
scripts/run.sh geosungs inspect --config configs/adc.yaml \
  --set data.path=/absolute/path/to/scene

# 原始鱼眼：UT + Eval3D + ADC（3dgrut GSStrategy 移植）；160° 有效 FOV
scripts/run.sh geosungs train --config configs/adc.yaml \
  --set data.path=/absolute/path/to/scene --set output=/absolute/path/to/fisheye-run

# 针孔 SfM 基线：覆盖模板中的 LiDAR、Eval3D、外观和 ADC 选项
scripts/run.sh geosungs train --config configs/adc.yaml \
  --set data.path=/absolute/path/to/scene --set output=/absolute/path/to/run \
  --set train.strategy=default --set train.eval3d=false \
  --set init.source=sfm --set init.pca=false --set sky.enabled=false --set appearance.mode=off
```

可选掩码通过 `--set data.masks=masks` 指定，白色／非零代表有效。外部掩码与硬 FOV 掩码取交集。L1、PSNR 仅计有效像素，SSIM 仅计完整有效的 11×11 窗口。`data.use_test_split=true` 且 `data.test_every=8` 时按排序后的图像序号每 8 张留出一张；`data.test_every=0` 使用全部图像训练，并明确将评估标为 `train`。设置 `data.use_test_split=false, data.test_every=8` 则全部图训练、每 8 张取一张评估。`train.eval_steps: [3000, 7000]` 精确指定评估步数，不自动追加结束步；`[]` 关闭训练中的评估。`train.save_steps: [3000, 7000, 30000]` 指定检查点保存步数，同样不自动追加结束步；每个保存步数同时导出同状态的前景 PLY 到 `ply/step_<步数>.ply`。这是简单图像级切分，不是时间段或 rig 级切分。

`train.strategy` 提供 `default` 与 `adc`。`default` 用屏幕空间 2D 均值梯度增密，与上游一样不能配 `eval3d: true`；`adc` 是 3dgrut `GSStrategy` 的移植，用 3D 位置梯度做 clone／split／剪枝与不透明度重置，因此可用于 Eval3D（3DGUT 3D 响应）路径，是当前鱼眼训练使用的方式。`default` 没有硬数量上限，`train.max_gaussians` 约束 ADC（超限时只保留梯度最高的增密候选）。ADC 另有可选的屏幕尺寸分支 `grow_scale2d` / `prune_scale2d` / `refine_scale2d_stop_iter`，按 UT 投影半径处理鱼眼边缘 footprint。框架只禁止 `eval3d=true + strategy=default`，不把该限制泛化为所有鱼眼投影；两种策略的信号来源、量纲差异和控制项见 [增密策略](docs/strategies.md)。

## 曝光与颜色补偿

提供 `appearance.mode=off/global/global_local`，默认关闭。全局补偿含每图曝光／色度和相机共享渐晕，局部模式增加延迟开启的 9 通道网格。可在任何现有配置中开启，与 LiDAR 和天空兼容：

```bash
scripts/run.sh geosungs train --config configs/adc.yaml \
  --set data.path=/absolute/path/to/scene \
  --set appearance.mode=global_local --set output=/absolute/path/to/exposure-run
```

示例见 [adc.yaml](configs/adc.yaml)，相机分组、评估和恢复边界见 [使用说明](docs/appearance.md)。CUDA float32 训练固定使用局部融合实现（现有 PyTorch 附带的 Triton＋Inductor，首次使用 JIT 编译）。PLY 保留原始 Gaussian 颜色。

## 产物与恢复

每次运行写入新目录，拒绝覆盖非空目录：

- `config.yaml`、`environment.json`、`dataset.json`：有效配置、后端版本、相机和图像切分。
- `runtime.log`：从启动开始记录阶段、耗时、训练摘要及错误堆栈，初始化失败也保留。
- `stats.csv`：唯一的结构化时间序列，记录训练、检查点大小／资源统计、各评估分支指标。
- `eval/index.html`：评估记录入口，按步数选择报告；浏览器直接打开，无需服务器。
- `eval/<step>/index.html`：按 L／R 分组的缩略图总览，支持原图名搜索、指标排序、分支切换、大图并排／滑动对比和左右键翻图。
- `eval/<step>/images/<镜头>/<原图相对路径>/`：保留原图名的图像产物；逐图指标见同次评估的 `metrics.json`。
- `checkpoints/step_*.pt`：前景／天空 Gaussian、优化器、策略、随机数和采样器状态，步数表示已完成更新次数。
- `ply/step_*.ply`：每个 `train.save_steps` 步数的同状态前景模型，不含天空，也不烘焙外观补偿。
- `sky.ply`：启用天空时额外导出的独立天空资产。
- `model.ply`：标准 Gaussian PLY，保持世界坐标，固定导出 SH 0 阶（DC 颜色）。

```bash
# 短跑仍保留 30000 步的原始学习率计划
scripts/run.sh geosungs train --config configs/adc.yaml \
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

## 开发约定

按 [AGENTS.md](AGENTS.md)，不自动新增或运行测试，也不以短训练代替测试。修改后以代码审阅和静态检查核对，交付时说明未进行运行验证。

当前不含 viewer、多 GPU 或旧框架的自定义 CUDA 功能。异步输入流水线尚未完成运行验证，不能据此宣称具体提速幅度。后续工作见 [工程说明](docs/engineering.md)。

评估与导出的完整配置及命令见 [评估、统计与导出](docs/evaluation_export.md)。所有指标统一使用 masks 有效区域（与相机有效视域取交集），不按是否启用天空拆分指标。

终端交互运行时，初始化索引、PCA 分块和评估显示进度条；训练显示步数、速度、剩余时间、损失、高斯数量和当前分配显存。阶段开始／结束有日志，长阶段每 15 秒输出进行中提示。重定向输出时不显示动态进度条，仍输出阶段、定期训练摘要和评估完成张数／速度／ETA；评估结束按 raw 和补偿分支列出 PSNR、SSIM、LPIPS、L1。可用 `tail -f runs/展厅/runtime.log` 查看日志。进度条 ETA 是基于已执行工作的估算，评估和保存会影响总耗时。

为了保留初始化错误，训练启动时即创建输出目录及 runtime.log；若初始化失败，修正配置后使用新的输出目录，或自行整理失败目录后再重试。正在运行的进程不会自动加载代码修改。

数据正确性由上游保证。启动时只建立 COLMAP／文件索引并准备初始化参数，不读取图像或掩码内容进行全量预检。图像尺寸一致性、掩码有效区域和天空标记由上游负责；训练／评估按需加载，实际计算遇到错误时直接报告。

当前展厅配置使用 `data.workers: 4`、`data.prefetch: 8`；队列保持有界，不缓存整套图像。可以调回 2／4 或设 workers=0。进度条 `VRAM` 仅是 PyTorch 当前分配显存，不能代表 GPU 利用率。

CUDA FP32 训练默认使用融合 masked L1＋SSIM：五种局部统计共享可分离卷积，专用反向传播复用工作缓冲。保持 sigma=1.5、11×11 无 padding 的完整有效窗口、FP32 中间量与原损失权重。CPU／其他输入类型使用原 separable 实现；评估单独使用 reference，维持指标计算口径。内核首次使用时由 Triton JIT 编译，运行日志会提示首次损失、反向与参数更新阶段。

CUDA 多线程输入固定使用异步上传，`data.gpu_prefetch: 2` 控制就绪队列。后台通过固定内存和独立 CUDA 流提前上传 RGB／mask／相机张量，GPU 环形槽按尺寸复用；训练步结束后才允许覆盖正在使用的缓冲。额外内存与图像尺寸、gpu_prefetch+1 个槽成正比。`data.workers: 0` 保留无后台线程的同步加载；workers、prefetch、gpu_prefetch 允许在恢复时调整。详见 [输入流水线与 Adam 实施状态](docs/engineering.md#输入流水线与-adam-实施状态)。

Gaussian 的 CUDA FP32 Adam 默认跨参数批量更新，保持逐参数优化器映射、FP32 矩状态、计数和学习率；每步重新取得增密可能替换的参数与状态。外观仍使用 PyTorch fused Adam；不支持批量路径的参数／优化器选项回退原 PyTorch 更新。日志指标通过有界固定内存队列异步回读，保留原记录步数并在保存、评估和退出前排空；loss／外观的有限值检查仍在原位置执行。

排查新内核问题时，可在启动命令前设置 `GEOSUNGS_LOSS_BACKEND=separable` 和／或 `GEOSUNGS_ADAM_BACKEND=torch`，恢复上一版对应计算路径。实际选择记入 runtime.log 与 environment.json；JIT／执行失败保留报错，不自动掩盖。旧配置／检查点里的 `data.async_upload`、`train.fused_adam`、`train.ssim_backend`、`appearance.local_backend` 仍兼容读取并提示忽略，不恢复这些 YAML 字段。新融合实现只有静态审阅，未运行测试、内核编译检查或训练，速度和数值表现尚未测量；浮点归约及运算顺序改变，不承诺与旧后端逐位相同。

## 按需记录正常训练性能

性能采集默认关闭，不启动额外训练，不修改训练配置或损失。只有明确传入 `--profile-steps` 时才启用：

```bash
scripts/run.sh geosungs train --config configs/adc.yaml \
  --set output=../runs/展厅-profile \
  --profile-start 1100 --profile-steps 20
```

`profile-start` 为从零计数的绝对更新索引，示例记录日志 step 1101–1120（默认局部网格已在 step 1001 开启），之后继续正常训练。恢复运行时应选择恢复步之后的窗口。输出 `profile/trace.json`、`operators.txt` 和 `stages.json`，包含 input、render、appearance_forward、appearance_regularization、photometric、backward、appearance_update、gaussian_update、strategy。trace 可用 Perfetto 或 Chrome tracing 查看，重点观察 kernel 间隙、同步调用和热点算子。

采集有额外开销，期间的步速不能作为最终性能结论。各阶段 CPU／device 时间不能直接相加当作墙钟时间；backward 汇总包含渲染、曝光与损失反向，进一步归因需看 trace 内的 kernel。后台输入线程的 CPU 事件可能不完整，主线程的 input 范围反映其等待，而不是完整解码成本。此入口尚未执行运行验证；不会自动开启或用于测试。
