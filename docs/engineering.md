# 架构与迁移边界

## 模块

| 文件 | 职责 |
| --- | --- |
| `config.py` | YAML、CLI 覆盖、类型／组合检查、有效配置 |
| `data.py` | COLMAP、相机模型、分辨率、FOV／外部掩码、数据切分 |
| `model.py` | Gaussian 初始化和逐参数优化器 |
| `initialization.py` | LiDAR PLY 与分块 KNN-PCA |
| `sky.py` | 独立天空半球和颜色优化器 |
| `render.py` | gsplat 原生参数与渲染接口适配 |
| `losses.py` | 掩码 L1／SSIM／PSNR |
| `trainer.py` | 步数、学习率、优化器、增密回调和运行产物 |
| `strategy.py` | ADC 增密／剪枝（3dgrut `GSStrategy` 移植），兼容 Eval3D |
| `evaluation.py` | 原始／补偿指标、训练／验证对比图 |
| `appearance.py`、`_exposure_math.py` | PPISP 风格全局补偿、局部曝光／色度网格、状态管理 |
| `checkpoint.py` | 版本化原子保存与完整训练状态 |
| `eval_artifacts.py`、`stats.py` | 有界后台写图、评估清单和统一 CSV 统计 |
| `exporting.py` | SH0 标准 PLY、组件与局部选区导出 |
| `cli.py` | train／inspect／doctor／evaluate／export |

目前使用单图、单 GPU 全图训练，前景与天空固定统一为 SH 0 阶（仅可训练 DC 颜色）。图像按需解码，输入流水线提供异步预取与固定内存上传（见下文）。保留文件定位和相机模型检查；尺寸一致性及掩码内容由上游负责，不做启动前全量数据检查，不静默丢弃视图。

位置学习率乘相机中心范围得到的场景尺度；其余学习率使用常见 3DGS 基线值。每个 Gaussian 参数单独一个 Adam，供策略同步维护结构变化后的优化器状态。后处理增密在 optimizer.step 之后执行。

增密与剪枝使用 `strategy.py` 的 ADC：3dgrut `GSStrategy` 的移植，以 3D 位置梯度做 clone／split、按不透明度剪枝并周期性重置，可以配合 Eval3D（3DGUT 3D 响应）。上游 gsplat 的 `DefaultStrategy` 依赖屏幕空间 2D 均值梯度，只能用于 2D 响应路径；上游的 MCMC 策略在本场景对比后被移除，当前只保留这两种。信号来源、量纲提醒与未移植部分见 [增密策略](strategies.md)。本工程没有复刻旧工程的 MRNF 或 3DGEER 修改。

## 旧工程迁移路线

原始改动说明快照见 [legacy_customization_summary.md](legacy_customization_summary.md)。该文件内部链接指向旧工程，不代表新工程已实现。

1. 验证真实 COLMAP 场景的针孔／鱼眼基线：有效视图、掩码、初始化范围、指标、耗时及输出模型。
2. LiDAR PLY、KNN-PCA 初始化及独立天空已接入，保留 SfM 对照；真实场景质量收益待确认，详见 [说明](lidar_sky.md)。
3. 全局 PPISP 风格补偿／局部曝光与色度网格已接入，提供三种模式、分支指标和完整恢复，见 [使用说明](appearance.md)；接入前的方案梳理见 [曝光评估（已归档）](archive/exposure_design.md)。
4. masks 有效区域指标（含 LPIPS）、评估图片／几何产物、统一统计、独立评估和 SH0 导出已接入，见 [说明](evaluation_export.md)。SuperSplat 局部几何消融导出按用户决定暂缓。
5. ADC 增密策略已接入并作为当前训练路径（`train.strategy: adc`，配置 `configs/adc.yaml`），见 [增密策略](strategies.md)；上游 MCMC 策略已移除。
6. 暂缓 SfM 轨迹／每图位姿优化、MRNF 和 LiDAR surfel 几何监督。
7. viewer、批量场景和性能优化后续按需推进。

用户已明确取消按帧编号区间筛选及训练中切换下采样倍率，不再移植。现有固定 `data.downsample` 保留。历史改动说明快照保持原样，不作为当前待办清单。

每一步都保留已有基线和配置，区分“实现完成”“短跑验证”“质量收益验证”。旧工程保持不变。

## 输入流水线与 Adam 实施状态

输入流水线实现在 `src/geosungs/input_pipeline.py`：CPU future 队列 → 可复用 pinned uint8 staging → 独立 CUDA copy stream → 有界就绪队列。训练流通过 ready event 建立依赖；反向与日志读取入队后记录 consumed event，再归还槽。固定内存重写前确认上一轮上传结束，GPU 缓冲重写前等待上一轮消费者结束。不同尺寸按槽重新分配，同尺寸复用 RGB、mask、相机张量和上传缓冲。RGB 仍使用 PIL LANCZOS，不做有损缓存重编码。

`data.gpu_prefetch: 2` 限制就绪队列数量，另有一个槽用于当前图像；就绪队列满时上传线程可能占有这个额外槽等待提交，但总槽数固定为 `gpu_prefetch + 1`。CPU future 数量由 `data.prefetch` 限制，不预载全部数据。固定内存分配失败时记录一次警告并回退普通主机内存；CPU 回退上传可能阻塞上传线程，不保证传输重叠。`data.workers: 0` 保留完全同步加载。恢复检查点允许变更 workers、prefetch、gpu_prefetch 三个输入调度字段，主采样器、图像和优化配置保持原约束。后台异常传回训练线程；退出时取消未开始的 CPU 工作，等待上传线程和未完成 DMA 后释放缓冲。

CUDA 非空参数固定使用 PyTorch 内置 fused Adam，不移植 LFS 的自定义 kernel。前景按参数分配优化器，外观全局和网格分别保留原优化器／调度器；恢复时按当前参数设备和是否为空选择实现，并迁移 step 张量设备。CPU／空 SHN 走普通路径。这不是 LFS 的跨 Gaussian 参数单次批量更新，也不是 backward＋update 融合；实际收益未测量。

## CUDA 环境

`uv sync --locked` 使用 `BUILD_NO_CUDA=1` 安装 gsplat 的 Python 包，首次加载由 gsplat JIT 编译。

本机系统 Python 3.12 缺少 Python.h。安装命令指定 uv 托管 Python，并将解释器放入项目 `.cache/python`，避免安装系统开发包。CUDA 12.8 + GCC 14 + glibc 2.39 使用原始 CUDA 头文件编译。

### 固定提交的构建补丁

`28e794ca` 的 `Utils.cpp` 有两处 `cudaEventCreate(event, flags)` 调用，CUDA 12.8 拒绝该签名。`scripts/patch_gsplat.py` 将它们改为 `cudaEventCreateWithFlags(event, flags)`；`scripts/run.sh` 在加载 gsplat 之前自动检查并应用。补丁验证 Git 提交和完整源文件 SHA256，重复运行不改写；升级上游必须重新审查。通过原子替换安装文件避免修改 uv 的硬链接缓存，原始上游仓库不变。运行环境记录补丁名称。

这是固定上游提交加两处构建修复，不能描述为完全未修改的上游。完整通道编译仍是默认；可选 `GEOSUNGS_BUILD_PROFILE=rgb` 限定 3／4 通道并使用单独缓存，但训练验证采用默认完整模式。

LFS 训练流程的源码对照与改造顺序（历史分析，未实施的部分不再作为待办）见 [LFS 性能流程分析（已归档）](archive/lfs_performance_review.md)。
