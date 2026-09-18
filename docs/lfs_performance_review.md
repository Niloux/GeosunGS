# LFS 训练流程对照与改造顺序

2026-09-18：只读检查本机 `/home/wuyou/LichtFeld-Studio` 当前源码，与 GeoSunGS 比较。未运行测试、基准或额外训练；以下是已确认的实现差异，不是各阶段耗时测量，也不承诺达到 LFS 的相同步速。

## 主要结论

LFS 的优势涉及整个执行流程，不能靠增加解码线程或将二维 SSIM 换成两次一维卷积来复现。GeoSunGS 当前仍是 CPU 预取 + 主线程传输 + PyTorch eager 算子／autograd + 多个独立优化器的组合。

当时用户提供约 20.2 步/秒、wait=5.9ms（临时输入计时字段现已移除），对应约 49.5ms/步。wait 仅衡量等待 CPU future 的时间；剩余时间仍包含传输、Python 调度和同步等待，不能直接当作 GPU 计算时间。日志的 VRAM 是 PyTorch allocated，不是利用率。比较 LFS 步速还必须对齐实际图像尺寸、有效区域、Gaussian 数量、渲染后端、曝光模式和增密阶段。

## 源码差异

| 环节 | LFS 当前实现 | GeoSunGS 当前实现 |
| --- | --- | --- |
| 数据准备 | 压缩缓存、冷热路径、GPU 批量 JPEG 解码、mask 等附属数据队列 | PIL 解码并缩放，每次采样重新处理；只有 CPU future 队列 |
| GPU 输入 | 非阻塞 decode stream、独立附属数据 stream、完成事件、可复用 decoded frame ring | `InputPipeline.load` 在训练线程逐项 `.to(device)`；没有 pinned staging、独立传输流或 GPU ready queue |
| 内存 | 图像 ring lease、可复用解码输出与 loss workspace | 每步图像上传、类型转换、卷积中间量等临时分配 |
| 图像损失 | 融合 L1/SSIM CUDA forward/backward，共享内存复用局部统计 | 多个 PyTorch 卷积／逐元素算子及 autograd；separable 仍不是融合 kernel |
| 曝光补偿 | PPISP CUDA forward/backward、批量 Adam 更新 | 多个 PyTorch 逐元素算子、grid_sample 和自动求导；组合网格不等同于 LFS 的任意模式 |
| Gaussian 更新 | 通用 optimizer 将 means、SH0、scale、rotation、opacity 组成批量融合更新 | 按参数分别调用普通 Adam；尚未显式选择 fused Adam |
| 日志读取 | loss 写入 pinned 环形槽，异步 D2H；通过 event query 收割已完成结果 | 有限值判断和 loss.item 等仍产生 CPU/GPU 同步 |

关键代码位置（LFS 工作区绝对路径，供源码定位）：

- [加载器流与队列](/home/wuyou/LichtFeld-Studio/src/io/pipelined_image_loader.cpp)：构造函数约 550–575 行；压缩缓存约 1450–1535 行；批量 GPU 解码和 ring lease 约 2360–2400 行。
- [训练循环](/home/wuyou/LichtFeld-Studio/src/training/trainer.cpp)：2167 行 `submitLossReadback`、2192 行 `harvestLossReadbacks`；约 8667 行独立统计 dataloader wait，约 8695 行准备 GPU 图像并建立流依赖。
- [Gaussian 优化器](/home/wuyou/LichtFeld-Studio/src/training/optimizer/adam_optimizer.cpp)：254 行 `step`，355 行 `adam_step_joint_contiguous_batched`。
- [融合损失](/home/wuyou/LichtFeld-Studio/src/training/kernels/ssim.cu)：463 行 forward、676 行 backward；masked 路径约 2170–2270 行，workspace 按尺寸复用。
- [PPISP](/home/wuyou/LichtFeld-Studio/src/training/components/ppisp.cpp)：358 行 forward kernel，688 行 backward kernel，1098 行 batched Adam。

## 不能误读的地方

1. LFS 不是完全无同步。masked loss 约 2225 行仍读取 `mask_sum.item<float>()`；loss ring 满或结束时也会等待。应该减少高频同步，而不是宣称能删掉全部同步。
2. `trainer.cpp` 约 6046 行区分 `fastgs_path = !gut`。FastGS 的 backward/optimizer 融合是另一条路径，不能把其收益直接归给鱼眼 GUT；通用批量 Adam 和输入调度仍值得借鉴。
3. LFS 的 masked kernel 生成 SSIM map 后用传入 mask 归约；本工程要求完整有效的 11×11 窗口，不能未经适配就替换。LFS 还使用 half 类型保存部分 SSIM 导数，本工程当前主要为 float32。
4. LFS 缓存包含 derived cache 及不同编解码路径。直接照搬缓存重编码或更换 resize，会改变输入；本工程应先保留 PIL LANCZOS 的输出，以无损缓存／传输改造切入。
5. 不能简单把 optimizer 设为一个对象：gsplat 增密策略依赖按参数管理优化器和状态。优先研究在保留此接口下采用 fused 更新，而非破坏增密／恢复逻辑。
6. 预取必须继续保持主采样器的检查点状态，不能因队列提前抽样而改变断点恢复顺序。GPU 跨流还必须处理 event、record_stream 和 CPU pinned 缓冲生命周期；只加 non_blocking=True 不构成正确的异步流水线。

## 具体改造顺序

### 1. GPU 输入流水线与缓冲复用

目标流程：CPU 解码队列 → 有界 pinned uint8 staging → 独立 H2D stream → 有界 GPU ready queue → 训练流 wait_event。当前图像计算时上传下一张；mask 和相机小张量一同提前准备。保留同步回退，限制 host/GPU 队列内存，避免整套数据直接占满 RAM／VRAM。先维持原像素内容，再考虑无损的 resize 后缓存。

### 2. 消除主循环里不必要的同步

参考 LFS 的 pinned loss ring，将用于展示的 loss／统计值异步送回 CPU，用 query 检查是否就绪。不要为刷新进度条阻塞训练。异常检测需要保留明确时序，不能把原本更新前的非有限值判断直接改成延迟多步而不说明。避免每步重新构建固定相机张量和坐标网格。

### 3. 融合损失与优化器

训练 L1 + SSIM 前后向融合，比继续替换 eager 卷积形状更符合 LFS 的方向。保留完整窗口 mask 归一化和 reference 回退。Gaussian Adam 优先保留 gsplat 参数／状态契约，再选择 fused kernel；不能照搬 FastGS 的原地融合更新。此阶段通常涉及新的 kernel／编译工作，不混入单纯调度改动。

### 4. 融合曝光补偿

全局曝光、暗角、色度以及局部切片后的颜色计算，逐步减少全图中间张量和小 kernel；保留当前 PPISP 风格＋9 通道网格的数学定义、全局 TV 和均值约束。不把“只更新当前图”当作无损优化，它会改变 Adam／正则语义。

后续只按用户要求实施和记录实际训练观察，不自动创建或运行测试／基准。本文不将分析结论标记为已实现的优化。

## 输入流水线实施状态

第一阶段已实现于 `src/geosungs/input_pipeline.py`：CPU future 队列 → 可复用 pinned uint8 staging → 独立 CUDA copy stream → 有界就绪队列。训练流通过 ready event 建立依赖；反向与日志读取入队后记录 consumed event，再归还槽。固定内存重写前确认上一轮上传结束，GPU 缓冲重写前等待上一轮消费者结束。不同尺寸按槽重新分配，同尺寸复用 RGB、mask、相机张量和上传缓冲。RGB 仍使用 PIL LANCZOS，不做有损缓存重编码。

CUDA 多线程输入固定异步上传，`data.gpu_prefetch: 2` 限制就绪队列数量，另有一个槽用于当前图像；在就绪队列满时上传线程可能占有这个额外槽等待提交，但总槽数固定为 gpu_prefetch+1。CPU future 数量由 prefetch 限制，不预载全部数据。固定内存分配失败时记录一次警告，并回退普通主机内存；CPU 回退上传可能阻塞上传线程，不能保证传输重叠。

workers=0 保留完全同步加载。恢复检查点允许变更 workers、prefetch、gpu_prefetch 三个输入调度字段，主采样器、图像和优化配置仍保持原约束。后台不访问主采样器／模型／优化器，只使用起始采样状态的副本。

后台异常传回训练线程；退出时取消未开始的 CPU 工作，等待上传线程和未完成 DMA 后释放缓冲。本次只完成代码审阅、静态／语法检查，未运行测试或训练，跨流运行行为与实际提速尚待用户训练观察。融合损失、融合 Adam 和异步日志读取不在本阶段实现范围。

## Adam 更新实施状态

CUDA 非空参数固定使用 PyTorch 内置 fused Adam，不移植 LFS 的自定义 kernel。前景保持按参数分配优化器，外观全局和网格分别保留原优化器／调度器。恢复时按当前参数设备和是否为空选择实现，并迁移 step 张量设备，保留已保存的状态和超参数。CPU／空 SHN 走普通路径。这并非 LFS 的跨所有 Gaussian 参数单次批量更新，也不是 FastGS backward+update 融合；实际收益未测量。
