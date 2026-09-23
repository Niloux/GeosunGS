# GeosunGS 工程约定

## 测试与检查规则

- 用户明确要求：以后不自动新增、维护或运行任何测试，包括单元测试、集成测试、端到端测试、冒烟测试、合成数据验证和用于验证改动的短训练。
- 不以“验证”“检查”“性能优化”或“高风险改动”为由绕过此规则；不要自行执行带断言的临时验证脚本，也不要每次修改后再询问是否跑测试。只有用户后续明确要求某项测试时，才执行其指定范围。
- 修改后通过代码审阅、差异检查等静态方式核对；按需使用格式／语法检查，但不调用训练入口或测试脚本。
- 性能诊断优先读取现有日志和运行状态。新增性能基准或启动额外训练需用户明确要求，不自动作为修改后的验证步骤。
- 用户明确要求的正式训练、模型评估和导出属于产品功能，不因本条被删除；但不能擅自启动它们代替测试。
- 交付时如实说明未运行测试，不将静态检查描述为运行验证。不恢复已删除的冒烟脚本、测试配置或合成测试产物。

## 当前迁移范围（2026-09-18）

- 用户已明确取消：按帧编号区间选择图像、训练中动态切换下采样倍率。不要再将这两项列为待迁移功能；保留现有的固定 `data.downsample`。
- MRNF、LiDAR 几何监督和位姿／轨迹联合优化暂缓，不作为当前优先任务。
- SuperSplat 局部几何消融导出暂缓；当前只做普通 SH0 导出。
- 曝光／颜色补偿组合模式已按用户要求移植，提供 off/global/global_local；保留 raw 指标和原始 PLY，不自动引入独立 PPISP/controller 或其他旧外观分支。

## 上游数据约定

- 数据正确性由上游负责。训练启动时不遍历解码图像／掩码，不预检尺寸一致性、掩码有效像素、SSIM 窗口或天空像素数量。
- 保留配置约束、COLMAP 索引与必要文件定位；训练／评估按需加载数据，实际计算遇到错误时报告，不添加全量数据体检阶段。

## 运行可观测性

- 耗时初始化必须有明确的阶段开始、进展和结束提示；训练、评估和批处理应提供进度、速度及预计剩余时间。
- 人类可读运行日志从启动写入 runtime.log，保留错误上下文；JSONL／CSV 用于结构化统计，不能作为唯一的终端反馈。

## 架构和数据

- 用户明确采用前景和天空 SH 0 阶：仅训练 DC 颜色，不启用高阶 SH；新配置和实验保持 `model.sh_degree: 0`，不要套用上游 3 阶默认值。此处不是把 DC 系数数值固定为零。

- gsplat 是独立上游依赖，固定 Git 提交；升级时审阅接口兼容性，遵守上述不自动运行测试的规则。
- 训练编排、数据、相机、Gaussian 参数、渲染、损失、评估和持久化分别维护。
- 旧 /home/wuyou/3dgeer 作为只读参考；功能迁移以 docs/customization_summary.md 为依据，逐项集成验证。
- 保留原始输入与世界坐标系。默认鱼眼有效 FOV 为 160°，不可静默缩小。
- 明确区分针孔投影、鱼眼投影、UT 和 Eval3D；不要把某一种渲染路径的限制泛化到所有鱼眼相机。
- 区分全图训练时的训练集评估和留出集验证。`data.test_every: 0` 使用全部训练图评估。所有评估分支统一使用 masks 与相机有效视域的交集，评估日志和指标不添加额外区域标签；不额外扣除 sky mask，不命名为“去天空指标”。
- 训练和 PLY 导出固定 SH 0 阶，不增加独立导出 SH 阶数选项。
- 不覆盖已有训练目录；检查点保存完整优化器、策略和随机状态。

<!-- CODEGRAPH_START -->
## CodeGraph

In repositories indexed by CodeGraph (a `.codegraph/` directory exists at the repo root), reach for it BEFORE grep/find or reading files when you need to understand or locate code:

- **MCP tool** (when available): `codegraph_explore` answers most code questions in one call — the relevant symbols' verbatim source plus the call paths between them, including dynamic-dispatch hops grep can't follow. Name a file or symbol in the query to read its current line-numbered source. If it's listed but deferred, load it by name via tool search.
- **Shell** (always works): `codegraph explore "<symbol names or question>"` prints the same output.

If there is no `.codegraph/` directory, skip CodeGraph entirely — indexing is the user's decision.
<!-- CODEGRAPH_END -->
