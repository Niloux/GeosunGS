# GeoSunGS 工程约定

## 验证偏好

- 用户不喜欢每次修改都新增或维护单元测试。不要把“写单元测试”作为默认步骤，也不要为了覆盖率编写复刻实现的测试。
- 文档、配置、低风险和可逆改动，优先使用静态检查、配置解析、CLI 实际调用及已有验证脚本。
- 训练相关改动，优先运行针对性的短训练或端到端冒烟验证，并检查实际产物。
- 数据几何、优化器状态、断点恢复、CUDA 接口等高风险改动，或已有缺陷需要防止复发时，可按需补充少量有价值的测试；说明验证目标。
- 如无法使用 GPU 或真实数据，明确区分已验证的部分与未验证的部分，不把 CPU 检查称为训练验证。

## 当前迁移范围（2026-09-18）

- 用户已明确取消：按帧编号区间选择图像、训练中动态切换下采样倍率。不要再将这两项列为待迁移功能；保留现有的固定 `data.downsample`。
- MRNF、LiDAR 几何监督和位姿／轨迹联合优化暂缓，不作为当前优先任务。
- SuperSplat 局部几何消融导出暂缓；当前只做普通 SH0 导出。
- 曝光／颜色补偿组合模式已按用户要求移植，提供 off/global/global_local；保留 raw 指标和原始 PLY，不自动引入独立 PPISP/controller 或其他旧外观分支。

## 架构和数据

- 用户明确采用前景和天空 SH 0 阶：仅训练 DC 颜色，不启用高阶 SH；新配置和实验保持 `model.sh_degree: 0`，不要套用上游 3 阶默认值。此处不是把 DC 系数数值固定为零。

- gsplat 是独立上游依赖，固定 Git 提交；升级时核对接口及训练冒烟结果。
- 训练编排、数据、相机、Gaussian 参数、渲染、损失、评估和持久化分别维护。
- 旧 /home/wuyou/3dgeer 作为只读参考；功能迁移以 docs/customization_summary.md 为依据，逐项集成验证。
- 保留原始输入与世界坐标系。默认鱼眼有效 FOV 为 160°，不可静默缩小。
- 明确区分针孔投影、鱼眼投影、UT 和 Eval3D；不要把某一种渲染路径的限制泛化到所有鱼眼相机。
- 区分全图训练时的训练集评估和留出集验证。`data.test_every: 0` 使用全部训练图评估。所有评估分支统一使用 masks 与相机有效视域的交集，标记 `mask_valid`；不额外扣除 sky mask，不命名为“去天空指标”。
- 训练和 PLY 导出固定 SH 0 阶，不增加独立导出 SH 阶数选项。
- 不覆盖已有训练目录；检查点保存完整优化器、策略和随机状态。

<!-- CODEGRAPH_START -->
## CodeGraph

In repositories indexed by CodeGraph (a `.codegraph/` directory exists at the repo root), reach for it BEFORE grep/find or reading files when you need to understand or locate code:

- **MCP tool** (when available): `codegraph_explore` answers most code questions in one call — the relevant symbols' verbatim source plus the call paths between them, including dynamic-dispatch hops grep can't follow. Name a file or symbol in the query to read its current line-numbered source. If it's listed but deferred, load it by name via tool search.
- **Shell** (always works): `codegraph explore "<symbol names or question>"` prints the same output.

If there is no `.codegraph/` directory, skip CodeGraph entirely — indexing is the user's decision.
<!-- CODEGRAPH_END -->
