# 遥感图像任务性能测试台：完整技术规范（SPEC）

本文档为**遥感图像任务性能测试台（Remote Sensing Onboard Task Performance Benchmark）**的自包含技术规格书。文档完整定义项目背景、功能范围、架构设计、`uv` 环境管理、处理路径与统一质量评估口径、性能与能耗测量方法学、配置文件与输出数据契约、自动化测试矩阵及验收标准，无需依赖任何外部说明文件即可直接指导实现与验收。

---

## 一、项目背景、目标与核心功能

### 1.1 应用背景与定位
在民用遥感卫星场景中，星上相机持续采集高分辨率遥感图像，但星地下行通信窗口短、带宽有限，同时星上计算平台（如嵌入式边缘板卡）的功耗、散热与电池能量均高度受限。面对每幅遥感图像，星上通常存在两类核心处理路径：

1. **直接下传路径（Direct Downlink）**：星上仅做标准封装或基线格式编码后直接下传至地面，由地面端完成目标检测、场景分类等下游遥感分析任务。该路径星上计算耗时和计算能耗极低，但占用下行带宽最大。
2. **星上计算预处理路径（Onboard Processing）**：在下传前先在星上对图像进行**压缩**或**筛选**，再下传紧凑结果：
   * **星上压缩路径（Compression）**：通过有损压缩算法（如多质量档位 JPEG/WebP/JPEG2000）或轻量级神经网络压缩模型（如 VAE/自动编码器）缩小传输体积，地面端解码重建后再运行下游任务；
   * **星上筛选路径（Filtering）**：在星上运行轻量级筛查/检测模型（如云遮挡过滤、空白海域/无目标背景剔除、轻量级目标初筛），仅下传判定为“含有效目标/高价值”的图像或裁剪区域，丢弃无效样本。

本项目旨在构建一个**可离线复现、测量口径严谨的遥感图像任务性能测试台**：使用固定公开民用遥感图像集，在同一基准框架下运行**直接下传**与**至少一种星上压缩或筛选路径**，精确采集并对比两者的**输入/输出体积、处理耗时、下游任务质量与计算能耗**。测试台产出的标准化样本画像表既可用于算法/硬件权衡分析，也可直接提供给下游星上计算与下传调度回放系统作为任务特征输入。

### 1.2 项目所要实现的核心功能

1. **固定遥感样本集管理与完整性校验**
   * 支持基于公开民用遥感图像构建固定、离线可复现的测试样本集（附带真值标注 Ground Truth），通过清单文件（`manifest.csv`）记录每张图像的相对路径、文件 SHA256、分辨率、标注路径与含目标数量。
   * 运行前自动校验样本集与冻结模型权重的 SHA256，防止样本漂移或静默缺图。

2. **双路径可插拔处理管线（直接下传 vs 压缩 / 筛选）**
   * 实现统一的处理管线抽象接口，至少内置并跑通：
     * **基线路径（`direct_downlink`）**：固定编码标准的直接下传基线；
     * **压缩路径（`onboard_compress`）**和/或**筛选路径（`onboard_filter`）**（支持通过配置灵活切换不同压缩档位、压缩算法或筛选阈值，便于扫描体积-质量-能耗权衡曲线）。
   * 严格区分待下传有效载荷字节数（文件/码流字节）与内存张量大小，准确记录每样本 `input_bytes` 与 `output_bytes`（筛选丢弃时 `output_bytes = 0` 且标记 `transmitted = false`）。

3. **统一口径的下游任务质量判定器（核心公平性保障）**
   * 两条路径的输出**必须送入同一个冻结的下游任务质量判定器**，采用相同的任务模型/权重、相同的真值标注与相同的指标公式进行评测。
   * **筛选路径漏检惩罚机制**：若星上筛选将一张实际包含有效目标的样本判定为丢弃（`transmitted = false`），**严禁将其从评测分母中剔除**；必须将其等效为地面端输出空预测，使该样本中的全部真实目标直接计入漏检（False Negatives, FN），真实体现为全局 Recall / F1 / mAP 的质量损失。

4. **高精度性能剖析与严格分级的能耗测量框架**
   * **计时与资源剖析**：采用单调高精度时钟（`time.perf_counter_ns()`）分阶段测量图像加载/解码、星上核心计算、编码/封装耗时及峰值内存占用；严格执行**预热轮（Warmup）**与**多次重复测量（Repeats）**。
   * **多后端能耗采集与来源强区分**：
     * **外接功率仪表实测（`measured_external`）**：优先对接硬件功率计（如 Monsoon Power Monitor、INA219/INA226 传感器、USB 功率计 CSV 时序日志），通过时间窗同步与梯形数值积分计算能耗；
     * **板载/片上硬件传感器实测（`measured_onboard`）**：支持 Linux CPU RAPL、NVIDIA Jetson `tegrastats`/INA3221、NVIDIA GPU `pynvml`、Raspberry Pi PMIC 等硬件读数；
     * **模型估算降级（`estimated`）**：在普通电脑缺乏功率硬件或无传感器读取权限时，基于实测耗时与显式配置的功耗参数表估算能耗，但**必须在每条原始记录、汇总表及图表中强制标明 `estimated`，严禁与实测能耗混淆**。
   * **空闲基线与短耗时批次测量**：支持运行前采集空闲基线功耗（Idle Baseline），分别输出**总能耗**与**扣除空闲基线后的增量能耗**；当单张图像耗时过短、低于功率计可靠采样分辨率时，自动支持**批次循环测量模式（`batch_loop`）**以提高能量积分信噪比。

5. **全链路溯源导出、汇总与可视化**
   * 输出四类标准化产物：
     * `measurements_raw.csv`（逐样本 × 逐轮次完整原始测量记录，含预热标记以便审计）；
     * `sample_profiles.csv`（按样本聚合后的稳定任务画像，供下游调度/回放系统直接读取）；
     * `summary.json` 与 `summary_table.csv`（路径级汇总与对比指标）；
     * `device_and_run_metadata.json`（硬件配置、软件/代码版本、仪表参数、预热与重复设置、空闲基线、实测/估算口径及已知异常记录）。
   * 自动生成无头安全（Headless）对比可视化图表（体积-质量权衡图、耗时分布图、能耗对比图，且图例/注释显式标明能耗来源类型）。

6. **CLI 工具与一键离线复现交付包**
   * 基于 `uv` 管理 Python 版本与锁文件（`pyproject.toml` + `uv.lock` + `.python-version`），提供 `verify-dataset`、`run`、`summarize`、`plot` 子命令、自动化单元测试与一键复现脚本。

### 1.3 验收目标与交付清单
* **基础演示目标**：在一批固定民用遥感图像（如 20–50 张）上完整跑通直接下传与至少一条压缩/筛选路径，输出包含体积、耗时、任务质量与能耗字段的逐样本记录表。
* **最终交付包**：
  1. 可运行的源码与 `uv` 锁文件（`pyproject.toml`、`uv.lock`、`.python-version`）；
  2. 固定遥感样本集清单（及样本获取/校验说明，小规模测试样例直接随仓固定）、配置文件与冻结模型权重校验信息；
  3. 原始测量记录、样本画像表、路径汇总表、设备与仪表配置元数据及对比图；
  4. 自动化测试套件与一键复现/汇总脚本；
  5. 简短清晰的 `README.md`（写清硬件设备、测量仪表、系统环境、数据来源、复现步骤、实测/估算边界与已知失败）。
* **核心验收准则**：
  * 两条路径严格使用同一个下游任务质量判定器；
  * 若实现筛选路径，所有漏掉的目标样本完整计入质量损失（FN），且可从原始记录回查具体漏检样本 ID；
  * 完整记录测量仪表、测量边界、空闲基线、预热次数、重复次数与随机种子，并严格区分实测能耗与估算能耗；
  * 现场可运行、结果可回查、他人按 README 可复现；实验结论保持客观（允许支持、否定或尚不能判定原假设）。

---

## 二、系统架构与项目结构

### 2.1 分层架构

```text
[输入与配置层]
  ├── 固定遥感样本清单与标注 (data/samples/manifest.csv + annotations/)
  ├── 基准实验主配置 (configs/benchmark.yaml)
  └── 设备硬件与功耗配置 (configs/device_profile.yaml)
           │
           ▼
[1. 数据与校验层] (dataset.py) ── 加载样本清单、校验样本与模型权重 SHA256
           │
           ▼
[2. 基准调度执行层] (runner.py)
  ├── 空闲基线采集 ──▶ [功耗测量后端] (power.py: external / onboard / estimated)
  ├── 预热轮 (warmup_runs, 标记 is_warmup=true)
  └── 正式重复轮 (repeat_runs, 精准计时 + 峰值内存 + 功耗采样窗口对齐)
           │
           ├──▶ [3. 处理管线层] (pipelines/)
           │      ├── direct.py    (直接下传基线)
           │      ├── compress.py  (有损/神经压缩 + 地面解码重建)
           │      └── filter.py    (星上轻量筛查/过滤 + 传输决策)
           │
           ▼
[4. 统一质量判定层] (evaluator.py) ── 冻结下游评估模型；强制未下传样本→空预测→计入 FN
           │
           ▼
[5. 聚合导出与绘图层] (aggregator.py, plotter.py)
  ├── measurements_raw.csv          (全量逐样本×逐轮次原始记录)
  ├── sample_profiles.csv           (下游调度/回放器直接读取的样本画像)
  ├── summary.json / summary_table.csv (路径级统计汇总)
  ├── device_and_run_metadata.json  (设备、仪表、预热、重复、口径与哈希追溯)
  └── plots/*.png                   (体积/耗时/质量/能耗对比图)
```

### 2.2 推荐目录结构（`uv` src-layout）

```text
rs-task-bench/
├── .python-version                    # 锁定 Python 版本（3.11）
├── pyproject.toml                     # 项目元数据、依赖声明、可选依赖组与 CLI 入口
├── uv.lock                            # uv 跨平台精确锁文件
├── README.md                          # 设备说明、数据源、仪表接线、复现步骤与已知限制
├── configs/
│   ├── benchmark_sample.yaml          # 默认实验主配置（路径、预热、重复、评估器）
│   └── device_profile.yaml            # 设备硬件档案与估算功耗兜底参数
├── data/
│   ├── samples/
│   │   ├── manifest.csv               # 固定遥感样本清单（含 SHA256、GT 计数）
│   │   ├── images/                    # 固定遥感图像样例（或由校验脚本验证的本地数据）
│   │   └── annotations/               # 统一格式真值标注（JSON / YOLO txt）
│   └── models/
│       └── checksums.sha256           # 冻结下游模型与星上模型权重校验和
├── src/
│   └── rs_bench/
│       ├── __init__.py
│       ├── models.py                  # Pydantic v2 配置与输出记录模型
│       ├── dataset.py                 # 样本清单加载、标注解析与 SHA256 校验
│       ├── pipelines/
│       │   ├── __init__.py
│       │   ├── base.py                # ProcessingPipeline 抽象基类与统一返回结构
│       │   ├── direct.py              # 直接下传路径实现
│       │   ├── compress.py            # 星上压缩路径（JPEG/WebP/JPEG2000/轻量 VAE）
│       │   └── filter.py              # 星上筛选路径（轻量目标初筛/云与背景过滤）
│       ├── evaluator.py               # 统一下游质量判定器（含筛选漏检 FN 统计与 PSNR/SSIM）
│       ├── power.py                   # 功耗/能耗测量抽象（外接仪表/板载传感器/估算模型）
│       ├── runner.py                  # 基准执行引擎（基线→预热→重复测量→异常捕获）
│       ├── aggregator.py              # 原始记录聚合、样本画像与汇总导出
│       ├── plotter.py                 # 无头安全（Agg）Matplotlib 图表生成
│       └── cli.py                     # Typer 命令行入口 (rs-bench)
├── scripts/
│   └── run_reproduce.sh               # 一键校验、运行基准、生成汇总与绘图
├── tests/
│   ├── test_evaluator.py              # 同口径一致性与筛选漏检计入 FN 测试
│   ├── test_power.py                  # 梯形能量积分、基线扣除与实测/估算隔离测试
│   ├── test_pipelines.py              # 体积计量、0 字节丢弃防除零与解码闭环测试
│   └── test_runner_e2e.py             # 预热排除、重复聚合与全流程离线烟雾测试
└── outputs/                           # 正式运行产物快照
```

---

## 三、`uv` 环境管理与依赖分层

### 3.1 初始化与常用命令

```bash
# 1. 创建基于 src 布局的可安装 Python 包
uv init --package rs-task-bench
cd rs-task-bench

# 2. 锁定 Python 版本
uv python pin 3.11

# 3. 安装核心运行依赖（普通电脑与边缘板卡通用，轻量无重依赖）
uv add numpy pillow pyyaml pydantic typer matplotlib scikit-image psutil

# 4. 按需添加推理与传感器依赖组（如 ONNX Runtime / PyTorch / NVML）
uv add --optional onnx onnxruntime
uv add --optional torch torch torchvision
uv add --optional nvml nvidia-ml-py

# 5. 安装开发与测试依赖
uv add --dev pytest ruff

# 6. 复现环境（严格按 uv.lock）
uv sync --frozen
# 若需要 ONNX 推理后端：
uv sync --frozen --extra onnx
```

### 3.2 `pyproject.toml` 规范示例

```toml
[project]
name = "rs-task-bench"
version = "0.1.0"
description = "Remote sensing onboard image processing and downlink performance benchmark"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "matplotlib>=3.8",
    "numpy>=1.26",
    "pillow>=10.3",
    "psutil>=5.9",
    "pydantic>=2.7",
    "pyyaml>=6.0",
    "scikit-image>=0.23",
    "typer>=0.12",
]

[project.optional-dependencies]
onnx = ["onnxruntime>=1.18"]
torch = ["torch>=2.3", "torchvision>=0.18"]
nvml = ["nvidia-ml-py>=12.535"]

[dependency-groups]
dev = [
    "pytest>=8.0",
    "ruff>=0.6",
]

[project.scripts]
rs-bench = "rs_bench.cli:app"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/rs_bench"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

### 3.3 离线与跨设备运行原则
* **边缘板卡兼容**：核心依赖避免强绑仅支持 x86 的二进制包；在树莓派（ARM64）、Jetson 或国产边缘板卡（如 Atlas 200 DK）上优先支持 Pillow / OpenCV / ONNX Runtime（CPU 或 NPU/GPU EP）与标准 Python 推理后端。
* **100% 离线执行**：基准运行期严禁发起网络请求下载模型权重或数据集；缺失本地权重或样本文件时应直接报错并提示缺失路径与预期 SHA256。

---

## 四、数据集、双路径与统一质量判定规范

### 4.1 固定民用遥感样本集规范
* **推荐公开数据源**（任选其一构建固定 50–200 张切片子集，初始阶段先锁定 20–30 张跑通）：
  * **目标检测方向（推荐）**：公开民用遥感舰船/目标数据集切片（如 HRSC2016、Airbus Ship Detection 公开切片、DIOR 或 DOTA 公开民用子集），统一转换为标准 RGB PNG/TIFF 图像与统一 JSON 标注。
  * **场景/目标存在性分类方向（轻量备选）**：公开民用遥感多类/二分类数据集（如 EuroSAT RGB、UC Merced Land Use 抽样子集）。
* **样本清单契约（`data/samples/manifest.csv`）**：
  ```csv
  sample_id,image_relpath,annotation_relpath,sha256,width,height,channels,has_target,gt_target_count,split_tag
  RS_0001,images/RS_0001.png,annotations/RS_0001.json,3f8a...,512,512,3,true,3,eval
  RS_0002,images/RS_0002.png,annotations/RS_0002.json,9c12...,512,512,3,false,0,eval
  ```
* **样本组成要求**：若测试**筛选路径**，固定样本集中必须同时包含**有目标样本（正样本）**与**无目标/无效背景样本（负样本）**（建议负样本占比 30%–70%，贴近遥感大片海洋/云层/荒漠场景），否则无法真实体现筛选的带宽节省与漏检权衡。

### 4.2 处理路径定义与计量口径（`pipelines/`）

每条路径实现统一接口：
```python
@dataclass
class PipelineOutput:
    transmitted: bool                 # 是否需要下传（压缩路径恒为 True；筛选路径可为 False）
    input_bytes: int                  # 星上输入标准图像的编码字节数
    output_bytes: int                 # 实际待下传有效载荷字节数（丢弃时严格为 0）
    decode_ms: float                  # 图像读取/解码耗时
    compute_ms: float                 # 星上核心处理（压缩/推理/筛选）耗时
    encode_ms: float                  # 下传结果封装/码流序列化耗时
    ground_payload: bytes | None      # 模拟下传至地面的字节流（用于地面重建与质量判定）
    filter_score: float | None = None # 筛选路径置信度/评分（非筛选路径为 None）
```

1. **直接下传路径（`direct_downlink`）**
   * 直接读取固定输入图像（或统一执行一次无损/高画质基准编码，如 PNG 或 JPEG Q=95），`transmitted = True`，`output_bytes == len(ground_payload)`。
   * 将原始图像直接送入地面端统一下游判定器，作为质量上界参照（Baseline）。

2. **星上压缩路径（`onboard_compress`）**
   * 在星上执行指定压缩方法（例如：多档位 JPEG Q=20/40/60、WebP、JPEG2000，或轻量级 PyTorch/ONNX 神经网络编码器输出紧凑潜变量比特流），计量星上**编码侧**耗时与能耗，记录压缩码流字节数 `output_bytes`。
   * 随后在“地面重建环节”（不计入星上计算耗时与星上能耗！）将 `ground_payload` 解码还原为图像，再送入与直接下传完全相同的下游判定器评估任务质量。

3. **星上筛选路径（`onboard_filter`）**
   * 在星上运行轻量级筛查模型（例如轻量 ONNX/PyTorch 二分类器、低分辨率快速检测器或基于局部统计/纹理+轻量网络的云/背景过滤器），得出样本保留得分 `filter_score` 并与阈值 $\tau$ 比较：
     * 若 `filter_score >= tau`：`transmitted = True`，按配置下传原图（或下传高画质压缩图/检测 ROI，需在配置中明确说明 `transmit_format`），记录对应 `output_bytes`；
     * 若 `filter_score < tau`：`transmitted = False`，`output_bytes = 0`，`ground_payload = None`。

> **体积计量铁律**：
> * `input_bytes` 与 `output_bytes` 均必须按**实际存储/传输的二进制码流字节数**统计，严禁将未压缩 RGB 内存张量大小（$H \times W \times 3$）直接当作“输入体积”来夸大压缩比；
> * 统一使用 `output_ratio = output_bytes / input_bytes` 与 `volume_reduction_pct = (1 - output_bytes / input_bytes) * 100` 避免筛选丢弃（`output_bytes == 0`）时除零报错；仅在 `output_bytes > 0` 或汇总总字节 $> 0$ 时计算 `compression_ratio = input_bytes / output_bytes`。

### 4.3 统一下游任务质量判定与漏检惩罚规则（`evaluator.py`）

1. **同口径冻结评估器**
   * 下游评估模型（如冻结权重的目标检测器或遥感分类器）在整个基准实验中只初始化一份，对 `direct_downlink`、`onboard_compress` 与 `onboard_filter` 采用**完全一致的预处理、置信度阈值、NMS IoU 阈值（检测任务）和真值标注**。
   * **禁止质量口径漂移**：PSNR / SSIM 可作为压缩路径的辅助参考列保留，但**绝不能作为主质量判定指标**，两条路径必须按同一个下游任务指标直接对决。

2. **目标检测任务指标计算（以固定 IoU=0.5 为例）**
   * 对每个样本 $i$，将地面端预测框集合 $\hat{\mathcal{B}}_i$ 与真值框集合 $\mathcal{G}_i$ 做贪心/最大 IoU 一对一匹配，统计 $\text{TP}_i, \text{FP}_i, \text{FN}_i$。
   * **筛选路径未下传样本的强制处理规则**：
     $$\text{若 } \text{transmitted}_i = \text{False} \implies \hat{\mathcal{B}}_i = \varnothing \implies \text{TP}_i = 0,\; \text{FP}_i = 0,\; \text{FN}_i = |\mathcal{G}_i|$$
     * 若 $|\mathcal{G}_i| > 0$（真实含目标却被星上丢弃），记 `missed_positive_sample = True`，`missed_targets = |\mathcal{G}_i|`，全额计入全局 $\text{FN}$；
     * 若 $|\mathcal{G}_i| = 0$（真实无目标被星上成功过滤），记 $\text{TP}_i = 0, \text{FP}_i = 0, \text{FN}_i = 0$（属于正确过滤，不产生质量损失，同时显著节省传输体积）。
   * **全局汇总质量**：
     $$\text{Precision} = \frac{\sum_i \text{TP}_i}{\sum_i (\text{TP}_i + \text{FP}_i)},\quad \text{Recall} = \frac{\sum_i \text{TP}_i}{\sum_i (\text{TP}_i + \text{FN}_i)},\quad \text{F1} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
     同时计算全数据集（含所有未下传样本作为空预测参与排序与分母统计的）**mAP@0.5**，并显式报告 `quality_retention_ratio = path_quality / direct_quality`。

3. **二分类/多分类备选任务指标计算**
   * 同样强制：若 `transmitted = False`，该样本预测类别强制置为 `NEGATIVE / BACKGROUND`，真阳性样本被丢弃直接计入 FN，拉低全局 Recall、F1 与 Accuracy。

---

## 五、性能剖析与能耗测量方法学（`power.py` & `runner.py`）

### 5.1 严谨的实验执行时序
每次完整基准运行严格遵循以下 4 阶段状态机：

1. **环境快照与空闲基线采集（Idle Baseline）**
   * 固定随机种子（Python `random`、`numpy`、`torch`），记录 CPU 频率策略/供电状态/运行前温度（若可读）。
   * 静置等待系统稳定后采集 $T_{\text{idle}}$ 秒（默认 15s）空闲功率样本，计算 `idle_power_w_mean` 与 `idle_power_w_std`。
2. **预热阶段（Warmup Runs）**
   * 对前 $W$ 个样本或整批数据运行 `warmup_runs` 轮（默认 `>= 3` 轮），确保文件页缓存、推理运行时（ONNX/PyTorch JIT/GPU kernel）与处理器睿频/热状态进入稳态。
   * 预热轮记录写入 `measurements_raw.csv` 并显式标 `is_warmup = true`，**聚合汇总时必须全部剔除**。
3. **正式重复测量（Measured Repeats）**
   * 对固定样本集执行 `repeat_runs` 轮（默认 `>= 3` 轮；边缘板卡实测建议 5 轮）。
   * 为抑制热漂移与电源状态单向偏移对某条路径的系统性偏置，支持配置 `interleave_paths: true`（在每轮间交替或配对执行路径，并留出短暂冷却间隔 `cooldown_s`）。
4. **单样本模式 vs 批次循环模式（解决短耗时采样失真）**
   * **`per_sample` 模式**：当单样本计算耗时显著大于功率采样间隔（例如 `latency_ms >= 10 * power_sample_interval_ms`）时，直接对每张样本的 `[t_start, t_end]` 窗口积分能耗。
   * **`batch_loop` 模式**：当单张图像仅耗时数毫秒（如 Pillow JPEG 编码仅 2–5 ms），而外接功率计或板载传感器刷新率仅为 10–100 Hz 时，单图窗口内采不到足够功率点会导致能耗噪声极大。此时应对单样本或固定微批连续循环执行 $K$ 次，使单次能量采样窗持续至少 `min_energy_window_ms`（如 500–1000 ms），总积分能耗除以 $K$ 得出单样本平均能耗，并在元数据中明确记录 `measurement_mode = "batch_loop"` 与 `loop_count = K`。

### 5.2 能耗积分与实测/估算强分类

#### 1. 能量计算公式（梯形数值积分）
对于采样窗口 $[t_0, t_1]$ 内的功率时间序列 $\{(t_j, P_j)\}_{j=0}^{M}$（单位：秒、瓦特）：
$$E_{\text{total}} = \sum_{j=0}^{M-1} \frac{P_j + P_{j+1}}{2}\,(t_{j+1} - t_j)\quad (\text{焦耳, J})$$
$$E_{\text{incremental}} = \max\!\Big(0,\; E_{\text{total}} - P_{\text{idle}} \cdot (t_1 - t_0)\Big)$$
* 若底层传感器直接提供累计能量计数器（如 Intel RAPL `energy_uj` 或 NVML `total_energy_mj`），直接取差值 $E_{\text{total}} = (E_{\text{end}} - E_{\text{start}})$（注意处理 32-bit/64-bit 计数器回绕 `max_energy_range_uj`）。
* 同时报告 `energy_total_j`（系统/设备总耗能，更贴近卫星电池真实掉电）与 `energy_incremental_j`（纯任务增量耗能），并明确记录测量边界 `measurement_scope`（如 `whole_board_dc_input`、`cpu_package_only`、`soc_plus_ddr`）。

#### 2. 强制来源枚举（`energy_source_type`）
每条记录与汇总结果必须携带以下三选一枚举标签，禁止缺省或混用：

| 枚举值 | 适用场景 | 采集实现 | 报告与图表标注要求 |
| :--- | :--- | :--- | :--- |
| `measured_external` | 边缘板卡 + 外接功率计（如 Monsoon、INA219/INA226、USB 功率计） | 串口/I2C 实时采集或时间同步 CSV 导入积分 | 标明仪表型号、采样率、供电轨与整板测量边界 |
| `measured_onboard` | 支持片上功耗传感器的板卡/PC（Linux RAPL、Jetson INA3221、NVML、RPi PMIC） | 轮询 sysfs / `pynvml` / `tegrastats` | 明确标明**非整板墙插功耗**及具体传感器域（如 `CPU Package + DRAM`） |
| `estimated` | 普通电脑无可用功耗传感器或权限受限时的兜底方案 | 基于实测耗时与显式配置的功耗模型 $E = P_{\text{assumed}} \cdot \Delta t$（或参考公开同型号板卡实测功率档案） | **强制在表格与图表标题显式标注 `[ESTIMATED]`**，且在元数据中完整列出假设功率参数及出处 |

---

## 六、配置文件与输出数据契约

### 6.1 基准实验主配置：`configs/benchmark_sample.yaml`

```yaml
experiment:
  name: "rs_ship_direct_vs_compress_and_filter"
  seed: 42
  warmup_runs: 3
  repeat_runs: 5
  interleave_paths: true
  cooldown_s: 1.0
  measurement_mode: "auto"           # "per_sample" | "batch_loop" | "auto"
  min_energy_window_ms: 500.0        # auto 模式下单样本低于此耗时自动启用 batch_loop

dataset:
  name: "public_civil_rs_ship_subset"
  source_url: "https://example.org/public-rs-dataset"
  manifest_file: "data/samples/manifest.csv"
  verify_sha256: true

evaluator:
  task_type: "object_detection"      # "object_detection" | "classification"
  backend: "onnx"                    # "builtin" | "onnx" | "torch"
  model_path: "data/models/ship_detector_frozen.onnx"
  model_sha256: "..."
  conf_threshold: 0.25
  iou_threshold: 0.50
  compute_image_metrics: true        # 为压缩路径补充 PSNR/SSIM 辅助指标
  extra_params: {}                  # 可选的后端参数

power:
  backend: "auto"                    # "external_csv" | "rapl" | "jetson_ina" | "nvml" | "estimated" | "auto"
  idle_baseline_s: 15.0
  sample_interval_ms: 50.0
  device_profile_file: "configs/device_profile.yaml"
  external_csv_path: null            # 外接功率计 CSV 的本地路径

pipelines:
  - path_id: "direct_png"
    type: "direct_downlink"
    description: "无损原图直接下传基线"
    params:
      format: "png"

  - path_id: "compress_jpeg_q40"
    type: "onboard_compress"
    description: "星上 JPEG Q=40 有损压缩后下传"
    params:
      codec: "jpeg"
      quality: 40

  - path_id: "filter_light_t035"
    type: "onboard_filter"
    description: "星上轻量目标初筛（阈值 0.35），命中样本下传原图，未命中丢弃"
    params:
      model_path: "data/models/light_screener.onnx"
      model_sha256: "..."
      score_threshold: 0.35
      transmit_format: "png"
```

### 6.2 设备与估算兜底配置：`configs/device_profile.yaml`

```yaml
device:
  hostname_alias: "edge-board-01"
  hardware_model: "Raspberry Pi 4B 8GB (or Workstation CPU)"
  accelerator: "none"                # "none" | "cuda" | "npu"
  power_supply_note: "5V/3A DC via INA219 inline shunt"

meter:
  name: "INA219_I2C_0x40"            # 若估算模式填 "none (estimated)"
  measurement_scope: "whole_board_dc_input"
  nominal_sample_hz: 100.0
  calibration_note: "Verified against benchtop multimeter at 5.00V / 1.00A"

estimation_fallback:
  enabled_if_no_sensor: true
  assumed_idle_power_w: 3.0
  assumed_active_power_w: 6.5
  source_note: "Estimated from datasheet / reference benchmark; NOT measured on this run"
```

### 6.3 逐样本原始测量表：`outputs/measurements_raw.csv`

保存每一次（含预热轮）原始测量数据，确保任意汇总指标均可逐行回查：

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `run_id` | string | 本次运行唯一标识 |
| `timestamp_utc` | string | 执行完成时刻（ISO-8601 UTC，以 `Z` 结尾） |
| `path_id` | string | 路径 ID（如 `direct_png`、`compress_jpeg_q40`、`filter_light_t035`） |
| `path_type` | string | `direct_downlink` / `onboard_compress` / `onboard_filter` |
| `sample_id` | string | 固定样本 ID |
| `repeat_idx` | int | 轮次编号（预热轮为负或 0 起，正式轮 `1..N`） |
| `is_warmup` | bool | 是否为预热轮（`true` 时不计入正式汇总） |
| `measurement_mode` | string | `per_sample` 或 `batch_loop` |
| `loop_count` | int | 实际循环次数（`per_sample` 时为 `1`） |
| `transmitted` | bool | 该样本是否下传（筛选丢弃时为 `false`） |
| `input_bytes` | int | 输入标准图像码流字节数 |
| `output_bytes` | int | 实际待下传有效载荷字节数（丢弃时为 `0`） |
| `decode_ms` | float | 图像解码/读取耗时（毫秒） |
| `compute_ms` | float | 星上核心计算耗时（毫秒） |
| `encode_ms` | float | 下传结果序列化/编码耗时（毫秒） |
| `latency_ms` | float | 星上总处理耗时（`decode + compute + encode`，毫秒） |
| `peak_rss_mb` | float | 进程驻留内存峰值（MB） |
| `avg_power_w` | float | 测量窗口内平均功率（W） |
| `energy_total_j` | float | 单样本平均总能耗（J） |
| `energy_incremental_j` | float | 扣除空闲基线后的单样本增量能耗（J） |
| `energy_source_type` | string | `measured_external` / `measured_onboard` / `estimated` |
| `filter_score` | float/empty | 筛选路径输出的置信度分数（非筛选路径为空） |
| `gt_target_count` | int | 该样本真值标注目标总数 |
| `tp` | int | 地面统一下游判定器命中的真阳性数（未下传恒为 `0`） |
| `fp` | int | 假阳性数（未下传恒为 `0`） |
| `fn` | int | 漏检数（**未下传时恒等于 `gt_target_count`**） |
| `missed_positive_sample` | bool | 是否为被筛选误丢弃的含目标样本（`not transmitted and gt_target_count > 0`） |
| `psnr_db` | float/empty | 重建图像 PSNR（压缩路径辅助参考，非压缩或未下传为空） |
| `ssim` | float/empty | 重建图像 SSIM（压缩路径辅助参考） |
| `status` | string | `ok` 或具体失败异常枚举（如 `error_oom`、`error_decode`） |

### 6.4 下游调度/回放器兼容画像表：`outputs/sample_profiles.csv`

剔除 `is_warmup == true` 并按 `(sample_id, path_id)` 聚合中位数与均值，供下游星上计算与下传调度回放器直接读取：

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `sample_id` | string | 样本 ID |
| `path_id` | string | 路径 ID |
| `path_type` | string | 路径类型 |
| `transmitted` | bool | 是否下传 |
| `input_bytes` | int | 输入字节数 |
| `output_bytes` | int | 待下传字节数 |
| `volume_reduction_pct` | float | 传输体积缩减百分比（`0.0`–`100.0`） |
| `latency_ms_median` | float | 正式轮中位处理耗时（ms） |
| `latency_ms_p95` | float | 正式轮 P95 处理耗时（ms） |
| `energy_total_j_median` | float | 单样本中位总能耗（J） |
| `energy_incremental_j_median` | float | 单样本中位增量能耗（J） |
| `energy_source_type` | string | 能耗来源枚举 |
| `gt_target_count` | int | 真值目标数 |
| `tp` / `fp` / `fn` | int | 下游统一定标判定结果 |
| `sample_f1` | float | 单样本 F1（无目标且无误报时为 `1.0`） |
| `missed_positive_sample` | bool | 是否因筛选漏丢含目标样本 |

#### 路径级汇总文件

`summary.json` 保存 `run_id`、`paths` 和顶层展示字段 `energy_source_label`（旧文件可省略）。`summary_table.csv` 按 PathSummaryRecord 字段顺序导出，每行追加同名标签列。标签值为 `[Measured - External]`、`[Measured - Onboard]` 或 `[ESTIMATED]`。画像的载荷、传输决策与质量计数取首个成功正式轮；路径能耗为各画像能耗中位数之和，路径耗时分位数使用全部成功正式行。全部正式轮失败的样本路径组合不进入画像，其原始失败记录保留。

### 6.5 设备与实验溯源元数据：`outputs/device_and_run_metadata.json`

```json
{
  "schema_version": "1.0",
  "run_id": "run_20261210_150000Z",
  "generated_at_utc": "2026-12-10T15:00:00Z",
  "tool_version": "0.1.0",
  "git_commit": "a1b2c3d",
  "seed": 42,
  "protocol": {
    "warmup_runs": 3,
    "repeat_runs": 5,
    "interleave_paths": true,
    "cooldown_s": 1.0,
    "measurement_mode": "batch_loop",
    "min_energy_window_ms": 500.0
  },
  "device": {
    "os": "Linux-6.6-aarch64",
    "cpu_model": "ARM Cortex-A72",
    "ram_total_mb": 7812,
    "accelerator": "none",
    "python_version": "3.11.9"
  },
  "power_measurement": {
    "energy_source_type": "measured_external",
    "meter_name": "INA219_I2C_0x40",
    "measurement_scope": "whole_board_dc_input",
    "nominal_sample_hz": 100.0,
    "idle_baseline_s": 15.0,
    "idle_power_w_mean": 2.94,
    "idle_power_w_std": 0.05,
    "estimation_parameters": null
  },
  "dataset_snapshot": {
    "name": "public_civil_rs_ship_subset",
    "manifest_sha256": "...",
    "sample_count": 100,
    "positive_sample_count": 48,
    "total_gt_targets": 136
  },
  "evaluator_snapshot": {
    "task_type": "object_detection",
    "model_path": "data/models/ship_detector_frozen.onnx",
    "model_sha256": "...",
    "conf_threshold": 0.25,
    "iou_threshold": 0.50
  },
  "known_failures": []
}
```

---

### 6.6 A3 → A4 交付

`scripts/export_a3_delivery.py --run-dir DIR` 只读取 DIR 下的 `device_and_run_metadata.json`、`measurements_raw.csv` 和 `sample_profiles.csv`。两张交付表使用 UTF-8 CSV，按 `task_id` 升序，每图先 `direct_png` 后 `compress_jpeg_q60`。下列表头固定列顺序，不改变 §6.3–6.5 的输入契约。

#### 冻结实验身份

- 元数据 `dataset_snapshot` 的 `name` 必须为 `sen2ms_open_water_vessel_a3_20`，`manifest_sha256` 为 `b409ed5b21c5af28e9d271c79a8b2b5c956fdfbaa9a78dbc3386a18a841c3341`，`sample_count=20`、`positive_sample_count=10`、`total_gt_targets=11`。
- 导出器内置冻结清单 `manifest_a3_20.csv` 的 20 个有序 ID，由测试与清单逐项核对。原始表和画像的任务集合均须与冻结集合完全一致。重复性表固定取 `S2V_0002`、`S2V_0004`、`S2V_0005`、`S2V_0008`、`S2V_0015`，不随输入变化。
- 元数据顶层 `seed` 与 `protocol.seed` 均须为 42。协议须满足 `warmup_runs=1`、`repeat_runs=3`、`interleave_paths=true`。
- `protocol.pipelines` 依次且仅包含 `direct_png`（`direct_downlink`，`params={format: png}`）和 `compress_jpeg_q60`（`onboard_compress`，`params={codec: jpeg, quality: 60}`）。参数须完全一致，`description` 不参与校验。
- `evaluator_snapshot` 须满足 `task_type=object_detection`、`backend=builtin`、`model_path=data/models/sen2ms_ship_detector_frozen.json`、`model_sha256=886cfbcfe6a5599d299e2b2a4f4a1e7d660b262177c6d6599d91fc15a955a000`、`conf_threshold=0.40`、`iou_threshold=0.50`。

#### 任务成本表 `task_costs.csv` [ESTIMATED]

```csv
run_id,task_id,processing_mode,transmitted,input_bytes,output_bytes,latency_s,quality_f1,gt_target_count,tp,fp,fn,energy_j,energy_source_type
```

每图每路径一行，完整交付为 20 × 2 = 40 个唯一键。`run_id` 取自元数据，`task_id` 和 `processing_mode` 分别取画像的 `sample_id` 和 `path_id`。两张表均按这三个字段回查原始表的 `(run_id, sample_id, path_id)`，再按 `is_warmup` 和 `repeat_idx` 区分轮次。

| 字段 | 来源、单位与语义 |
| --- | --- |
| `transmitted` | 画像下传布尔值。两条路径均下传。 |
| `input_bytes`、`output_bytes` | 画像中的原始 PNG 和实际待传码流字节数，整数，原值保留。 |
| `latency_s` | 画像 `latency_ms_median / 1000`，正式轮星上处理耗时中位数，秒。 |
| `quality_f1` | 画像 `sample_f1`，无量纲，等于 `2TP / (2TP + FP + FN)`，分母为零取 1。任务合格线由 A4 场景独立设定，不导出合格布尔值。 |
| `gt_target_count`、`tp`、`fp`、`fn` | 画像中单图真值、命中、误报和漏检目标数，整数，重复轮不累加。 |
| `energy_j` | 画像 `energy_total_j_median`，单样本总能耗中位数，焦耳，原值保留。 |
| `energy_source_type` | 原样保留画像来源。本次交付只允许 `estimated`，展示标注为 **[ESTIMATED]**。 |

#### 耗时重复性表 `latency_repeatability.csv`

```csv
run_id,task_id,processing_mode,repeat_count,latency_min_s,latency_median_s,latency_max_s,latency_range_over_median_pct
```

取冻结清单按 `sample_id` 排序的前 5 个任务，每个任务两条路径，共 10 个唯一键。每组 `repeat_count = 3`，仅使用同键成功正式轮的 `latency_ms`。最小值、中位数、最大值分别除以 1000 得到秒值。波动百分比为 `(max - min) / median * 100`，中位数为零时报错，不设通过阈值，不剔除极值。

#### 完整性与失败保留

- 元数据须有非空运行 ID、20 个样本、1 轮预热和 3 轮正式的协议，且无已知失败。每行原始记录的运行 ID 必须与元数据一致。元数据 `power_measurement.energy_source_type`、全部原始行（含预热）、画像和成本表必须统一为 `estimated`，缺失、混用或出现实测来源均拒绝导出。
- 原始分组与画像必须恰好覆盖相同的 20 图双路径组合，画像键不得重复。同图两路径的输入字节和真值数须相同。按每图计一次的真值数复核正样本数和目标总数，两者均须与数据集快照一致。每组必须恰有 1 条预热（轮次 0）和 3 条正式记录（轮次 1、2、3），全部 `status=ok`。逐轮核对路径类型、下传决策、字节和质量计数，并校验单图 F1。
- 逐行检查原始记录（含预热）的 `decode_ms`、`compute_ms`、`encode_ms`、`latency_ms`、`energy_total_j` 和 `energy_incremental_j` 均为有限非负数。`latency_ms` 必须与 `decode_ms + compute_ms + encode_ms` 一致，按 `math.isclose` 比较，相对容差为 `1e-9`，绝对容差为 `1e-12` 毫秒。
- 独立复算三条正式记录的耗时、总能耗和增量能耗中位数，与画像逐项核对。预热保留供审计，不进入任何统计量。
- 三份审计输入须为运行目录内的文件，不接受符号链接。所有组通过校验后才写入两张交付表。任一输入缺失、错误行、缺组、重复轮次或核对不符均报错退出，保留原始输入及失败详情。若同一目录已有上次导出的普通 CSV 文件，校验失败时将这两张旧表移至独立的 `invalid-delivery-*` 子目录。禁止删错、补值或用部分成功的汇总冒充完整交付。

---

## 七、CLI 命令设计与核心模块约束

### 7.1 通过 `uv run` 执行的命令行接口

```bash
# 1. 校验固定样本清单、图像与冻结模型权重 SHA256
uv run rs-bench verify-dataset \
  --config configs/benchmark_sample.yaml

# 2. 执行完整基准测试（空闲基线 → 预热 → 正式重复 → 统一下游评测）
uv run rs-bench run \
  --config configs/benchmark_sample.yaml \
  --out outputs/run_sample

# 3. 从原始测量表重新生成样本画像与路径级汇总（支持审计复算）
uv run rs-bench summarize \
  --raw outputs/run_sample/measurements_raw.csv \
  --metadata outputs/run_sample/device_and_run_metadata.json \
  --out outputs/run_sample

# 4. 生成对比可视化图表（体积-质量、耗时分布、能耗来源显式标注）
uv run rs-bench plot \
  --run-dir outputs/run_sample \
  --out outputs/run_sample/plots

# 5. 运行自动化测试与代码质量检查
uv run pytest -v
uv run ruff check src tests
```

### 7.2 架构解耦与编码不变量
1. **`evaluator.py` 独立于具体 `pipelines/`**：判定器只接收标准 RGB 图像（或 `None` 表示未下传）和真值标注，不感知输入来自直接下传、压缩还是筛选路径，从代码结构上杜绝双重标准。
2. **`power.py` 独立于图像处理逻辑**：通过上下文管理器 `with power_monitor.measure_window() as win:` 暴露统一能耗采集原语，确保切换外接仪表、RAPL/Jetson 传感器或估算兜底时无需修改 `runner.py` 或任何管线代码。
3. **`plotter.py` 必须使用无头安全后端（`matplotlib.use("Agg")`）**：保证在无桌面的 Linux 边缘板卡或 SSH 终端上稳定出图；凡展示能耗的图表，必须自动读取 `energy_source_type` 并在图标题或图例中显式打印 `[Measured - External]`、`[Measured - Onboard]` 或 `[Estimated]`。
4. **单样本故障隔离**：单张图像解码或推理失败时，在 `measurements_raw.csv` 中记录 `status = error_*` 并汇总至 `device_and_run_metadata.json` 的 `known_failures`，不静默跳过或伪造数据。

---

## 八、测试矩阵与实施计划

### 8.1 自动化测试矩阵（`uv run pytest`）
1. **统一质量判定一致性测试**：向评估器传入相同未改动图像，断言直接下传路径与无损压缩路径产出完全一致的 `TP/FP/FN` 与 F1/mAP。
2. **筛选漏检强制计入 FN 测试**：构造 4 张合成测试样本（2 张含共 5 个 GT 目标、2 张无目标），模拟筛选路径丢弃其中 1 张含 3 个目标的图像，断言 `transmitted == False`、`output_bytes == 0`、`fn == 3`、`missed_positive_sample == True`，且全局 Recall 严格按总分母 5 计算（最高不超过 `2/5 = 0.4`）。
3. **体积与零字节边界测试**：验证筛选丢弃（`output_bytes == 0`）不触发除零异常，且 `volume_reduction_pct == 100.0`。
4. **预热排除与重复聚合测试**：构造含 2 轮 `is_warmup=True`（故意注入极端耗时 9999 ms）和 3 轮 `is_warmup=False`（10/12/14 ms）的原始记录，断言汇总中位数严格等于 `12.0 ms` 且预热数据被保留在原始表中。
5. **能量积分与来源隔离测试**：对已知恒定功率与斜坡功率序列测试梯形积分及空闲基线扣除精度（误差 `< 1e-6`）；验证 `estimated` 后端绝不能输出 `measured_*` 标签，且混合不同 `energy_source_type` 聚合时主动报错拒绝静默合并。
6. **端到端离线烟雾测试**：在仓库内置的微型合成/公开样例（3–5 张图）上离线跑通 `verify-dataset → run → summarize → plot`，验证全部产物 Schema 完整且可复现。

### 8.2 里程碑规划

| 阶段 | 实施重点 | 阶段交付物 |
| :--- | :--- | :--- |
| **阶段 1** | 用 `uv` 初始化项目；锁定首批 20–30 张公开民用遥感固定样本及标注；在普通电脑跑通 `direct_downlink` 与 1 条压缩或筛选路径，输出逐样本记录 | 可现场演示的双路径逐样本测量记录表与最小运行脚本 |
| **阶段 2** | 冻结统一下游任务质量判定器（含筛选漏检计入 FN 逻辑）；扩展至完整固定样本集（50–200 张）与多参数档位配置（如多压缩质量或筛选阈值） | 完整双路径质量对比记录 + 漏检损失核查报告 + 单元测试 |
| **阶段 3** | 实现多后端 `power.py`（空闲基线、预热、重复轮次、`batch_loop` 模式）；优先部署到边缘板卡配合功率仪表/板载传感器完成实测（无板卡时明确执行估算对照并标注边界） | 含完整能耗数据与设备/仪表配置元数据的正式运行原始记录 |
| **阶段 4** | 完成 `aggregator.py`（导出 `sample_profiles.csv` 与 `summary.json`）、`plotter.py`、全套 `pytest` 测试、`scripts/run_reproduce.sh` 与完整 `README.md`，锁定 `uv.lock` | 自包含、可回查、他人可一键复现的完整提交包 |
