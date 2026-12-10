# AGENTS.md

本文件为在 `rs-task-bench`（遥感图像任务性能测试台）仓库中工作的 AI 编码代理提供操作规范与架构约束。完整技术需求、公式、配置示例与输出字段以根目录 [SPEC.md](SPEC.md) 为唯一事实来源（Single Source of Truth）。

---

## 1. 项目概览与工作原则

- **项目目标**：构建可离线复现、测量口径严谨的民用遥感图像星上处理性能测试台，在同一固定样本集与同一冻结下游质量判定器下，对比 **直接下传（`direct_downlink`）** 与 **星上压缩（`onboard_compress`）/ 星上筛选（`onboard_filter`）** 的体积、耗时、下游任务质量与计算能耗，并导出可供下游调度/回放系统使用的标准化画像表。
- **先查后改**：本仓库按 `SPEC.md` 逐步构建与迭代。执行任何任务前，先检查当前工作区已有文件，再对照 `SPEC.md` 对应章节实现或修改，不偏离规范中已锁定的文件名、CLI 接口与数据契约。
- **科学客观**：严禁为“好看”伪造、平滑或静默过滤实验异常数据；实验结果如实反映权衡关系（允许支持、否定或尚不能判定原假设）。

---

## 2. 技术栈、环境与常用命令

- **包管理与布局**：使用 `uv` + `src/` 布局（`src/rs_bench/`）、`hatchling` 构建后端、Python `>=3.11`（`.python-version` 锁定 `3.11`）、CLI 入口 `rs-bench = "rs_bench.cli:app"`。
- **依赖分层**：
  - 核心依赖（轻量化，跨 x86/ARM64）：`numpy`、`pillow`、`pyyaml`、`pydantic`（v2）、`typer`、`matplotlib`、`scikit-image`、`psutil`。
  - 可选依赖组（`[project.optional-dependencies]`）：`onnx`（`onnxruntime`）、`torch`（`torch`、`torchvision`）、`nvml`（`nvidia-ml-py`）。
  - 开发依赖组（`[dependency-groups].dev`）：`pytest`、`ruff`。
- **边缘设备与离线原则**：
  - 核心运行路径严禁强绑定仅支持 x86 的二进制依赖，须兼容树莓派（ARM64）、Jetson 等边缘板卡。
  - **基准运行期 100% 离线**：严禁在运行或测试期间发起网络请求下载数据集或模型权重；缺失本地文件或 SHA256 不匹配时必须直接报错并指明路径与预期校验和。

### 常用命令

```bash
# 环境同步（严格遵循 uv.lock）
uv sync --frozen
uv sync --frozen --extra onnx   # 按需启用 onnx / torch / nvml

# 1. 校验样本清单、图像与冻结模型权重 SHA256
uv run rs-bench verify-dataset --config configs/benchmark_sample.yaml

# 2. 执行完整基准测试（空闲基线 → 预热 → 正式重复 → 统一下游评测）
uv run rs-bench run --config configs/benchmark_sample.yaml --out outputs/run_sample

# 3. 从原始记录重新聚合生成样本画像与汇总（审计复算）
uv run rs-bench summarize \
  --raw outputs/run_sample/measurements_raw.csv \
  --metadata outputs/run_sample/device_and_run_metadata.json \
  --out outputs/run_sample

# 4. 无头安全生成对比图
uv run rs-bench plot --run-dir outputs/run_sample --out outputs/run_sample/plots

# 5. 代码检查与测试（每次改动后必跑）
uv run ruff check src tests
uv run pytest -v
```

---

## 3. 目标目录结构与模块边界

```text
rs-task-bench/
├── .python-version
├── pyproject.toml / uv.lock / README.md / SPEC.md
├── configs/
│   ├── benchmark_sample.yaml          # 实验协议、数据集、评估器、功耗与路径配置
│   └── device_profile.yaml            # 设备硬件档案、仪表参数与估算兜底参数
├── data/
│   ├── samples/                       # manifest.csv, images/, annotations/
│   └── models/checksums.sha256        # 冻结下游模型与星上模型权重校验和
├── src/rs_bench/
│   ├── models.py                      # Pydantic v2 配置模型与输出记录 Schema
│   ├── dataset.py                     # 样本清单加载、标注解析、SHA256 校验
│   ├── pipelines/
│   │   ├── base.py                    # ProcessingPipeline 抽象基类与 PipelineOutput
│   │   ├── direct.py                  # direct_downlink 直接下传基线
│   │   ├── compress.py                # onboard_compress 星上压缩 + 地面解码重建
│   │   └── filter.py                  # onboard_filter 星上轻量筛选与传输决策
│   ├── evaluator.py                   # 统一下游质量判定器（含筛选漏检 FN 惩罚）
│   ├── power.py                       # 多后端能耗采集（external / onboard / estimated）
│   ├── runner.py                      # 基准状态机（基线→预热→重复→故障隔离）
│   ├── aggregator.py                  # 原始记录聚合、sample_profiles 与 summary 导出
│   ├── plotter.py                     # 无头安全（Agg）图表生成
│   └── cli.py                         # Typer CLI (verify-dataset/run/summarize/plot)
├── scripts/run_reproduce.sh           # 一键离线复现脚本
├── tests/                             # test_evaluator / test_power / test_pipelines / test_runner_e2e
└── outputs/                           # 正式运行产物输出目录
```

### 强制架构解耦规则

1. **`evaluator.py` 严禁依赖或感知 `pipelines/`**：判定器只接收标准 RGB 图像（或 `None` 表示未下传）与真值标注，不分支判断输入来源路径，从结构上杜绝双重评测标准。
2. **`power.py` 严禁耦合图像处理或管线逻辑**：统一通过上下文管理器 `with power_monitor.measure_window() as win:` 暴露采样原语；切换 `external_csv`、`rapl`、`jetson_ina`、`nvml`、`estimated` 后端时不得修改 `runner.py` 或任何管线实现。
3. **`plotter.py` 必须无头安全**：文件顶部在导入 `pyplot` 前显式调用 `matplotlib.use("Agg")`，确保在无图形界面的 Linux 边缘板卡或 SSH 会话中稳定出图。

---

## 4. 不可违反的核心不变量（红线规则）

任何实现与重构都必须严格满足以下不变量：

### 4.1 统一质量判定与筛选漏检惩罚
- 所有路径必须送入**同一份初始化的冻结下游评估器**，使用完全一致的预处理、置信度阈值（`conf_threshold`）、NMS IoU 阈值（`iou_threshold`）与真值标注。
- `psnr_db` / `ssim` 仅作为压缩路径的辅助参考列，**严禁**作为主质量指标替代下游任务指标（Precision / Recall / F1 / mAP@0.5 或分类指标）。
- **未下传样本强制空预测**：当 `transmitted == False` 时，严禁将样本移出评测分母：
  - 目标检测任务：`TP = 0`，`FP = 0`，`FN = gt_target_count`；若 `gt_target_count > 0`，`missed_positive_sample = True`。
  - 分类备选任务：预测类别强制置为 `NEGATIVE / BACKGROUND`，真阳性样本被丢弃直接计入 `FN`。
- 筛选路径测试样本集必须同时包含正样本（`has_target=true`）与负样本（`has_target=false`）。

### 4.2 体积计量与防除零铁律
- `input_bytes` 与 `output_bytes` 必须严格按**实际存储/待下传的二进制码流字节数**计量，**严禁**用未压缩 RGB 内存张量大小（`H * W * 3`）充当 `input_bytes` 夸大压缩比。
- 筛选丢弃时必须满足：`transmitted = False`、`output_bytes = 0`、`ground_payload = None`。
- 始终优先使用防除零指标：`output_ratio = output_bytes / input_bytes`、`volume_reduction_pct = (1 - output_bytes / input_bytes) * 100`；仅当 `output_bytes > 0`（或总输出字节 `> 0`）时计算 `compression_ratio = input_bytes / output_bytes`。

### 4.3 星上与地面计时/能耗边界
- 统一使用单调高精度时钟 `time.perf_counter_ns()` 计时，分项记录 `decode_ms`、`compute_ms`、`encode_ms` 及 `latency_ms = decode_ms + compute_ms + encode_ms`。
- 压缩路径的**地面解码重建**过程与下游评估器推理过程，**严禁**计入星上处理耗时与星上能耗。

### 4.4 实验执行时序、预热与短耗时批次测量
- 严格执行 4 阶段状态机：**固定随机种子与空闲基线采集（`idle_baseline_s`） → 预热轮（`warmup_runs`） → 正式重复轮（`repeat_runs`，支持 `interleave_paths` 与 `cooldown_s`） → 聚合导出**。
- 预热轮记录**必须保留**在 `measurements_raw.csv` 中且标记 `is_warmup = true`（用于审计），但 `aggregator.py` 计算 `sample_profiles.csv` 与 `summary*` 时**必须全部剔除**。
- 在 `measurement_mode == "auto"` 下，当单样本耗时短于 `min_energy_window_ms` 时自动切换到 `batch_loop` 模式连续循环执行 $K$ 次，将总积分能耗除以 $K$ 得到单样本能耗，并如实记录 `measurement_mode = "batch_loop"` 与 `loop_count = K`。

### 4.5 能耗积分与实测/估算强隔离
- 功率时序 $\{(t_j, P_j)\}$ 采用梯形数值积分计算 `energy_total_j`，增量能耗为 `energy_incremental_j = max(0.0, energy_total_j - idle_power_w_mean * duration_s)`。
- 读取硬件累计能量计数器（如 Intel RAPL `energy_uj`、NVML `total_energy_mj`）时必须处理计数器回绕（`max_energy_range_uj`）。
- `energy_source_type` 严格限定为三选一枚举，禁止缺省或混用：
  - `measured_external`（外接功率计，如 Monsoon / INA219 / USB 功率计 CSV）
  - `measured_onboard`（板载/片上传感器，如 RAPL / Jetson INA3221 / NVML / RPi PMIC）
  - `estimated`（无传感器兜底估算模型）
- **`estimated` 后端严禁输出 `measured_*` 标签**；聚合器检测到混用不同 `energy_source_type` 时必须主动抛错，禁止静默合并。
- 所有展示能耗的汇总表与图表必须自动读取 `energy_source_type` 并显式标注来源：图标题/图例标注 `[Measured - External]`、`[Measured - Onboard]` 或 `[Estimated]`（估算模式下表格与图表标题显著标明 `[ESTIMATED]`）。

### 4.6 单样本故障隔离与可追溯性
- 单张图像解码、处理或推理异常时，必须在 `measurements_raw.csv` 中落盘 `status = error_*`（如 `error_decode`、`error_oom`）并将失败摘要记录至 `device_and_run_metadata.json` 的 `known_failures`，不得静默跳过或伪造结果。
- 汇总结果必须支持仅从 `measurements_raw.csv` + `device_and_run_metadata.json` 通过 `rs-bench summarize` 离线完全复算。

---

## 5. 核心接口与数据契约摘要

修改任何配置或输出字段时，须同步更新 `src/rs_bench/models.py`、读写模块、单元测试与 [SPEC.md](SPEC.md)。

- **管线返回结构（`pipelines/base.py` -> `PipelineOutput`）**：
  `transmitted: bool`、`input_bytes: int`、`output_bytes: int`、`decode_ms: float`、`compute_ms: float`、`encode_ms: float`、`ground_payload: bytes | None`、`filter_score: float | None = None`。
- **样本清单（`data/samples/manifest.csv`）**：
  `sample_id, image_relpath, annotation_relpath, sha256, width, height, channels, has_target, gt_target_count, split_tag`。
- **逐样本原始记录（`outputs/.../measurements_raw.csv`）**：
  `run_id, timestamp_utc, path_id, path_type, sample_id, repeat_idx, is_warmup, measurement_mode, loop_count, transmitted, input_bytes, output_bytes, decode_ms, compute_ms, encode_ms, latency_ms, peak_rss_mb, avg_power_w, energy_total_j, energy_incremental_j, energy_source_type, filter_score, gt_target_count, tp, fp, fn, missed_positive_sample, psnr_db, ssim, status`。
- **下游兼容样本画像（`outputs/.../sample_profiles.csv`）**：
  `sample_id, path_id, path_type, transmitted, input_bytes, output_bytes, volume_reduction_pct, latency_ms_median, latency_ms_p95, energy_total_j_median, energy_incremental_j_median, energy_source_type, gt_target_count, tp, fp, fn, sample_f1, missed_positive_sample`。
- **汇总与元数据产物**：
  - `summary.json`、`summary_table.csv`（路径级体积、耗时、质量、能耗与 `quality_retention_ratio` 汇总）；
  - `device_and_run_metadata.json`（含 `schema_version: "1.0"`、`run_id`、`generated_at_utc`、`tool_version`、`git_commit`、`seed`、`protocol`、`device`、`power_measurement`、`dataset_snapshot`、`evaluator_snapshot`、`known_failures`）；
  - `plots/*.png`（体积-质量权衡图、耗时分布图、能耗对比图）。

---

## 6. 测试矩阵与验收检查清单

实现或修改核心模块时，必须补充并确保以下测试全部通过（100% 离线、使用合成或仓内固定微型样例，不依赖外网与特定 GPU/传感器硬件）：

1. **`tests/test_evaluator.py`**
   - 同口径一致性：相同未改动图像经 `direct_downlink` 与无损压缩输入评估器，产出完全一致的 `TP/FP/FN` 与 F1/mAP。
   - 筛选漏检计入 FN：4 张合成图（2 张共含 5 个 GT 目标、2 张无目标），模拟丢弃其中 1 张含 3 个目标的样本，断言 `transmitted is False`、`output_bytes == 0`、`fn == 3`、`missed_positive_sample is True`，且全局 Recall 按分母 5 计算（`<= 2/5 = 0.4`）。
2. **`tests/test_pipelines.py`**
   - 体积按编码字节计量且 `output_bytes == 0` 时不触发除零异常、`volume_reduction_pct == 100.0`；压缩路径完成编码→地面解码闭环。
3. **`tests/test_power.py`**
   - 恒定功率与斜坡功率序列的梯形能量积分及空闲基线扣除精度误差 `< 1e-6`；计数器回绕处理正确。
   - `estimated` 后端绝不输出 `measured_*` 标签；混合不同 `energy_source_type` 聚合时主动报错拒绝合并。
4. **`tests/test_runner_e2e.py`**
   - 预热排除与重复聚合：2 轮 `is_warmup=True`（注入极端值 `9999 ms`）+ 3 轮 `is_warmup=False`（`10/12/14 ms`），断言原始表保留预热行，聚合中位数严格等于 `12.0 ms`。
   - 离线端到端烟雾测试：在内置 3–5 张微型样例上完整跑通 `verify-dataset -> run -> summarize -> plot`，校验全部输出文件存在且符合 Schema。

### 完成任务前的自检
- [ ] `uv run ruff check src tests` 无报错。
- [ ] `uv run pytest -v` 全部通过且无网络访问。
- [ ] 若改动依赖，已更新 `pyproject.toml` 与 `uv.lock`。
- [ ] 若改动 CLI、配置项或复现步骤，已同步更新 `scripts/run_reproduce.sh` 与 `README.md`。
