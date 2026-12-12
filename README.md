# rs-task-bench

在同一固定样本集上比较直接下传、星上压缩和星上筛选的待传字节、星上耗时、计算能耗和地面任务质量。默认配置含原始 PNG、两档 JPEG、一档 WebP 和两个筛选阈值。各路径共用同一个冻结评估器；丢弃的正样本仍贡献全部漏检目标（FN），PSNR 和 SSIM 仅供重建质量参考。

## 环境与快速复现

使用 Python 3.11（见 `.python-version`）、Bash 和 uv。普通 Linux 电脑或 ARM64 边缘板均可使用内置模型。首次准备环境时安装 uv，并在仓库根目录按锁文件同步依赖。离线机器需提前准备对应平台的依赖缓存或已同步环境。

```bash
python3 -m pip install uv
uv sync --frozen
# 按需要选择，也可组合多个 --extra
uv sync --frozen --extra onnx
uv sync --frozen --extra torch
uv sync --frozen --extra nvml
```

运行 `./scripts/run_reproduce.sh` 即可依次校验输入、测量、独立复算并出图。脚本启用 uv 的冻结和离线模式。可用 `CONFIG=configs/my_run.yaml OUT_DIR=outputs/my_run ./scripts/run_reproduce.sh` 指定配置和输出目录。每次实验宜使用单独目录，以便保留原始记录。各步骤也可独立运行：

```bash
export UV_OFFLINE=1 UV_FROZEN=1
uv run rs-bench verify-dataset --config configs/benchmark_sample.yaml
uv run rs-bench run --config configs/benchmark_sample.yaml --out outputs/run_sample
uv run rs-bench summarize --raw outputs/run_sample/measurements_raw.csv \
  --metadata outputs/run_sample/device_and_run_metadata.json --out outputs/run_sample
uv run rs-bench plot --run-dir outputs/run_sample --out outputs/run_sample/plots
```

`run` 已生成汇总。单独使用 `summarize` 时只需同一次运行的原始 CSV 与元数据 JSON，可在另一台机器上复算。位于 `configs/` 的配置以该目录的上一级为输入根目录，其他配置以文件所在目录为根；输出路径相对于调用命令的工作目录。

## 数据与冻结模型

仓内固定集由 `scripts/generate_sample_dataset.py` 使用固定种子合成，含 24 张 256 × 256 RGB 海面舰船切片（12 张正样本、12 张负样本、24 个目标）。内置冻结 JSON 分别定义亮度对比检测器和轻量筛选器。它们适合检验流程，真实遥感场景中的检测效果需用独立数据验证。若需复查生成过程，可用 `uv run python scripts/generate_sample_dataset.py --out /tmp/rs-samples` 在新目录生成副本。

接入 HRSC2016、Airbus Ship、DIOR 等民用检测数据或 EuroSAT 分类数据时，先在本地准备授权子集、匹配任务的冻结模型与标注，在配置中记录名称、来源和 SHA256。按以下顺序编写 UTF-8 清单：

```csv
sample_id,image_relpath,annotation_relpath,sha256,width,height,channels,has_target,gt_target_count,split_tag
```

图像和标注路径相对于清单目录，摘要对应实际图像文件字节。每份标注 JSON 包含匹配的 `sample_id`、`task_type`、`has_target`，检测任务使用 `boxes`（左闭右开的像素坐标 `x1,y1,x2,y2` 和 `label`）；分类任务填写 `label`，并定义正类与背景类。筛选实验需同时有正负样本。权重清单 `data/models/checksums.sha256` 中的文件名相对于该清单目录。校验失败时 CLI 输出诊断，运行期只读取本地文件。

公开数据配置 `configs/benchmark_public_vessel.yaml` 使用 `data/public_vessel/` 中的 60 张 128 × 128 真彩色切片（36 张含船共 39 个目标，24 张无船）。图像取自 Zenodo 上的 [Sentinel-2 Multispectral Vessel Dataset](https://doi.org/10.5281/zenodo.15571607)（CC BY 4.0），为数据集发布的预览 PNG 原件。子集只收录元数据标注为纯水域的切片，云量不限，并排除了 129 × 129 的预览图。

`sen2ms_*` 冻结模型的参数由 `scripts/calibrate_public_vessel_models.py` 在另外 100 张不进入仓库的校准切片上确定，校准集与基准集没有重叠。检测器在校准集上的 F1 为 0.423。筛选器阈值 0.50 和 0.75 分别对应 100% 和 90% 的校准正样本召回率。内置亮度对比模型在真实 10 m 影像上的检出能力有限，无船切片依据 AIS 标注，未开启 AIS 的船只会被计为误检，解读该配置的质量指标时需要考虑这两点。

重新生成子集和模型需要先下载压缩包，再依次运行两个脚本。校准结果若改变了模型文件，需要同步更新配置和 `checksums.sha256` 中的摘要：

```bash
curl -L -o SEN2MS_Vessel_BBoxes.zip "https://zenodo.org/records/15571607/files/SEN2MS_Vessel_BBoxes.zip?download=1"
uv run python scripts/prepare_public_vessel_subset.py --zip SEN2MS_Vessel_BBoxes.zip --calibration-out /tmp/rs-sen2ms-calibration
uv run python scripts/calibrate_public_vessel_models.py --calibration-dir /tmp/rs-sen2ms-calibration
```

## 执行与测量边界

runner 固定随机种子，采集空闲基线，执行预热与正式重复，再由聚合器导出结果。各管线读取编码文件，在星上窗口内完成读取/解码、计算、编码。地面重建和评估在窗口结束后执行。体积使用实际文件和待下传载荷的字节数。短窗口在 auto 模式下循环执行，按循环次数摊分能耗。样例默认配置为 3 轮预热、5 轮正式重复、2.0 s 空闲基线、0.1 s 冷却间隔与 50 ms 最小能耗窗口（约 1 分钟可完成全量 24 样本 × 6 路径复现）；在边缘板卡配合低刷新率外接功率计实测时，建议按 `SPEC.md` 调高至 `idle_baseline_s: 15.0`、`cooldown_s: 1.0` 与 `min_energy_window_ms: 500.0`。

按设备实际情况填写 `configs/device_profile.yaml` 的硬件型号、加速器、供电、仪表、采样率、校准说明和测量范围。实际 OS、CPU、内存、可读温度、仪表域与基线保存在运行元数据中。

| 来源 | 仪表与口径 |
| --- | --- |
| `measured_external` | 外接仪表同步 CSV（如 INA219 或 USB 功率计）；按记录的供电轨、时间覆盖与测量边界解释整板输入能耗。 |
| `measured_onboard` | RAPL、Jetson INA 或 NVML；能耗仅覆盖被读取的 CPU 包、板载电源轨或 GPU 域。 |
| `estimated` | **[ESTIMATED]** 使用测量窗口时长乘假设功率。样例档案假设空闲 3.0 W、活动 6.5 W，参数与出处记录在 `power_measurement.estimation_parameters`。 |

auto 后端探测可用仪表，档案允许时回退估算。功率序列作梯形积分，累计计数器取差；增量能耗从总能耗扣除同窗口空闲基线并下限截零。此范围只覆盖星上处理，未测量无线传输或地面推理能耗。跨设备比较前需核对仪表范围、供电和热状态；来源标签相同也可能测量不同电源域。

## 输出与审计

| 文件 | 内容 |
| --- | --- |
| `measurements_raw.csv` | 30 列，保留每个样本的路径、轮次、预热标记、状态、循环数、资源和质量观测。 |
| `device_and_run_metadata.json` | 运行 ID、环境与协议、冻结数据及评估器快照、功耗假设、探测及样本失败详情。 |
| `sample_profiles.csv` | 18 列，每个成功测得的样本/路径一行，含体积、耗时中位数与 P95、能耗中位数、质量计数。 |
| `summary.json`、`summary_table.csv` | 每条路径一次遍历的总字节、样本能耗中位数之和、全体成功正式行的耗时分位数、汇总 F1、基线保持率和来源标签。 |
| `plots/` | `volume_vs_quality.png`、`latency_distribution.png`、`energy_comparison.png`，支持无图形环境。 |

正式轮失败的观测只用于审计；全部正式轮失败的样本/路径组合没有画像。解读部分成功的路径时，将汇总的 `sample_count` 与数据集大小对照，并检查 `known_failures`。离散质量与载荷取首次成功正式轮，地面数据集级 mAP/Accuracy 取评估器快照；轮次不完整时对应快照指标可能为空。当直接下传 F1 为零或基线无有效观测时，质量保持率为空。能耗来源冲突会终止聚合或出图。

在已同步的开发环境中运行离线检查：

```bash
UV_OFFLINE=1 uv run ruff check src tests
UV_OFFLINE=1 uv run pytest -v
```

完整字段、公式和 CLI 契约见 [SPEC.md](SPEC.md)。
