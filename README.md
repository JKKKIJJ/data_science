# 基于智能手机多传感器数据的人体活动识别

本项目在 UCI Smartphone HAR 的官方受试者划分上识别步行、上楼、下楼、坐姿、站立和躺卧。实验包括传统机器学习模型对比、特征筛选与降维、传感器消融及三种神经网络结构比较。

## 数据

从课程指定的 Kaggle 数据集下载并解压，把原始 `train.csv` 和 `test.csv` 放到项目的 `data/` 目录。训练集包含 7,352 个窗口、21 名受试者，测试集包含 2,947 个窗口、9 名受试者，两个受试者集合互斥。每个窗口有 561 个特征，另有 `subject` 和 `Activity` 两列。频带能量特征中的重复列名由 pandas 按原始列位置加后缀，每个数据列均保留。[Kaggle 下载](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones)

| 文件 | 字节数 | 本实验使用文件的 SHA-256 |
| --- | ---: | --- |
| `train.csv` | 48,138,764 | `1a6c4d94d3bc03968d8142a52e326ff047bdb24067e486dc1837a1b72bd0405f` |
| `test.csv` | 19,324,796 | `9d021ae3367f265d120b5a11c92f59ee6beccf65675c2f8ad669bfbe3019823c` |

三个入口也接受内含 `features.txt`、`activity_labels.txt`、`train/` 和 `test/` 的官方 `UCI HAR Dataset.zip`，此时将 `--data-dir` 指向该文件。使用 Kaggle CSV 可匹配论文实验记录中的输入哈希。[UCI 数据说明及引用](https://doi.org/10.24432/C54S4K)

## 复现 E1–E3

从项目目录执行以下命令。建议用 Python 3.10 或 3.11 创建独立环境，`requirements.txt` 固定正式实验使用的 NumPy、pandas、SciPy、scikit-learn、Matplotlib、joblib 和 threadpoolctl 版本。

Linux 或 macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -u run_experiments.py --data-dir data --output-dir results --jobs 6
```

Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -u .\run_experiments.py --data-dir .\data --output-dir .\results --jobs 6
```

`--jobs` 控制并行拟合数，可根据 CPU 核数和内存调整。用 `--smoke --output-dir results_smoke` 测试端到端流程时，每个模型和特征条件只使用第一组参数。

| 实验 | 内容 |
| --- | --- |
| E1 | 全特征下比较多数类基线、逻辑回归、RBF-SVM 和随机森林；以分组交叉验证平均 Macro-F1 选择参考学习模型。 |
| E2 | 固定参考模型类型，比较全特征、ANOVA F 排序后的 Pearson 去冗余及累计解释方差为 90% 和 95% 的 PCA。 |
| E3 | 固定参考模型类型，比较加速度、陀螺仪、两者组合，以及两者组合加入角度特征。 |

## 复现 E4

正式实验在 Linux 的两张 NVIDIA GeForce RTX 3090 上运行，使用 PyTorch `2.1.2+cu121` 和 CUDA 12.1。先安装 CUDA 12.1 wheel，再安装其余固定依赖。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/python -m pip install -r requirements-gpu.txt
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/python -u run_gpu_experiments.py --data-dir data --output-dir gpu_results --devices 0 1
```

`--devices` 接收进程可见的 CUDA 序号。每个设备运行独立进程，四种传感器输入各比较两种 MLP 隐层宽度并复用与 E1–E3 相同的五折。每张 GPU 完成 20 次交叉验证拟合和 2 次最终重拟合。E4 的 `cv_scores.csv` 和 `final_refits.csv` 记录设备、优化步数、峰值显存和运行时间。

## 复现 E5

E5 比较同样输入 561 维特征的单隐藏层 MLP 与传感器分支 MLP。两种结构均比较 64 和 128 两种总隐藏宽度，沿用 E4 的分组划分、折内预处理、优化器和训练轮数。传感器分支分别编码加速度和陀螺仪，拼接两个隐向量与 7 维角度特征后进行线性分类。

在上述 PyTorch 环境中运行以下命令。物理 2 号卡是进程内唯一可见的 CUDA 设备，对应 `--devices 0`。

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
  .venv/bin/python -u run_simple_networks.py --data-dir data \
  --output-dir simple_results --devices 0
```

物理 2 号卡完成 20 次交叉验证拟合和 2 次最终重拟合。`simple_results` 保存网络参数量、逐窗口预测、各折分数和设备记录。

## 验证与输出

- 所有实验按受试者进行五折分组，随机种子为 42。`subject` 用于分组及误差汇总，`Activity` 为标签。依赖拟合的预处理使用当折训练数据，参数选择使用训练集交叉验证，最终模型在官方测试集评估。
- CSV 采用 UTF-8 BOM，分数以 0–1 记录，`*_pp` 列以百分点记录。混淆矩阵中行对应真实类别，列对应预测类别。
- 每个输出目录包含 `summary.json`、`tables/` 和 `figures/`。`summary.json` 记录数据哈希、校验统计、选定模型及主要结果，同时注明是否为烟雾测试。

| 产物 | 文件 |
| --- | --- |
| 数据校验和特征分组 | `results/tables/dataset_distribution.csv`、`sensor_groups.csv`、`cv_splits.csv` |
| 行为特征与降维分析 | `results/tables/feature_statistics.csv`、`high_correlations.csv`、`pearson_selection.csv`、`pca_variance.csv` |
| E1–E3 对比与贡献 | `results/tables/model_comparison.csv`、`reduction_comparison.csv`、`sensor_comparison.csv`、`sensor_contributions.csv`、`cv_scores.csv` |
| E4 模型与 GPU 运行记录 | `gpu_results/tables/model_comparison.csv`、`cv_scores.csv`、`final_refits.csv`、`test_predictions.csv` |
| E5 结构比较与 GPU 运行记录 | `simple_results/tables/model_comparison.csv`、`cv_scores.csv`、`final_refits.csv`、`test_predictions.csv` |
| 分类与误差分析 | 三个结果目录中的 `tables/class_metrics.csv`、`confusion_counts.csv`、`confusion_normalized.csv`、`top_confusions.csv`、`subject_confusions.csv` |
| 论文插图 | `results/figures/` 中的数据分布、特征分布、相关热力图、PCA 方差和混淆矩阵，`gpu_results/figures/` 与 `simple_results/figures/` 中的网络混淆矩阵 |

源代码入口为 `run_experiments.py`、`run_gpu_experiments.py` 和 `run_simple_networks.py`。共享的数据校验、分组和绘图代码位于 `har_data.py` 和 `har_figures.py`。

## 许可证

代码采用 MIT 许可证。[LICENSE](LICENSE)
