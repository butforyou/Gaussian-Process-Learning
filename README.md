# ZINC–PING 代码目录说明

本目录包含空间零膨胀模型的数据模拟、模型定义、MCMC 采样、测试集预测、评价指标和实验 Notebook。

## `zinc_ping/`：核心代码

### `synthetic.py`

负责生成模拟空间数据。

- `_exponential_covariance()`：根据空间位置距离构造指数协方差矩阵，对应 Matérn 核的 `ν=0.5` 情况。
- `make_spatial_demo()`：生成小型规则网格 Gamma hurdle 示例，主要用于快速测试。
- `make_ping_simulation()`：按照 Gamma–PING 结构生成与 ZINC–PING 模型匹配的数据。
- `make_lee_haran_semicontinuous()`：生成 Lee–Haran hurdle-lognormal 半连续空间数据，包括相关的发生过程和程度过程，并支持设置目标零值比例。

### `model.py`

负责定义 ZINC–PING 模型及似然函数。

- `ZINCPINGConfig`：保存 PING 因子数量、近零阈值、正值似然、lognormal 方差和交叉相关系数等固定配置。
- `ZINCPINGModel`：保存空间位置、响应和协变量，构造 GPflow 核矩阵，并计算 Bernoulli、Gamma 和 lognormal 似然。
- `posterior_quantities()`：根据一次参数状态计算发生概率、正值条件均值、近零概率和无条件均值。

### `sampler.py`

负责模型的 MCMC 后验采样。

- `elliptical_slice()`：实现高斯先验潜变量的椭圆切片采样。
- `ZINCPINGSampler`：依次更新发生过程、程度回归系数、PING 潜在因子和尺度参数。
- `MCMCResult`：保存保留的后验样本、潜在空间场、预测量和接受率。

### `prediction.py`

负责验证集空间位置的后验预测。

- 根据训练位置和验证位置构造 GP 条件预测算子。
- 将训练位置的后验潜在场外推到验证位置。
- 分别计算发生概率、正值条件均值、近零概率和最终无条件均值。
- 对 PING 乘积过程使用条件二阶矩计算测试位置的平方乘积期望。

### `evaluation.py`

负责数据划分和预测评价。

- `stratified_train_test_indices()`：按照零值/正值标签进行分层训练测试划分。
- `evaluate_predictions()`：计算 RMSE、MAE、F1、Accuracy、Precision、Recall、AUC 和 Positive RMSE。

### `baselines.py`

负责实现模型比较中使用的基础方法。

- `ZERO`：所有位置都预测为零。
- `GPC`：使用高斯过程分类器预测正值发生概率。
- `GPR`：直接对完整响应进行高斯过程回归。
- `GPCR`：组合 GPC 与使用全部训练样本拟合的 GPR。
- `GPCR≠0`：组合 GPC 与仅使用正值样本拟合的 GPR。

### `benchmark.py`

负责组织完整的重复模拟实验。

- `SimulationScenario`：定义样本量、目标零比例、空间相关参数和数据生成参数。
- `fit_one_model()`：拟合一次 ZIGP 或 ZINC–PING，并在验证集上预测。
- `shape_diagnostics()`：计算 Surface RMSE、Tail RMSE、Peak Jaccard、Q95 Ratio 和峰度误差。
- `run_repeated_benchmark()`：依次生成数据、分层划分、拟合全部模型、计算指标并保存检查点。

### `plotting.py`

负责绘制空间曲面和 MCMC 参数轨迹图。

### `__init__.py`

集中导出常用的模型、采样器、数据生成器、预测函数和评价函数，使它们可以直接从 `zinc_ping` 包导入。

## `notebooks/`：实验入口

### `model_comparison_experiment.ipynb`

核心实验 Notebook，负责：

1. 设置 `n=100/200/300` 与零比例 `30%/50%/70%` 的交叉场景；
2. 设置 80% 训练集和 20% 验证集；
3. 运行 ZERO、GPC、GPR、GPCR、GPCR≠0、ZIGP 和 ZINC–PING；
4. 汇总核心预测指标和尾部恢复指标；
5. 检查实际零比例和异常预测值；
6. 绘制模型比较图和代表场景的程度曲面。

### 实验结果文件

- `overnight_results_checkpoint.csv`：实验过程中逐轮更新的临时检查点。
- `overnight_results.csv`：完整实验结束后保存的最终指标表。

## `tests/`：自动测试

### `test_zinc_ping.py`

检查以下功能是否正常：

- Gamma 和 lognormal 似然能否返回有限值；
- PING 和 Lee–Haran 数据生成器的输出形状与参数设置；
- 目标零比例校准；
- 短 MCMC 链能否运行并保存正确形状的样本；
- 程度回归系数能否更新；
- 分层数据划分和评价指标；
- 尖峰厚尾曲面诊断指标。

## 其他文件夹

- `docs/`：模型推导、代码导读和阶段性疑惑记录。
- `references/`：本地保存的论文原文。
- `requirements.txt`：Python 依赖及版本范围。
