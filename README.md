# ZINC-PING 项目说明

本目录用于实现和测试 ZINC-PING 空间模型，包括模拟数据生成、模型拟合、后验预测、基线方法比较和实验结果整理。

## 主入口

项目当前的主入口是：

`notebooks/model_comparison_experiment.ipynb`

该 Notebook 负责配置模拟场景、运行模型比较、汇总评价指标并绘制实验结果。正常开展实验时，应优先从这里开始。

`notebooks/` 中的 CSV 文件是 Notebook 运行产生的结果或中间检查点，不是独立入口。

## 目录与模块

### `zinc_ping/`

项目的 Python 核心代码。

- `synthetic.py`：生成 Gamma-PING、Lee-Haran 半连续模型等模拟数据。
- `model.py`：定义 ZINC-PING 模型、配置参数和似然函数。
- `sampler.py`：执行 MCMC 后验采样。
- `prediction.py`：在测试位置计算发生概率、条件正值均值、近零概率和无条件均值。
- `evaluation.py`：划分训练集与测试集，并计算预测指标。
- `baselines.py`：实现 GPR、GPC、GPCR 等基础比较方法。
- `benchmark.py`：组织多场景、多次重复的模拟实验。
- `kernel_experiments.py`：用于比较不同核函数或空间相关设定。
- `plotting.py`：负责实验结果与空间曲面的绘图。
- `__init__.py`：统一导出常用类和函数。

### `notebooks/`

实验运行与结果展示目录。

- `model_comparison_experiment.ipynb`：主实验入口。
- `gamma_results*.csv`：Gamma 相关实验结果及检查点。
- `overnight_results*.csv`：较长时间运行的实验结果及检查点。
- `kernel_comparison_results.csv`：核函数比较结果。

### `tests/`

自动化测试，用于检查数据生成、模型维度、采样过程和评价指标是否正常。

### `references/`

论文和实验设计参考资料。目前包含 ZINC-PING 论文草稿。

### `PICAR_Z_Code-main/`

PICAR-Z 原始 R 代码及其辅助脚本，作为比较方法和数据生成机制的参考。它目前没有完整接入 Python 主实验 Notebook。

### `dataset/`

目前保存了南极 Ross Embayment 冰层厚度与表面高程数据，包括 `icethk.txt`、`srfelev.txt` 和元数据文件。

这部分数据集目前仍未完成清洗、字段说明、训练/测试划分和模型接口适配，因此尚未放入主实验流程。当前 Notebook 主要运行模拟实验，不能把 `dataset/` 中的数据视为已经完成的真实数据实验。

### `not reviewed/`

这里存放新补充但尚未正式审核、尚未并入主实验 Notebook 的第三章实验代码：

- `section3_protocol.py`：论文第三章两组模拟的数据生成规则和评价指标。
- `run_section3_smoke.py`：快速检查数据生成和指标计算是否能够运行。
- `run_section3_experiment.py`：运行 GPR 与 ZINC-1、ZINC-3、ZINC-5 的初步拟合实验。
- `tobit_semicontinuous_generator.py`：将 NIMBLE 半连续 Tobit 模型转换成 Python 数据生成脚本。
- `results/`：上述脚本产生的临时结果。

`not reviewed/` 中的内容目前只能视为实验草稿，原因包括：

- 尚未并入主入口 `model_comparison_experiment.ipynb`；
- ZIGP 和 PICAR-Z 比较方法尚未完整接入；
- Tobit 生成器暂时按 hurdle-Tobit 解释实现，仍需结合原始 `dTobit` 定义核对；
- 小规模运行结果只用于验证流程，不能直接作为论文最终结果；
- 论文要求的完整样本规模、100 次重复和正式 MCMC 设置尚未全部运行。

## 环境

主要依赖记录在 `requirements.txt` 中。

启动主 Notebook：

```powershell
conda activate zinc-ping
jupyter notebook notebooks/model_comparison_experiment.ipynb
```

运行测试：

```powershell
conda run -n zinc-ping python -m pytest tests/test_zinc_ping.py -q
```
