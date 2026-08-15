# ZINC–PING 代码目录说明

### 模拟数据原理

对于每个样本，我们随机生成协变量矩阵 X = [X₁, X₂]。我们在模拟研究的所有数据集中使用相同的回归系数 β_o = β_p = (1, 1)ᵀ。空间随机效应 W_o 和 W_p 从 Recta 等（2012）提出的多元高斯过程中生成。需要注意的是，高昂的计算成本使得仔细探索模型结构并将其扩展到更高维的情境变得困难。

$$
\begin{bmatrix} W_o \\ W_p \end{bmatrix} \sim N\left(
\begin{bmatrix} 0 \\ 0 \end{bmatrix},
\begin{bmatrix}
C(\cdot|\nu_o, \phi_o, \sigma^2_o) & \rho L_o L_p^T \\
\rho L_o L_p^T & C(\cdot|\nu_p, \phi_p, \sigma^2_p)
\end{bmatrix}
\right)
$$

其中 C(·|ν_o, φ_o, σ²_o) 和 C(·|ν_p, φ_p, σ²_p) 分别是 W_o 和 W_p 的协方差矩阵。ρ 表示同一位置发生和程度过程之间的交叉相关性。我们设 ρ=0.7 以施加中等程度的正交叉相关。L_o 和 L_p 分别是 C(·|ν_o, φ_o, σ²_o) 和 C(·|ν_p, φ_p, σ²_p) 的下三角 Cholesky 因子。协方差矩阵来自 Matérn 类（参见 Rasmussen 和 Williams, 2006; Rasmussen, 2004），参数为 ν_o=ν_p=0.5，σ²_o=σ²_p=1，φ_o=φ_p=0.2。我们使用指数协方差函数（ν=0.5）来生成一个"粗糙"的、非均方可微的潜在空间过程（Rasmussen, 2004）。

我们首先从潜在发生过程 O(s) 中生成实现，其潜在概率表面被建模为 π(s) = logit⁻¹(X(s)′β_O + W_O(s))。然后，我们从相应的程度分布 F̃(·|θ(s))（式 2）中生成具有空间变化强度（或均值）过程 θ(s) 的程度过程 P(s) 的实现。我们分别使用零截断泊松分布、对数正态分布、泊松分布和 Type I Tobit 分布来处理栅栏计数、栅栏半连续、混合计数和混合半连续的情况。对于栅栏计数和混合计数的情况，我们将潜在强度过程建模为 θ(s) = exp{X(s)′β_P + W_p(s)}。对于半连续模型，我们指定 θ(s) = (μ(s), τ²)，其中均值过程 μ(s) = X(s)′β_P + W_p(s)，方差 τ²=0.1。最后，观测数据从相应的空间两部模型 F(·|O(s), P(s)) 的分布中抽取。我们的模拟数据集在零值和非零值观测的数量上是平衡的（见补充材料的摘要）。

## zinc_ping：核心代码

### `synthetic.py`

负责生成模拟空间数据。

- `_exponential_covariance()`：根据空间位置距离构造指数协方差矩阵，对应 Matérn 核的 `ν=0.5` 情况。
- `make_spatial_demo()`：生成小型规则网格 Gamma hurdle 示例，主要用于快速测试。
- `make_ping_simulation()`：按照 Gamma–PING 结构生成与 ZINC–PING 模型匹配的数据。
- `make_lee_haran_semicontinuous()`：生成 Lee–Haran hurdle-lognormal 半连续空间数据，包括相关的发生过程和程度过程，并支持设置目标零值比例。

### `model.py`

负责定义 ZINC–PING 模型及似然函数。

### `sampler.py`

负责模型的 MCMC 后验采样。

### `prediction.py`

负责验证集空间位置的后验预测。

- 根据训练位置和验证位置构造 GP 条件预测算子。
- 将训练位置的后验潜在场外推到验证位置。
- 分别计算发生概率、正值条件均值、近零概率和最终无条件均值。
- 对 PING 乘积过程使用条件二阶矩计算测试位置的平方乘积期望。

### `evaluation.py`

负责数据划分和预测评价。

### `baselines.py`

负责实现模型比较中使用的基础方法。

- `ZERO`：所有位置都预测为零。
- `GPC`：使用高斯过程分类器预测正值发生概率。
- `GPR`：直接对完整响应进行高斯过程回归。
- `GPCR`：组合 GPC 与使用全部训练样本拟合的 GPR。
- `GPCR≠0`：组合 GPC 与仅使用正值样本拟合的 GPR。

### `benchmark.py`

负责组织完整的重复模拟实验。

## `notebooks/`：实验入口

### `model_comparison_experiment.ipynb`

核心实验 Notebook，负责：

1. 设置 `n=100/200/300` 与零比例 `30%/50%/70%` 的交叉场景；
2. 设置 80% 训练集和 20% 验证集；
3. 运行 ZERO、GPC、GPR、GPCR、GPCR≠0、ZIGP 和 ZINC–PING；
4. 汇总核心预测指标和尾部恢复指标；
5. 检查实际零比例和异常预测值；
6. 绘制模型比较图和代表场景的程度曲面。
