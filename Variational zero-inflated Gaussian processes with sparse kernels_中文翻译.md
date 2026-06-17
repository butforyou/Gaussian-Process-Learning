# 变分零膨胀高斯过程与稀疏核

**作者：** Pashupati Hegde, Markus Heinonen, Samuel Kaski

**机构：** 赫尔辛基信息技术研究所 (HIIT)，阿尔托大学计算机科学系

**原文：** arXiv:1803.05036v1 [stat.ML] 2018年3月13日

---

## 摘要

零膨胀数据集（即存在过量零输出的数据集）在气候建模或稀有事件建模等问题中十分常见。传统的机器学习方法往往会高估非零值，导致性能不佳。我们提出了一类新颖的**零膨胀高斯过程（ZiGP）**模型，用于处理此类零膨胀数据集。该模型通过稀疏核实现：学习一个潜在的概率单位（probit）高斯过程，在信号缺失时能够将核矩阵的行和列置零。ZiGP 对于使强大的高斯过程网络更具可解释性尤为有用。我们引入了稀疏 GP 网络，其中通过稀疏混合信号实现可变阶潜在建模。我们为非平凡的随机变分推断推导了可处理的形式，从而实现对两种模型中稀疏核的可扩展学习。这种新颖的输出稀疏方法同时改善了对零膨胀数据的预测和潜在混合模型的可解释性。

---

## 1 引言

具有过量零输出观测的零膨胀定量数据集在许多领域中都很常见，例如气候与地球科学（Enke 和 Spekat, 1997; Wilby, 1998; Charles 等, 2004）、生态学（del Saz-Salazar 和 Rausell-Köster, 2008; Ancelet 等, 2009）、社会科学（Bohning 等, 1997）以及计数过程（Barry 和 Welsh, 2002）。传统的回归建模往往会低估零值并高估非零值（Andersen 等, 2014）。

构建零膨胀模型的常规方法是估计一个伯努利"开关"过程与泊松计数分布的混合（Johnson 和 Kotz, 1969; Lambert, 1992）。在栅栏（hurdle）模型中，一个二元"开关"过程决定是否跨越栅栏，而正向响应则由后续过程控制（Cragg, 1971; Mullahy, 1986）。栅栏模型类似于先进行分类，然后仅对正值训练连续预测器；而零膨胀模型则使用所有观测值进行回归。这两个阶段可以结合起来进行同时分类与回归（Abraham 和 Tan, 2010）。

目前尚未有针对零膨胀数据集的高斯过程模型被提出，因为其后验是高斯分布，不适合预测零值。针对部分相关问题，已有一些高斯过程模型被提出，如混合模型（Tresp, 2001; Rasmussen 和 Ghahramani, 2002; Lázaro-Gredilla 等, 2012）和变点检测（Herlands 等, 2016）。结构化 spike-and-slab 模型在结构化输入上放置平滑稀疏先验（Andersen 等, 2014）。

与其他方法不同，我们提出了一个贝叶斯模型，通过学习潜在预测函数，其协方差通过另一个在"开"和"关"状态之间切换的高斯过程进行稀疏化，从而形成零膨胀高斯过程模型。这种方法为高斯过程引入了预测精确零值的倾向，在具有过量零值的数据集中非常有用。

高斯过程网络（GPRN）是一种潜在信号框架，其中多输出数据通过一组潜在信号和混合权重高斯过程来解释（Wilson 等, 2012）。标准 GPRN 通常具有密集混合，将所有潜在信号组合用于所有输出。通过将零预测高斯过程应用于潜在混合模型，我们引入了稀疏 GPRN，其中潜在信号以稀疏而非密集的混合权重函数进行混合。稀疏模型引入了潜在信号的可变阶混合，从而产生更简单、更具可解释性的模型。我们在时空和多输出数据集的实验中展示了这两种性质。

### 主要贡献

1. 一种新颖的零膨胀高斯过程形式化：由潜在高斯过程和一个单独的"开-关"probit 连接高斯过程组成，能够将模型协方差的行和列置零。该新颖的稀疏核为 GP 增加了预测零值的能力。

2. 针对此类稀疏 probit 协方差的新颖随机变分推断（SVI），由于需要计算 GP 协方差关于 probit 连接过程的期望，这通常难以处理。我们推导了用于学习两个底层过程的 SVI。

3. 传统高斯过程网络（GPRN）的随机变分推断解决方案，通过充分纳入协方差，改进了早期的对角化平均场近似（Nguyen 和 Bonilla, 2013）。

4. 一种新颖的稀疏 GPRN，在混合矩阵中具有开关过程，导致稀疏和可变阶的潜在信号混合。

5. 稀疏 GPRN 的随机变分推断解决方案，其中 SVI 是针对完全 probit 连接协方差网络推导的。

这些方法的 TensorFlow Python 实现可在以下地址公开获取：
- [github.com/hegdepashupati/zero-inflated-gp](https://github.com/hegdepashupati/zero-inflated-gp)
- [github.com/hegdepashupati/gprn-svi](https://github.com/hegdepashupati/gprn-svi)

---

## 2 高斯过程

我们首先介绍传统高斯过程的基础知识。高斯过程（GP）是一类非参数、非线性贝叶斯模型（Rasmussen 和 Williams, 2006）。假设一个包含 $n$ 个输入的数据集 $\mathbf{X} = (\mathbf{x}_1, \ldots, \mathbf{x}_n)$（其中 $\mathbf{x}_i \in \mathbb{R}^D$）和带噪声的输出 $\mathbf{y} = (y_1, \ldots, y_n) \in \mathbb{R}^n$。观测值 $\mathbf{y} = \mathbf{f}(\mathbf{x}) + \boldsymbol{\epsilon}$ 被假设具有加性零均值噪声 $\epsilon \sim \mathcal{N}(0, \sigma_y^2)$，并对潜在函数 $f(\mathbf{x})$ 赋予零均值 GP 先验：

$$f(\mathbf{x}) \sim \mathcal{GP}(0, K(\mathbf{x}, \mathbf{x}'))$$ (1)

这定义了一个关于函数 $f(\mathbf{x})$ 的分布，其均值和协方差为：

$$\mathbb{E}[f(\mathbf{x})] = 0$$ (2)
$$\text{cov}[f(\mathbf{x}), f(\mathbf{x}')] = K(\mathbf{x}, \mathbf{x}')$$ (3)

对于任意输入集合 $\mathbf{X}$，函数值服从多元正态分布 $\mathbf{f} \sim \mathcal{N}(0, \mathbf{K}_{XX})$，其中 $\mathbf{f} = (f(\mathbf{x}_1), \ldots, f(\mathbf{x}_N))^T \in \mathbb{R}^n$，且 $\mathbf{K}_{XX} \in \mathbb{R}^{n \times n}$ 满足 $[\mathbf{K}_{XX}]_{ij} = K(\mathbf{x}_i, \mathbf{x}_j)$。高斯过程的关键性质在于：它们编码的函数会对相似的输入 $\mathbf{x}, \mathbf{x}'$ 预测相似的输出值 $f(\mathbf{x}), f(\mathbf{x}')$，相似度由核函数 $K(\mathbf{x}, \mathbf{x}')$ 决定。本文假设采用高斯 ARD 核：

$$K(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\left(-\frac{1}{2} \sum_{j=1}^{D} \frac{(x_j - x_j')^2}{\ell_j^2}\right)$$ (4)

其中 $\sigma_f^2$ 为信号方差，$\ell_1, \ldots, \ell_D$ 为各维度的长度尺度参数。

超参数 $\boldsymbol{\theta} = (\sigma_y, \sigma_f, \ell_1, \ldots, \ell_D)$ 的推断通常通过最大化边缘似然来完成：

$$p(\mathbf{y}|\boldsymbol{\theta}) = \int p(\mathbf{y}|\mathbf{f}) p(\mathbf{f}|\boldsymbol{\theta}) d\mathbf{f}$$ (5)

对于高斯似然，这会得到一个方便的边缘似然（称为证据）：$p(\mathbf{y}|\boldsymbol{\theta}) = \mathcal{N}(\mathbf{y}|0, \mathbf{K}_{XX} + \sigma_y^2\mathbf{I})$。

高斯过程为任意输入 $\mathbf{x}$ 定义了单变量正态预测后验分布 $f(\mathbf{x})|\mathbf{y}, \mathbf{X} \sim \mathcal{N}(\mu(\mathbf{x}), \sigma^2(\mathbf{x}))$，其预测均值和方差为：

$$\mu(\mathbf{x}) = \mathbf{K}_{xX}(\mathbf{K}_{XX} + \sigma_y^2\mathbf{I})^{-1}\mathbf{y}$$ (6)
$$\sigma^2(\mathbf{x}) = K_{xx} - \mathbf{K}_{xX}(\mathbf{K}_{XX} + \sigma_y^2\mathbf{I})^{-1}\mathbf{K}_{Xx}$$ (7)

其中 $\mathbf{K}_{Xx} = \mathbf{K}_{xX}^T \in \mathbb{R}^n$ 是 $\mathbf{X} \times \mathbf{x}$ 上的核列向量，$K_{xx} = K(\mathbf{x}, \mathbf{x}) \in \mathbb{R}$ 是标量。GP 回归的预测 $\mu(\mathbf{x}) \pm \sigma(\mathbf{x})$ 伴随着不确定性估计。

---

## 3 零膨胀高斯过程

我们引入了零膨胀高斯过程，与传统 GP 不同，它具有产生精确零预测的倾向（见图 1）。令 $g(\mathbf{x})$ 表示函数 $f(\mathbf{x})$ 的潜在"开-关"状态。我们对两个函数都假设 GP 先验，并建立联合模型：

$$p(\mathbf{y}, \mathbf{f}, \mathbf{g}) = p(\mathbf{y}|\mathbf{f}) p(\mathbf{f}|\mathbf{g}) p(\mathbf{g})$$ (8)

其中：

$$p(\mathbf{y}|\mathbf{f}) = \mathcal{N}(\mathbf{y}|\mathbf{f}, \sigma_y^2\mathbf{I})$$ (9)
$$p(\mathbf{f}|\mathbf{g}) = \mathcal{N}(\mathbf{f}|0, \Phi(\mathbf{g})\Phi(\mathbf{g})^T \odot \tilde{\mathbf{K}}_f)$$ (10)
$$p(\mathbf{g}) = \mathcal{N}(\mathbf{g}|\mu\mathbf{1}, \mathbf{K}_g)$$ (11)

稀疏值 $g(\mathbf{x})$ 通过标准正态累积分布函数（即 probit 链接函数）$\Phi : \mathbb{R} \to [0,1]$ 被压缩到 0 和 1 之间：

$$\Phi(g) = \int_{-\infty}^{g} \phi(z) dz = \frac{1}{2}\left(1 + \text{erf}\left(\frac{g}{\sqrt{2}}\right)\right)$$ (12)

其中 $\phi(z) = \frac{1}{\sqrt{2\pi}} e^{-\frac{1}{2}z^2}$ 是标准正态密度函数。结构化的 probit 稀疏性 $\Phi(\mathbf{g})$ 通过潜在稀疏函数 $g$ 的 GP 先验平滑地建模"开-关"。潜在函数 $f$ 始终被建模，但仅在"开"状态下可见。这种掩码效应同时类似于零膨胀模型和栅栏模型：底层潜在函数 $f$ 仅从非零数据中学习（类似栅栏模型），但函数 $f$ 也被允许预测零值（类似零膨胀模型）。

我们模型的关键部分是稀疏的 probit 稀疏化协方差 $\Phi(\mathbf{g})\Phi(\mathbf{g})^T \odot \mathbf{K}$，其中"开-关"状态 $\Phi(\mathbf{g})$ 能够在"关"状态时将核矩阵的行和列置零（见图 2f 的 probit 模式 $\Phi(\mathbf{g})\Phi(\mathbf{g})^T$ 和图 2b 的结果稀疏核）。当稀疏性 $g(\mathbf{x})$ 趋向负无穷时，probit 链接 $\Phi(g(\mathbf{x}))$ 接近零，导致函数分布接近 $\mathcal{N}(f_i|0,0)$，即 $f_i = 0$。实践中由于 $\Phi(g) > 0$ 且条件噪声方差项 $\sigma_y^2 > 0$，数值问题得以避免。

零膨胀高斯过程的边缘似然由于核的 probit 稀疏化而难以处理。我们推导了一个随机变分贝叶斯近似，并证明由于选择了 probit 链接函数，该近似是可处理的。

### 3.1 随机变分推断

标准高斯过程模型的推断难以扩展，因为复杂度随数据量 $n$ 以 $\mathcal{O}(n^3)$ 增长。Titsias (2009) 提出了一种使用 $m < n$ 个诱导变量的 GP 变分推断方法，计算复杂度降低到 $\mathcal{O}(m^3)$。该方法的新颖之处在于诱导点的位置和值可以被视为变分参数并进行优化。Hensman 等 (2013, 2015) 引入了更高效的具有因子化似然的随机变分推断（SVI），已在多达十亿数据点上得到验证（Salimbeni 和 Deisenroth, 2017）。该方法不能直接应用于稀疏核，因为需要计算协方差中 probit 乘积的期望。我们为零膨胀模型及其稀疏核推导了可处理的 SVI 下界，这对于使用 TensorFlow（Abadi 等, 2016）等框架的自动微分技术进行高效参数估计是必要的。

我们首先对潜在函数 $f(\cdot)$ 和稀疏函数 $g(\cdot)$ 应用诱导点增强：$f(\mathbf{z}_f) = \mathbf{u}_f$ 和 $g(\mathbf{z}_g) = \mathbf{u}_g$。我们为两个函数各放置 $m$ 个诱导点 $u_{f1}, \ldots u_{fm}$ 和 $u_{g1}, \ldots u_{gm}$。增强的联合分布为 $p(\mathbf{y}, \mathbf{f}, \mathbf{g}, \mathbf{u}_f, \mathbf{u}_g) = p(\mathbf{y}|\mathbf{f}) p(\mathbf{f}|\mathbf{g}, \mathbf{u}_f) p(\mathbf{g}|\mathbf{u}_g) p(\mathbf{u}_f) p(\mathbf{u}_g)$，其中：

$$p(\mathbf{f}|\mathbf{g}, \mathbf{u}_f) = \mathcal{N}(\mathbf{f}|\text{diag}(\Phi(\mathbf{g}))\mathbf{Q}_f\mathbf{u}_f, \Phi(\mathbf{g})\Phi(\mathbf{g})^T \odot \tilde{\mathbf{K}}_f)$$ (13)
$$p(\mathbf{g}|\mathbf{u}_g) = \mathcal{N}(\mathbf{g}|\mathbf{Q}_g\mathbf{u}_g, \tilde{\mathbf{K}}_g)$$ (14)
$$p(\mathbf{u}_f) = \mathcal{N}(\mathbf{u}_f|0, \mathbf{K}_{fmm})$$ (15)
$$p(\mathbf{u}_g) = \mathcal{N}(\mathbf{u}_g|0, \mathbf{K}_{gmm})$$ (16)

其中：

$$\mathbf{Q}_f = \mathbf{K}_{fnm}\mathbf{K}_{fmm}^{-1}$$ (17)
$$\mathbf{Q}_g = \mathbf{K}_{gnm}\mathbf{K}_{gmm}^{-1}$$ (18)
$$\tilde{\mathbf{K}}_f = \mathbf{K}_{fnn} - \mathbf{K}_{fnm}\mathbf{K}_{fmm}^{-1}\mathbf{K}_{fmn}$$ (19)
$$\tilde{\mathbf{K}}_g = \mathbf{K}_{gnn} - \mathbf{K}_{gnm}\mathbf{K}_{gmm}^{-1}\mathbf{K}_{gmn}$$ (20)

我们用相应下标表示函数 $f$ 和 $g$ 的核。$\mathbf{K}_{fnn}$ 是所有 $n$ 个数据点之间的核，$\mathbf{K}_{fnm}$ 是所有 $n$ 个数据点与 $m$ 个诱导点之间的核，$\mathbf{K}_{fmm}$ 是所有 $m$ 个诱导点之间的核（$g$ 类似）。

接下来，我们使用标准变分方法，为诱导点引入近似变分分布：

$$q(\mathbf{u}_f) = \mathcal{N}(\mathbf{u}_f|\mathbf{m}_f, \mathbf{S}_f)$$ (21)
$$q(\mathbf{u}_g) = \mathcal{N}(\mathbf{u}_g|\mathbf{m}_g, \mathbf{S}_g)$$ (22)

其中 $\mathbf{S}_f, \mathbf{S}_g \in \mathbb{R}^{m \times m}$ 是半正定方阵。变分联合后验为：

$$q(\mathbf{f}, \mathbf{g}, \mathbf{u}_f, \mathbf{u}_g) = p(\mathbf{f}|\mathbf{g}, \mathbf{u}_f) p(\mathbf{g}|\mathbf{u}_g) q(\mathbf{u}_f) q(\mathbf{u}_g)$$ (23)

我们最小化真实增强后验 $p(\mathbf{y}, \mathbf{f}, \mathbf{g}, \mathbf{u}_f, \mathbf{u}_g)$ 与变分分布 $q(\mathbf{f}, \mathbf{g}, \mathbf{u}_f, \mathbf{u}_g)$ 之间的 KL 散度，这等价于求解以下证据下界（ELBO）（如 Hensman 等 (2015) 所示）：

$$\log p(\mathbf{y}) \geq \mathbb{E}_{q(\mathbf{f})} \log p(\mathbf{y}|\mathbf{f}) - \text{KL}[q(\mathbf{u}_f, \mathbf{u}_g) \| p(\mathbf{u}_f, \mathbf{u}_g)]$$ (24)

其中我们定义：

$$q(\mathbf{f}) = \iiint p(\mathbf{f}|\mathbf{g}, \mathbf{u}_f) q(\mathbf{u}_f) p(\mathbf{g}|\mathbf{u}_g) q(\mathbf{u}_g) d\mathbf{u}_f d\mathbf{u}_g d\mathbf{g} = \int q(\mathbf{f}|\mathbf{g}) q(\mathbf{g}) d\mathbf{g}$$ (25)

其中变分近似可处理地写为：

$$q(\mathbf{g}) = \int p(\mathbf{g}|\mathbf{u}_g) q(\mathbf{u}_g) d\mathbf{u}_g = \mathcal{N}(\mathbf{g}|\boldsymbol{\mu}_g, \boldsymbol{\Sigma}_g)$$ (26)
$$q(\mathbf{f}|\mathbf{g}) = \int p(\mathbf{f}|\mathbf{g}, \mathbf{u}_f) q(\mathbf{u}_f) d\mathbf{u}_f = \mathcal{N}(\mathbf{f}|\text{diag}(\Phi(\mathbf{g}))\boldsymbol{\mu}_f, \Phi(\mathbf{g})\Phi(\mathbf{g})^T \odot \boldsymbol{\Sigma}_f)$$ (27)

其中：

$$\boldsymbol{\mu}_f = \mathbf{Q}_f \mathbf{m}_f$$ (28)
$$\boldsymbol{\mu}_g = \mathbf{Q}_g \mathbf{m}_g$$ (29)
$$\boldsymbol{\Sigma}_f = \mathbf{K}_{fnn} + \mathbf{Q}_f(\mathbf{S}_f - \mathbf{K}_{fmm})\mathbf{Q}_f^T$$ (30)
$$\boldsymbol{\Sigma}_g = \mathbf{K}_{gnn} + \mathbf{Q}_g(\mathbf{S}_g - \mathbf{K}_{gmm})\mathbf{Q}_g^T$$ (31)

我们额外假设似然 $p(\mathbf{y}|\mathbf{f}) = \prod_{i=1}^{N} p(y_i|f_i)$ 可因子化。求解方程 (24) 和 (25) 的最终 ELBO 为（详细推导见补充材料）：

$$\mathcal{L}_{ZI} = \sum_{i=1}^{N} \left\{ \log \mathcal{N}(y_i | \langle\Phi(g_i)\rangle_{q(g_i)} \mu_{fi}, \sigma_y^2) - \frac{1}{2\sigma_y^2}\left(\text{Var}[\Phi(g_i)] \mu_{fi}^2 + \langle\Phi(g_i)^2\rangle_{q(g_i)} \sigma_{fi}^2\right) \right\} - \text{KL}[q(\mathbf{u}_f)\|p(\mathbf{u}_f)] - \text{KL}[q(\mathbf{u}_g)\|p(\mathbf{u}_g)]$$ (32)

其中 $\mu_{fi}$ 是 $\boldsymbol{\mu}_f$ 的第 $i$ 个元素，$\sigma_{fi}^2$ 是 $\boldsymbol{\Sigma}_f$ 的第 $i$ 个对角元素（$g$ 类似）。期望是可处理的：

$$\langle\Phi(g_i)\rangle_{q(g_i)} = \Phi(\tilde{\mu}_{gi}), \quad \tilde{\mu}_{gi} = \frac{\mu_{gi}}{\sqrt{1 + \sigma_{gi}^2}}$$ (33)
$$\langle\Phi(g_i)^2\rangle_{q(g_i)} = \Phi(\tilde{\mu}_{gi}) - 2T\left(\tilde{\mu}_{gi}, \frac{\tilde{\mu}_{gi}}{\mu_{gi}}\right)$$ (34)
$$\text{Var}[\Phi(g_i)] = \Phi(\tilde{\mu}_{gi}) - 2T\left(\tilde{\mu}_{gi}, \frac{\tilde{\mu}_{gi}}{\mu_{gi}}\right) - \Phi(\tilde{\mu}_{gi})^2$$ (35)

Owen's T 函数 $T(a,b) = \phi(a) \int_0^b \frac{\phi(ax)}{1+x^2}dx$（Owen, 1956）在实践中具有高效的数值解法（Patefield 和 Tandy, 2000）。

该 ELBO 比标准高斯过程的随机变分下界（Hensman 等, 2013）复杂得多，这是由于 probit 稀疏化协方差的存在。该下界可能仅对 probit 链接函数 $\Phi(g)$ 的选择是可处理的，而其他链接函数（如 logit）将导致难以处理的下界，需要更慢的数值积分（Hensman 等, 2015）。

我们使用随机梯度上升技术优化 $\mathcal{L}_{ZI}$，优化对象包括：诱导位置 $\mathbf{z}_g, \mathbf{z}_f$，诱导值均值 $\mathbf{m}_f, \mathbf{m}_g$ 和协方差 $\mathbf{S}_f, \mathbf{S}_g$，稀疏性先验均值 $\mu$，噪声方差 $\sigma_y^2$，信号方差 $\sigma_f, \sigma_g$，以及高斯 ARD 核的各维度长度尺度 $\ell_{f1}, \ldots, \ell_{fD}, \ell_{g1}, \ldots, \ell_{gD}$。

---

## 4 高斯过程网络

高斯过程回归网络（GPRN）框架（Wilson 等, 2012）是一种高效的多目标回归问题模型，其中每个单独的输出是共享潜在函数的线性但非平稳的组合。形式化地，具有 $P$ 个输出的向量值输出函数 $\mathbf{y}(\mathbf{x}) \in \mathbb{R}^P$ 使用具有 $Q$ 个潜在值的向量值潜在函数 $\mathbf{f}(\mathbf{x}) \in \mathbb{R}^Q$ 和混合权重 $\mathbf{W}(\mathbf{x}) \in \mathbb{R}^{P \times Q}$ 建模：

$$\mathbf{y}(\mathbf{x}) = \mathbf{W}(\mathbf{x})[\mathbf{f}(\mathbf{x}) + \boldsymbol{\epsilon}] + \boldsymbol{\varepsilon}$$ (36)

其中对所有 $q = 1, \ldots, Q$ 和 $p = 1, \ldots, P$，我们假设 GP 先验和加性零均值噪声：

$$f_q(\mathbf{x}) \sim \mathcal{GP}(0, K_f(\mathbf{x}, \mathbf{x}'))$$ (37)
$$W_{qp}(\mathbf{x}) \sim \mathcal{GP}(0, K_w(\mathbf{x}, \mathbf{x}'))$$ (38)
$$\epsilon_q \sim \mathcal{N}(0, \sigma_f^2)$$ (39)
$$\varepsilon_p \sim \mathcal{N}(0, \sigma_y^2)$$ (40)

下标用于表示 $\mathbf{f}$ 和 $\mathbf{W}$ 的各个分量，其中 $p$ 和 $q$ 分别表示第 $p$ 个输出维度和第 $q$ 个潜在维度。我们在不失一般性的前提下假设共享的潜在噪声方差和输出噪声方差 $\sigma_f^2, \sigma_y^2$。函数 $\mathbf{f}$ 和 $\mathbf{W}$ 的分布已通过变分 EM（Wilson 等, 2012）或通过对角化潜在函数和混合函数的变分平均场近似（Nguyen 和 Bonilla, 2013）进行推断。

### 4.1 随机变分推断

在此，我们首先通过引入目前缺失的标准 GPRN 的 SVI 下界来扩展 Wilson 等 (2012) 和 Nguyen 和 Bonilla (2013) 的工作，然后在下一节中提出新颖的稀疏 GPRN 模型，并同样求解其 SVI 下界。

我们首先为潜在函数 $\mathbf{f}(\mathbf{x})$ 和混合权重 $\mathbf{W}(\mathbf{x})$ 引入诱导变量增强技术，其中 $\mathbf{u}_f, \mathbf{z}_f = \{\mathbf{u}_{fq}, \mathbf{z}_{fq}\}_{q=1}^{Q}$ 和 $\mathbf{u}_w, \mathbf{z}_w = \{\mathbf{u}_{wqp}, \mathbf{z}_{wqp}\}_{q,p=1}^{Q,P}$：

$$p(\mathbf{y}, \mathbf{f}, \mathbf{W}, \mathbf{u}_f, \mathbf{u}_w) = p(\mathbf{y}|\mathbf{f}, \mathbf{W}) p(\mathbf{f}|\mathbf{u}_f) p(\mathbf{W}|\mathbf{u}_w) p(\mathbf{u}_f) p(\mathbf{u}_w)$$ (41)

$$p(\mathbf{f}|\mathbf{u}_f) = \prod_{q=1}^{Q} \mathcal{N}(\mathbf{f}_q|\mathbf{Q}_{fq}\mathbf{u}_{fq}, \tilde{\mathbf{K}}_{fq})$$ (42)
$$p(\mathbf{W}|\mathbf{u}_w) = \prod_{q,p=1}^{Q,P} \mathcal{N}(\mathbf{w}_{qp}|\mathbf{Q}_{wqp}\mathbf{u}_{wqp}, \tilde{\mathbf{K}}_{wqp})$$ (43)
$$p(\mathbf{u}_f) = \prod_{q=1}^{Q} \mathcal{N}(\mathbf{u}_{fq}|0, \mathbf{K}_{fq,mm})$$ (44)
$$p(\mathbf{u}_w) = \prod_{q,p=1}^{Q,P} \mathcal{N}(\mathbf{u}_{wqp}|0, \mathbf{K}_{wqp,mm})$$ (45)

其中我们对 $\mathbf{W}(\mathbf{x})$ 和 $\mathbf{f}(\mathbf{x})$ 的每个分量有单独的核 $\mathbf{K}$ 和外推矩阵 $\mathbf{Q}$，形式如方程 (17-20) 所示。$\mathbf{w}$ 是 $\mathbf{W}$ 的向量化形式。变分近似为：

$$q(\mathbf{f}, \mathbf{W}, \mathbf{u}_f, \mathbf{u}_w) = p(\mathbf{f}|\mathbf{u}_f) p(\mathbf{W}|\mathbf{u}_w) q(\mathbf{u}_f) q(\mathbf{u}_w)$$ (46)
$$q(\mathbf{u}_{fq}) = \prod_{q=1}^{Q} \mathcal{N}(\mathbf{u}_{fq}|\mathbf{m}_{fq}, \mathbf{S}_{fq})$$ (47)
$$q(\mathbf{u}_{wqp}) = \prod_{q,p=1}^{Q,P} \mathcal{N}(\mathbf{u}_{wqp}|\mathbf{m}_{wqp}, \mathbf{S}_{wqp})$$ (48)

其中 $\mathbf{u}_{wqp}$ 和 $\mathbf{u}_{fq}$ 分别表示函数 $W_{qp}(\mathbf{x})$ 和 $f_q(\mathbf{x})$ 的诱导点。ELBO 现在可以表述为：

$$\log p(\mathbf{y}) \geq \mathbb{E}_{q(\mathbf{f}, \mathbf{W})} \log p(\mathbf{y}|\mathbf{f}, \mathbf{W}) - \text{KL}[q(\mathbf{u}_f, \mathbf{u}_w) \| p(\mathbf{u}_f, \mathbf{u}_w)]$$ (49)

其中变分分布分解为 $q(\mathbf{f}, \mathbf{W}) = q(\mathbf{f}) q(\mathbf{W})$，边缘分布的形式与方程 (28-31) 相同：

$$q(\mathbf{f}) = \int q(\mathbf{f}|\mathbf{u}_f) q(\mathbf{u}_f) d\mathbf{u}_f = \mathcal{N}(\mathbf{f}|\boldsymbol{\mu}_f, \boldsymbol{\Sigma}_f)$$ (50)
$$q(\mathbf{W}) = \int q(\mathbf{W}|\mathbf{u}_w) q(\mathbf{u}_w) d\mathbf{u}_w = \mathcal{N}(\mathbf{w}|\boldsymbol{\mu}_w, \boldsymbol{\Sigma}_w)$$ (51)

由于噪声项 $\boldsymbol{\varepsilon}$ 被假设为各向同性高斯，密度 $p(\mathbf{y}|\mathbf{W}, \mathbf{f})$ 在所有目标观测和维度上因子化。方程 (49) 中的期望项则简化为对第 $i$ 个观测和第 $p$ 个目标维度求解以下积分：

$$\sum_{i,p=1}^{N,P} \iint \log \mathcal{N}(y_{p,i}|\mathbf{w}_{p,i}^T \mathbf{f}_i, \sigma_y^2) q(\mathbf{f}_i, \mathbf{w}_{p,i}) d\mathbf{w}_{p,i} d\mathbf{f}_i$$ (52)

上述积分具有闭式解，得到最终 ELBO 为（见补充材料）：

$$\mathcal{L}_{GPRN} = \sum_{i=1}^{N} \left( \sum_{p=1}^{P} \log \mathcal{N}\left(y_{p,i} \Big| \sum_{q=1}^{Q} \mu_{wqp,i} \mu_{fq,i}, \sigma_y^2\right) - \frac{1}{2\sigma_y^2} \sum_{q,p=1}^{Q,P} \left( \mu_{wqp,i}^2 \sigma_{fq,i}^2 + \mu_{fq,i}^2 \sigma_{wqp,i}^2 + \sigma_{wqp,i}^2 \sigma_{fq,i}^2 \right) \right) - \sum_{q,p=1}^{Q,P} \text{KL}[q(\mathbf{u}_{wqp}, \mathbf{u}_{fq}) \| p(\mathbf{u}_{wqp}, \mathbf{u}_{fq})]$$ (53)

其中 $\mu_{fq,i}$ 是 $\boldsymbol{\mu}_{fq}$ 的第 $i$ 个元素，$\sigma_{fq,i}^2$ 是 $\boldsymbol{\Sigma}_{fq}$ 的第 $i$ 个对角元素（对 $W_{qp}$ 类似）。

---

## 5 稀疏高斯过程网络

在本节中，我们展示零膨胀 GP 如何作为即插即用组件用于其他标准模型。特别地，我们通过对混合矩阵分量添加稀疏性来提出对 GPRN 的重大修改。这对应于每个 $P$ 个输出是潜在 $Q$ 个函数的稀疏混合，即它们可以通过在混合函数中将其他部分置零来有效地使用 $Q$ 个潜在维度的任意子集。这使得混合更容易解释，并为每个输入 $\mathbf{x}$ 引入了可变数量的潜在函数来解释输出。潜在函数 $\mathbf{f}$ 也可以通过以下推导类似地进行稀疏化。

我们使用 probit 稀疏性对混合矩阵 $\mathbf{W}$ 扩展 GPRN，得到联合模型：

$$p(\mathbf{y}, \mathbf{f}, \mathbf{W}, \mathbf{g}) = p(\mathbf{y}|\mathbf{f}, \mathbf{W}) p(\mathbf{f}) p(\mathbf{W}|\mathbf{g}) p(\mathbf{g})$$ (54)

其中潜在函数 $\mathbf{f}$ 和混合矩阵 $\mathbf{W}$ 的所有单独分量都被赋予 GP 先验。我们对所有 $Q \times P$ 个混合函数 $W_{qp}(\mathbf{x})$ 编码稀疏项 $\mathbf{g}$：

$$p(W_{qp}|g_{qp}) = \mathcal{N}(\mathbf{w}_{qp}|0, \Phi(\mathbf{g}_{qp})\Phi(\mathbf{g}_{qp})^T \odot \mathbf{K}_w)$$ (55)

为了引入变分推断，联合模型使用三组诱导变量（$\mathbf{f}$、$\mathbf{W}$ 和 $\mathbf{g}$）进行增强。在如方程 (25-27) 中边缘化诱导变量后，边缘似然可以写为：

$$\log p(\mathbf{y}) \geq \mathbb{E}_{q(\mathbf{f}, \mathbf{W}, \mathbf{g})} \log p(\mathbf{y}|\mathbf{f}, \mathbf{W}) - \text{KL}[q(\mathbf{u}_f, \mathbf{u}_w, \mathbf{u}_g) \| p(\mathbf{u}_f, \mathbf{u}_w, \mathbf{u}_g)]$$ (56)

变分期望中的联合分布因子化为 $q(\mathbf{f}, \mathbf{W}, \mathbf{g}) = q(\mathbf{f}) q(\mathbf{W}|\mathbf{g}) q(\mathbf{g})$。此外，在高斯噪声假设下，期望项在所有观测和目标维度上因子化。关键步骤简化为求解以下积分：

$$\sum_{i,p=1}^{N,P} \iiint \log \mathcal{N}(y_{p,i}|(\mathbf{w}_{p,i} \odot \mathbf{g}_{p,i})^T \mathbf{f}_i, \sigma_y^2) \cdot q(\mathbf{f}_i, \mathbf{w}_{p,i}, \mathbf{g}_{p,i}) d\mathbf{w}_{p,i} d\mathbf{f}_i d\mathbf{g}_{p,i}$$ (57)

上述积分具有可处理的解，得到最终的稀疏 GPRN 证据下界（见补充材料）：

$$\mathcal{L}_{sGPRN} = \sum_{i=1}^{N} \left( \sum_{p=1}^{P} \log \mathcal{N}\left(y_{p,i} \Big| \sum_{q=1}^{Q} \mu_{wqp,i} \mu_{gqp,i} \mu_{fq,i}, \sigma_y^2\right) - \frac{1}{2\sigma_y^2} \sum_{q,p=1}^{Q,P} \left( (\mu_{gqp,i}^2 + \sigma_{gqp,i}^2) \cdot (\mu_{wqp,i}^2 \sigma_{fq,i}^2 + \mu_{fq,i}^2 \sigma_{wqp,i}^2 + \sigma_{wqp,i}^2 \sigma_{fq,i}^2) \right) - \frac{1}{2\sigma_y^2} \sum_{q,p=1}^{Q,P} \left( \sigma_{gqp,i}^2 \mu_{fq,i}^2 \mu_{wqp,i}^2 \right) \right) - \sum_{q,p=1}^{Q,P} \text{KL}[q(\mathbf{u}_{fq}, \mathbf{u}_{wqp}, \mathbf{u}_{gqp}) \| p(\mathbf{u}_{fq}, \mathbf{u}_{wqp}, \mathbf{u}_{gqp})]$$ (58)

其中 $\mu_{fq,i}, \mu_{wqp,i}$ 是 $\mathbf{f}(\cdot), \mathbf{W}(\cdot)$ 的变分期望均值（如方程 28, 29），$\mu_{gqp,i}$ 是 $g(\cdot)$ 的变分期望均值（如方程 33），方差类似。

---

## 6 实验

首先，我们展示所提出的方法如何用于具有零膨胀目标的回归问题。我们同时在模拟数据集和真实世界气候建模场景（芬兰降雨降水数据集，约 90% 为零值）上进行验证。最后，我们展示 GPRN 模型及其如何在 JURA 地质数据集中同时改善可解释性和预测性能。

所有实验中我们使用带有 ARD 的平方指数核。所有参数（包括诱导位置、值和方差以及核参数）都通过 TensorFlow（Abadi 等, 2016）平台上的随机 Adam 优化（Kingma 和 Ba, 2014）进行学习。

我们将我们的方法 ZiGP 与以下基线进行比较：Zero 投票、传统高斯过程回归（GPr）和分类（GPc）（使用 GPflow 包（Matthews 等, 2017）的 SVI 近似）。最后，我们还与先分类非零值、然后对所有数据点应用回归（GPcr）或仅对预测的非零值应用回归（GPcr≠0，栅栏模型）进行比较。

我们通过均方根误差和平均绝对误差记录预测性能。我们还通过最优模型的 F1 分数、准确率、精确率和召回率来比较模型预测真实零值的能力。

### 6.1 时空数据集

零膨胀情况常见于气候学和生态学领域。在本实验中，我们通过建模芬兰的降水量来展示所提出的方法。数据集包含 2018 年 7 月芬兰 105 个观测站点的每小时定量非负降水量观测值。数据集包含 113,015 个数据点，约 90% 为零降水量观测。数据输入是三维的：纬度、经度和时间。由于数据规模较大，本实验展示了变分推断的可扩展性。

我们随机将 80% 的数据用于训练，其余 20% 用于测试。我们仅沿时间维度进行分割，使得在单个测量时间点，所有位置同时属于训练集或测试集。

我们进一步利用数据的底层时空网格结构，通过 Kronecker 技术（Saatchi, 2011）以高效的方式进行推断。潜在过程的所有核被假设为可因子化：$\mathbf{K} = \mathbf{K}_{space} \otimes \mathbf{K}_{time}$，这允许在空间和时间网格上独立放置诱导点。

**表 1：降水数据集的结果**（见下），比较了基线方法（Zero；多数投票）、四种竞争方法和所提出的方法 ZiGP 在测试数据上的表现。各列列出了定量和定性性能标准，最佳性能以粗体显示。

| 模型 | RMSE | MAE | F1 | 准确率 | 精确率 | 召回率 |
|------|------|-----|-----|--------|--------|--------|
| Zero | 0.615 | 0.104 | 0.000 | 0.898 | 0.000 | 0.000 |
| GPc | - | - | 0.367 | 0.911 | 0.675 | 0.252 |
| GPr | 0.569 | 0.159 | 0.401 | 0.750 | 0.266 | 0.817 |
| GPcr | 0.589 | 0.102 | 0.366 | 0.911 | 0.679 | 0.251 |
| GPcr≠0 | 0.575 | 0.101 | 0.358 | 0.912 | 0.712 | 0.240 |
| **ZiGP** | **0.561** | 0.121 | **0.448** | 0.861 | 0.381 | 0.558 |

图 3 描绘了零膨胀 GP 模型在降水数据集上的各个分量。潜在支持函数（面板 c）建模了降雨的存在与否。它平滑地跟随每小时观测中降雨模式的变化。降水量由另一个潜在过程建模，两者的组合产生了稀疏预测。图 4 显示，ZiGP 模型的绝对误差分布明显更好，因为它精确识别了无雨情况。两种模型都能很好地拟合高降雨区域，但对于零值和接近零的区域，GPr 无法细化其小误差。表 1 表明，ZiGP 模型在实现最低均方误差的同时，也实现了最高的 F1 分数（该分数考虑了类别不平衡，类别不平衡会使基本的准确率、精确率和召回率指标偏向多数类）。

### 6.2 多输出预测

在本实验中，我们使用稀疏高斯过程回归网络（sGPRN）模型对多响应 Jura 数据集进行建模，并与标准 GPRN 作为基线进行比较。Jura 数据集包含瑞士 Jura 地区镉、镍和锌金属的浓度测量值。我们遵循 Wilson 等 (2012) 和 Nguyen 和 Bonilla (2013) 的实验流程。训练集包含 $n = 259$ 个观测，跨越 $D = 2$ 维地理空间位置，测试集包含 100 个独立位置。对两种模型，我们使用 $Q = 2$ 个潜在函数，并采用本文提出的随机变分推断技术。稀疏 GPRN 在混合权重中使用稀疏性诱导核。权重 $\mathbf{W}(\mathbf{x})$ 和支持 $\mathbf{g}(\mathbf{x})$ 的诱导点位置是共享的。核长度尺度被赋予形状参数 $\alpha = 0.3$、速率参数 $\beta = 1.0$ 的 gamma 先验以诱导平滑性。我们使用随机初始化训练两种模型各 30 次。

**表 2：Jura 数据集上稀疏 GPRN 和普通 GPRN 模型的结果**（测试数据）。最佳性能以粗体显示。由于 GPc 是分类方法，我们不报告其 RMSE 和 MAE 值。

| 模型 | m | Cd RMSE | Cd MAE | Ni RMSE | Ni MAE | Zn RMSE | Zn MAE |
|-----|---|---------|--------|---------|--------|---------|--------|
| GPRN | 5 | 0.732 | 0.572 | 6.807 | 5.163 | 34.41 | 22.14 |
| **sGPRN** | **5** | **0.728** | **0.567** | **6.631** | **5.079** | 35.09 | 22.75 |
| GPRN | 10 | 0.774 | 0.586 | 7.207 | 5.656 | 37.87 | 25.10 |
| **sGPRN** | **10** | **0.749** | **0.573** | **6.524** | **5.054** | **36.17** | **23.63** |

表 6.2 显示，我们的模型在 $m = 5$ 和 $m = 10$ 个诱导点的情况下都优于最先进的 SVI-GPRN。图 5 可视化了优化后的稀疏 GPRN 模型，而图 6 显示了混合权重中的稀疏模式。权重具有相当大的平滑"开"区域（黑色），以及有趣的平滑"关"区域（白色）。"关"区域表明对于某些位置，仅自适应地使用两个潜在函数中的一个。

---

## 7 讨论

我们提出了一种新颖的零膨胀高斯过程范式，具有新颖的稀疏核。核中的稀疏性通过对协方差行和列的平滑 probit 过滤来建模。该模型在预测函数输出中引入零值，这对于具有过量零观测的零膨胀数据集非常有用。此外，我们展示了零膨胀 GP 如何通过所提出的稀疏高斯过程网络用于建模潜在信号的稀疏混合。具有稀疏混合系数的潜在混合模型导致仅在局部使用潜在函数的一个子集，这提高了可解释性并降低了模型复杂度。我们为零膨胀 GP、传统 GPRN 和稀疏 GPRN 模型的稀疏 probit 核展示了随机变分推断的可处理解，这有助于高效探索模型的参数空间。

---

## 参考文献

（略，详见原文）

---

## 补充材料：推导细节

### A) 零膨胀 GP 的随机变分下界

（详见原文方程 S.1—S.55，推导过程涉及变分推断中 KL 散度的最小化，最终得到方程 (32) 所示的 ELBO。）

### B) 高斯过程网络的随机变分下界

（详见原文方程 S.56—S.97，推导过程涉及对潜在函数 $\mathbf{f}$ 和混合权重 $\mathbf{W}$ 的变分边缘化，最终得到方程 (53) 所示的 ELBO。）

### C) 稀疏高斯过程网络的随机变分下界

（详见原文方程 S.98—S.131，推导过程涉及对 $\mathbf{f}$、$\mathbf{W}$ 和稀疏性 $\mathbf{g}$ 的三重变分边缘化，最终得到方程 (58) 所示的 ELBO。）

---

**代码实现：**
- 零膨胀 GP：<https://github.com/hegdepashupati/zero-inflated-gp>
- 稀疏 GPRN：<https://github.com/hegdepashupati/gprn-svi>
