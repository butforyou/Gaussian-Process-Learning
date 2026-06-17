# 第1章：引言 (Introduction)

### 1.1 贝叶斯建模的图示化介绍

全书开篇用一个直观的视角引入贝叶斯建模。作者将监督学习（supervised learning）表述为这样一个问题：给定训练数据

$$\mathcal{D} = \{(x_i, y_i) \mid i = 1, \ldots, n\}$$

其中 $x_i$ 是 $D$ 维输入向量，$y_i$ 是输出目标（回归场景为实数值，分类场景为离散标签），我们需要对新输入 $x_*$ 进行预测。

作者指出了两类主流建模思路的差异：

- **限制函数类的方式（第一类）**：只考虑特定参数化函数族（如线性函数），问题是——函数族太简单则欠拟合，太灵活则过拟合。
- **对所有函数赋予先验概率的方式（第二类）**：给每一个可能的函数分配一个先验概率，给予"更可能"的函数（如更平滑的函数）更高概率。但这里面临一个明显困难：可能的函数有不可数无穷多个，如何在有限时间内计算？

这正是**高斯过程（Gaussian Process, GP）**发挥作用的地方。GP 是高斯概率分布向函数空间的推广——如果把函数想象成一个"很长的向量"（每个分量是某个 $x$ 处的 $f(x)$ 值），那么 GP 就是这个向量上的多元高斯分布。关键性质是：如果你只关心函数在有限个点上的值，GP 推理会给出**一致**的答案——忽略无穷多个其他点与将其全部纳入考虑得到的结果完全相同。这正是 GP 框架的核心魅力：它统一了**深刻的数学一致性**与**计算可行性**。

---

## 第2章：回归 (Regression)

### 2.1 权重空间视角 (Weight-space View)

#### 2.1.1 标准线性模型

从最熟悉的线性模型出发：

$$f(x) = x^{\top} w, \qquad y = f(x) + \varepsilon$$

其中 $w$ 是权重向量，噪声 $\varepsilon \sim \mathcal{N}(0, \sigma_n^2)$。给定数据 $(X, y)$，似然为：

$$p(y \mid X, w) = \mathcal{N}(X^{\top}w, \sigma_n^2 I) = \frac{1}{(2\pi\sigma_n^2)^{n/2}} \exp\left(-\frac{1}{2\sigma_n^2}|y - X^{\top}w|^2\right)$$

赋予先验 $w \sim \mathcal{N}(0, \Sigma_p)$，利用贝叶斯公式可得后验：

$$p(w \mid X, y) = \mathcal{N}\left(\bar{w} = \frac{1}{\sigma_n^2}A^{-1}Xy,\; A^{-1}\right)$$

其中 $A = \sigma_n^{-2}XX^{\top} + \Sigma_p^{-1}$。预测分布也是解析高斯的：

$$p(f_* \mid x_*, X, y) = \mathcal{N}\left(\frac{1}{\sigma_n^2} x_*^{\top} A^{-1} X y,\; x_*^{\top} A^{-1} x_*\right)$$

#### 2.1.2 输入到特征空间的投影

线性模型表达能力有限，解决方案是将输入 $x$ 映射到高维特征空间 $\phi(x)$，然后在特征空间中做线性回归：

$$f(x) = \phi(x)^{\top} w$$

此时，核函数定义为：

$$k(x, x') = \phi(x)^{\top} \Sigma_p \, \phi(x')$$

这就是**核技巧（kernel trick）**：我们不需要显式计算 $\phi(x)$，只需要能计算内积 $k(x, x')$。预测公式变为：

$$\bar{f}_* = k_*^{\top} (K + \sigma_n^2 I)^{-1} y$$

其中 $k_* \triangleq k(x_*, X)$，$K \triangleq K(X, X)$ 是 $n \times n$ 的 Gram 矩阵。这就是 GP 回归预测均值的标准形式——即使 $\phi(\cdot)$ 映射到了无限维空间（如 SE 核），我们也只需要操作 $n \times n$ 矩阵。

### 2.2 函数空间视角 (Function-space View)

放弃 $w$ 和 $\phi$，直接在函数空间上建模。

**定义**：高斯过程是一个随机过程，其任意有限个点的函数值服从联合高斯分布。它完全由均值函数 $m(x)$ 和协方差函数（核函数）$k(x, x')$ 确定：

$$f(x) \sim \mathcal{GP}\big(m(x),\; k(x, x')\big)$$

通常设 $m(x) = 0$——先验认为函数值在零附近，模型的核心在于 $k(x, x')$。

**无噪声情况**：训练数据的联合分布为：

$$\begin{bmatrix} f \\ f_* \end{bmatrix} \sim \mathcal{N}\left(0, \begin{bmatrix} K(X,X) & K(X,X_*) \\ K(X_*,X) & K(X_*,X_*) \end{bmatrix}\right)$$

条件化得到后验：

$$f_* \mid X, y, X_* \sim \mathcal{N}\big(K(X_*,X) K(X,X)^{-1} y,\; K(X_*,X_*) - K(X_*,X) K(X,X)^{-1} K(X,X_*)\big)$$

**带噪声情况**：$y = f(x) + \varepsilon$，$\varepsilon \sim \mathcal{N}(0, \sigma_n^2)$，只需将 $K(X,X)$ 替换为 $K_y = K(X,X) + \sigma_n^2 I$：

$$\boxed{\bar{f}_* = K(X_*, X) \left[K(X,X) + \sigma_n^2 I\right]^{-1} y}$$

$$\boxed{\operatorname{cov}(f_*) = K(X_*, X_*) - K(X_*, X) \left[K(X,X) + \sigma_n^2 I\right]^{-1} K(X, X_*)}$$

这是 GP 回归最核心的两个公式。实际实现中用 Cholesky 分解：

$$L = \operatorname{cholesky}(K + \sigma_n^2 I),\quad \alpha = L^{\top} \setminus (L \setminus y),\quad \bar{f}_* = k_*^{\top} \alpha$$

复杂度 $O(n^3)$，来自 Cholesky 分解。

### 2.3 超参数变化的影响

使用平方指数（SE）核 $k(x, x') = \sigma_f^2 \exp\left(-\frac{|x - x'|^2}{2\ell^2}\right)$：

- **长度尺度 $\ell$**：控制函数"波动"的快慢。$\ell$ 小 → 函数波动剧烈（灵活但可能过拟合）；$\ell$ 大 → 函数平滑（可能欠拟合）。
- **信号方差 $\sigma_f^2$**：控制函数的总体幅值，即从 GP 中抽取的函数偏离均值的程度。
- **噪声方差 $\sigma_n^2$**：控制观测噪声水平。

书中用图示展示了不同超参数组合下 GP 先验函数样本和后验预测的变化，直观说明边际似然（第5章）可以自动选择合理的超参数值（奥卡姆剃刀效应）。

### 2.4 回归的决策理论

GP 输出的是完整的预测分布，但在应用中常需要**点预测**。这通过损失函数 $L(y_{\text{true}}, y_{\text{guess}})$ 和期望风险最小化来决策：

$$\bar{R}_L(y_{\text{guess}} \mid x_*) = \int L(y_*, y_{\text{guess}})\, p(y_* \mid x_*, \mathcal{D})\, dy_*$$

最优预测：

$$y_{\text{optimal}} \mid x_* = \arg\min_{y_{\text{guess}}} \bar{R}_L(y_{\text{guess}} \mid x_*)$$

- **平方损失** $(y_{\text{guess}} - y_*)^2$ → 最优预测是后验均值
- **绝对损失** $|y_{\text{guess}} - y_*|$ → 最优预测是后验中位数
- 由于 GP 预测分布是高斯分布，均值和中位数重合。对于任何对称损失函数和对称预测分布，均值即最优。

书中特别强调贝叶斯框架中**似然函数**和**损失函数**的分离——两者不必有任何关联。这是一个重要的概念区分：似然描述噪声模型，损失函数描述决策后果。

### 2.6 平滑、权重函数与等效核

GP 预测均值是训练目标的**线性组合**：

$$\bar{f}(x_*) = \sum_{i=1}^{n} w_i(x_*) y_i$$

其中权重向量 $w(x_*) = (K + \sigma_n^2 I)^{-1} k_*$。$w_i(x_*)$ 可视化为以 $x_*$ 为中心的局部权重函数，起到了平滑作用——这被称为**等效核（equivalent kernel）**。对于局部协方差函数（如 SE 核），等效核是处处局部化的；对于 SE 核和无噪声极限，等效核近似于高斯形状。

等效核的概念很重要，因为它揭示了 GP 回归本质上是训练目标的一种局部加权平均，权重核函数和输入密度共同决定。

---

## 第3章：分类 (Classification)

> 分类的核心挑战在于**非高斯似然**使得后验不再是解析的，必须使用近似推断方法。

### 3.1 分类问题

在分类任务中输出 $y$ 是离散的（如 $y \in \{+1, -1\}$ 或 $y \in \{1, \ldots, C\}$）。书中关注的是**概率分类**——给出 $p(y_* \mid x_*, \mathcal{D})$，而不仅仅是类别标签。

常用的 sigmoid 函数（链接函数 / 响应函数）：

- **Logistic sigmoid**：$\lambda(z) = \frac{1}{1 + e^{-z}}$，导数为 $\lambda(z)(1 - \lambda(z))$
- **Probit 函数**：$\Phi(z) = \int_{-\infty}^{z} \mathcal{N}(u \mid 0, 1)\, du$（标准高斯累积分布函数）

书中两种都用，分类中偏好 probit，因为它与高斯分布的解析性质更兼容；回归和推导联系中常同时使用两者。

#### 3.1.1 分类的决策理论

通过最小化期望损失来做决策。对于 **0/1 损失**，最优决策规则就是选择最大后验概率的类别。概率预测的一个关键优势是允许**拒绝选项（reject option）**——当最大后验概率低于某阈值时拒绝做出决策，这在医学诊断、安全关键应用等场景中极为重要。

此外，书中区分了两类方法：
- **概率方法**：先推断 $p(f \mid \mathcal{D})$，然后与损失函数结合决策（本书路线）
- **经验风险最小化**：直接最小化期望风险 $\int L(y, c(x)) p(y, x) dydx$ 的代理目标（如 SVM）

### 3.2 线性分类模型

线性二分类模型：

$$p(y = +1 \mid x, w) = \sigma(x^{\top} w)$$

对于对称 sigmoid（logistic 和 probit：$\sigma(-z) = 1 - \sigma(z)$），可简洁写成：

$$p(y_i \mid x_i, w) = \sigma(y_i f_i), \quad f_i \triangleq x_i^{\top} w$$

**Logit 变换**：$\operatorname{logit}(x) = \log\frac{p(y = +1 \mid x)}{p(y = -1 \mid x)} = x^{\top} w$，在线性 logistic 回归中对数几率（log odds ratio）是输入的线性函数。这是广义线性模型（GLM）框架下二分类的标准链接函数。

对数后验（不归一化）：

$$\log p(w \mid X, y) \stackrel{c}{=} -\frac{1}{2} w^{\top} \Sigma_p^{-1} w + \sum_{i=1}^{n} \log \sigma(y_i f_i)$$

关键性质：对于 logistic 和 probit，对数似然是 concave 的 → 对数后验也是 concave → 有唯一全局最大值。可用 Newton 法（即 **IRLS 算法**——迭代重加权最小二乘）找到 MAP 估计。

**最大似然的陷阱**：如果数据线性可分，$|w|$ 会趋向无穷 → 预测概率"硬"化为 0 或 1。这是由于（未惩罚的）似然在可分情况下无上界导致的，贝叶斯先验的惩罚项防止了这一退化。

**Softmax 多分类**：

$$p(y = \mathcal{C}_c \mid x, W) = \frac{\exp(x^{\top} w_c)}{\sum_{c'} \exp(x^{\top} w_{c'})}$$

其中 $w_c$ 是每个类别的权重向量。注意：在生成式视角下，如果各类的条件分布 $p(x \mid y)$ 是共享协方差矩阵的高斯分布，那么后验 $p(y \mid x)$ 恰好是 softmax 形式。
