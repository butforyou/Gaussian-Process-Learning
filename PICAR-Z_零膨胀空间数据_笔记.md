#  PICAR-Z: 大规模零膨胀空间数据建模

上面提到的那种数据，形式上可以看成由两个潜过程共同生成：一个**发生过程（occurrence）**决定该位置是否"有东西"（比如是否有海豹出没），另一个**强度过程（prevalence）**决定一旦有东西，数量或厚度具体是多少。写成数学就是

$$
Z(s) = \begin{cases}
0, & \text{若 } O(s) = 0 \\
P(s), & \text{若 } O(s) = 1
\end{cases}
$$

其中 $O(s) \sim \text{Bern}(\pi(s))$，$\pi(s) \in (0,1)$ 是发生概率；$P(s)$ 来自某个分布 $\tilde{F}(\cdot|\theta(s))$。这种结构就是所谓的**空间两部模型**——把"有没有"和"有多少"分开建模，解释性很强，也能自然地处理零膨胀。

两部模型根据零的来源又分成**Hurdle 模型**和**Mixture 模型**。Hurdle 里零只能来自发生过程（$O(s)=0$），Mixture 里零可以来自发生过程或者强度过程本身恰好为零（比如 Poisson 分布可以生成零）。对于强度过程是离散的情况——比如物种计数——Hurdle 搭配零截断 Poisson 或零截断负二项，Mixture 搭配普通 Poisson 或负二项。对于半连续的情况——比如冰盖厚度，0 表示冰已消失，正值为残余厚度——Hurdle 搭配 Log-normal 或 Gamma，Mixture 搭配 Tobit Type I 截尾模型。两种设定在 $z=0$ 时的似然函数不同：Hurdle 的 $P(Z=0)$ 就是 $\pi(s)$，Mixture 还需要加上 $(1-\pi(s)) \cdot \tilde{f}(0;\theta(s))$。

把空间依赖引入两部模型，通常的做法是在 logit 发生概率和对数强度参数上各放一个高斯空间随机效应：

- 发生过程：$\pi(s) = g_o^{-1}(\eta_o(s))$，$\eta_o(s) = X(s)'\beta_o + W_o(s) + \epsilon_o(s)$
- 强度过程：$\theta(s) = g_p^{-1}(\eta_p(s))$，$\eta_p(s) = X(s)'\beta_p + W_p(s) + \epsilon_p(s)$

两个空间随机场 $W_o$ 和 $W_p$ 各自服从均值零、协方差为 $\sigma^2 R_{\phi}$ 的高斯过程，$R_{\phi}$ 常用 Matérn 协方差函数。$\epsilon_o$ 和 $\epsilon_p$ 是独立的块金效应。

## PICAR-Z 的基本思路

PICAR（Projection-based Intrinsic Conditional AutoRegression）是 Lee & Haran (2022) 提出的空间降维方法，核心是用三件工具把高维空间随机场压扁成低维基系数：三角网格剖分、Moran 特征基函数、分段线性插值。

**第一步是网格剖分。** 在空间域 $D$ 上用 Delaunay 三角剖分生成 $m$ 个顶点的网格（可以用 `R-INLA` 包实现），这就得到了一个无向图 $G=\{V,E\}$ 和邻接矩阵 $N$——$N_{ij}=1$ 表示节点 $i$ 和 $j$ 相连。

**第二步是 Moran 基函数。** 对 Moran 算子 $\big(I - \frac{11'}{m}\big) N \big(I - \frac{11'}{m}\big)$ 做部分特征分解，只取前 $p$ 个正特征向量 $M \in \mathbb{R}^{m \times p}$，这里 $p \ll m$。正特征值对应的特征向量捕捉的是大尺度空间聚集模式（Moran's I 统计量衡量的就是这种空间自相关），舍弃的负特征向量对应的是小尺度噪声——所以这一步本质上是空间平滑的降维。

**第三步是分段线性插值。** 构建投影矩阵 $A \in \mathbb{R}^{n \times m}$，用三角网格的线性基函数把网格顶点上的值插值到观测位置。最终空间随机场的近似形式就是 $W = A\tilde{W} = A M \delta$，其中 $\delta \sim N\big(0, \tau^{-1}(M'QM)^{-1}\big)$，$Q$ 是 ICAR（Intrinsic CAR）精度矩阵。

把这个思路分别用在发生过程和强度过程上，PICAR-Z 的完整框架就出来了：

$$
W_o \approx A_o M_o \delta_o,\quad W_p \approx A_p M_p \delta_p
$$

原来要处理的 $n$ 维潜高斯过程，现在被降维成了 $p_o$ 维和 $p_p$ 维的基系数向量 $\delta_o$ 和 $\delta_p$。系数先验取为 $\delta_o|\tau_o \sim N\big(0, \tau_o^{-1}(M_o' Q_o M_o)^{-1}\big)$，$\delta_p$ 类似。回归系数 $\beta$ 取高斯先验，精度参数 $\tau$ 取伽马先验。整个框架把计算复杂度从 $O(2n^3)$ 砍到了 $O(2np)$。
