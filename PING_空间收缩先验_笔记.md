# PING: 乘积独立高斯过程空间收缩先验 笔记

> **Spatial shrinkage via the product independent Gaussian process prior**
> Arkaprava Roy, Brian J. Reich, Joseph Guinness, Russell T. Shinohara, Ana-Maria Staicu
> arXiv:1805.03240v4 [stat.ME], 2020

---

## 1. 问题背景

### 研究动机
- **应用场景**：多发性硬化症 (MS) 的纵向 MRI 研究
- **目标**：检测大脑中随时间受损的区域
- **信号特点**：连续、稀疏 (sparse)、分段平滑 (piecewise smooth)

### 现有方法的问题
| 方法 | 限制 |
|------|------|
| LASSO / Fused LASSO | 不确定度量，无平滑空间结构 |
| Spike-and-slab / Horseshoe | 不能确保平滑空间结构 |
| 软阈值 GP (Kang et al., 2016) | 计算代价极高 |
| Copula 方法 (Boehm-Vock et al., 2015) | 大数据计算不可行 |

### 本文贡献
提出 **PING (Product of INdependent Gaussian)** 先验——一种同时实现**稀疏性 + 平滑性 + 可计算性**的空间先验。

---

## 2. PING 过程：理论

### 定义
$$\beta(v) = \tau \prod_{j=1}^{q} \alpha_j(v), \quad v \in \mathcal{V}$$

其中：
- $\alpha_j(v) \stackrel{iid}{\sim} \mathcal{GP}(0, 1, K)$，即零均值、单位方差、核为 $K$ 的 GP
- $\tau > 0$ 是尺度参数
- $q$ 是乘积中的 GP 数量

记作 $\beta \sim \text{PING}(q, \tau^2, K)$

### 边际分布性质

- **密度**：$f_q(x) = \frac{1}{(2\pi)^{q/2}} G_{0,q}^{q,0}\left(\frac{x^2}{2^q}|0\right)$（Meijer G-函数）
- **对称单峰**，均值为 0
- **方差**：$\mathbb{V}[\beta(v)] = \tau^2$
- **峰度**：$3^q - 3$，随 $q$ 递增
- **尾部行为**：$f_q(x) \sim \tau^{-1} q \exp\left(-q\left(\frac{x^2}{2^q}\right)^{1/q}\right)$，$q>1$ 时尾部比高斯更重

**关键图示**：$q=1$ = 标准 GP；$q=3,5$ 时，密度在零处峰值更尖 + 尾部更厚。

### 二元分布性质

- **协方差**：$\text{Cov}(\beta(v_1), \beta(v_2)) = \tau^2 K^q(v_1, v_2)$
- 对于 powered exponential 协方差：$K(v_1, v_2) = \exp(-\|v_1-v_2\|^\delta)$
  - PING 的协方差变为 $\exp(-\|v_1-v_2\|^\delta q^{-1/\delta})$
  - **相关性随 $q$ 衰减**，但可通过调整 $\delta$ 保持强空间相关

**定理 1**：二元 PING 的峰度随 $q$ 递增。（该定理推广到一般的二元正态乘积）

**定理 2**：多元 PING 的峰度也随 $q$ 递增。

### 核心理解

$q$ 的作用：
- $q=1$ → 标准 GP（无稀疏性）
- $q>1$ → 零附近更多质量（稀疏估计）+ 更重尾部（允许大幅信号）
- 稀疏性（峰度）与空间依赖性（$\delta$）可以分离调节

---

## 3. 图像回归模型

### 3.1 Image-on-Scalar 回归
$$Y_i(v) = \alpha(v) + \beta(v) t_i + E_i(v)$$

- $Y_i(v)$：第 $i$ 个时间点 $t_i$ 的图像
- $\alpha(v)$：空间截距函数
- $\beta(v)$：时间效应（**用 PING 先验**，稀疏 + 平滑）
- $E_i(v)$：误差过程（Matérn 协方差）

### 3.2 Image-on-Image 回归
$$Y_i(v) = \alpha(v) + \sum_{j=1}^{p} X_{ij}(v)\beta_j(v) + E_i(v)$$

- 多个图像预测变量
- 每个 $\beta_j(\cdot)$ 设 PING 先验 → **局部变量选择**

### 3.3 Scalar-on-Image 回归
$$Y_i = \sum_{j=1}^{n} X_i(v_j)\beta(v_j) + \epsilon_i$$

- 标量响应 + 图像预测变量
- $\beta(\cdot)$ 设 PING 先验

### 误差过程
$$E_i(v) = \sum_{j=1}^{J} Z_j(v)\delta_{ij} + \epsilon_i(v)$$

- 第一项：大尺度偏差（B-spline 基函数）
- 第二项：小尺度偏差（Matérn GP）

---

## 4. 计算方法

### 4.1 谱方法

**思想**：用离散 Fourier 变换 (DFT) 将空间域模型转为谱域
- 谱域中，平稳 GP 的不同频率近似独立
- 使用 **准 Matérn 谱密度** (Guinness & Fuentes, 2017)：
  $$\tilde{f}(\omega|\theta) = \tau^2 + \sigma^2\left[\frac{1}{\tau^2} + h(\omega)\right]^{-\nu-d/2}$$

- 避免 Bessel 函数和谱混叠计算
- 卷积变为频域乘积

### 4.2 缺失数据填补
- 真实数据通常不在规则网格上
- 用**预处理共轭梯度 (PCG)** + **循环嵌入** (circulant embedding) 处理
- 复杂度 $O(n\log n)$ 时间，$O(n)$ 内存

### 4.3 PING 参数的 Metropolis 采样

**算法 1**：更新 PING 分量 $\alpha_k(\cdot)$

1. 计算残差 $Q_i(v)$ 去除其他分量和截距的影响
2. 在谱域从近似后验生成候选 $\tilde{\alpha}_k^u(\omega)$
3. 逆 DFT 得空间域候选
4. 用收缩步骤调整候选：$\alpha_k^c = \alpha_k^N + c \cdot \frac{\alpha_k^u - \alpha_k^N}{\|\alpha_k^u - \alpha_k^N\|_2}$
5. Metropolis 接受/拒绝

**优势**：比 HMC 混合更快，每步计算简单

---

## 5. 模拟结果

### 5.1 Image-on-Scalar (20×20×20 图像, 20 次访问)

| SNR | 指标 | GP (q=1) | PING-3 | PING-5 |
|-----|------|----------|--------|--------|
| 1 | Total MSE | 0.22e-2 | 3.08e-2 | **0.23e-2** |
| 1 | MSE (β=0处) | 2.49e-3 | 4.3e-5 | **1.25e-3** |
| 1 | 假阳性 | 6.3% | 0.1% | **0.0%** |
| 5 | Total MSE | 9.63e-4 | 12.07e-4 | **4.19e-4** |
| 10 | Total MSE | 7.58e-4 | 3.79e-4 | **2.25e-4** |

**结论**：
- 低 SNR → 更多分量 (q=5) 更优
- GP (q=1) 在零区域高估，假阳性高
- PING 在 $\beta=0$ 区域的 MSE 显著更低

### 5.2 Image-on-Image (100 位置，10 预测变量)
- 5 个有信号 + 5 个无信号的 $\beta_j$
- PING 能正确收缩无信号变量的系数至接近零
- PING-5 的假阳性比 GP 大幅降低

### 5.3 Scalar-on-Image
- PING 在检测稀疏空间信号方面优于标准 GP
- 假阳性控制和统计功效的权衡更好

---

## 6. 真实数据应用：MS 纵向 MRI

### 模型
$$Y_i(v) = \alpha(v) + t_i \beta(v) + E_i(v)$$

- MS 患者多次 MRI 扫描
- $\beta(v)$：脑区随时间的变化率
- 健康大脑 $\beta(v) \approx 0$ 在大部分位置
- 少数受损区域有显著的 $\beta(v)$

### 分析
- 大脑图像通常在非规则网格上
- 使用 3D Fourier 变换 + 填补
- PING 检测到的小范围显著区域与 MS 病理学一致

---

## 7. 方法优势总结

| 特性 | PING | 传统 GP | 传统稀疏先验 |
|------|------|---------|-------------|
| 稀疏性 | ✅（通过 q 调节） | ❌ | ✅ |
| 空间平滑 | ✅ | ✅ | ❌ |
| 不确定性量化 | ✅ | ✅ | 部分 |
| 共轭结构 | ✅ | ✅ | 不一定 |
| 计算可扩展 (FFT) | ✅ | ✅ | 不一定 |
| 局部变量选择 | ✅ | ❌ | 部分 |

---

## 8. 实践建议

1. **选择 $q$**：通过交叉验证选择最优分量数
   - $q=1$：无稀疏性（标准 GP）
   - $q=3$：中等稀疏
   - $q=5$：强稀疏
   - 推荐使用奇数 $q$（方便初始化）

2. **初始化**：
   - 从最小二乘估计开始
   - $\alpha_j = \beta_{LS}^{1/q}$ 作为起始值（$q$ 为奇数）

3. **接受率**：调节 $c$ 使 Metropolis 接受率 ~0.6

4. **计算选择**：
   - 小/中等数据 → Gibbs 采样（利用共轭）
   - 大数据 → 谱方法 + Metropolis（本文的算法 1）

---

## 关键参考文献

- 乘积正态分布理论：Stojanac et al. (2017), Gaunt (2018)
- 谱方法 + Matérn：Guinness & Fuentes (2017)
- 循环嵌入：Wood & Chan (1994)
- 软阈值 GP：Kang et al. (2016)
- Horseshoe 先验：Carvalho et al. (2010)

---

## 核心要点

1. **PING = 多个独立 GP 的逐点乘积**，$q$ 控制稀疏程度
2. **$q$ 越大 → 峰度越高 → 零处概率质量越大 → 估计越稀疏**
3. **分离了稀疏性 ($q$) 和空间依赖性 ($\delta$)**，两者可独立调节
4. **计算优势**：谱方法 + FFT 将复杂度降到 $O(n\log n)$
5. **适用范围**：Image-on-Scalar、Image-on-Image、Scalar-on-Image 三种回归
6. PING-5 在低 SNR 下假阳性接近零，而标准 GP 假阳性高达 6-27%
