## Gauss Process Regression(高斯过程回归)

给定数据集{${x_{i},y_{i}}$},我们假设GP模型服从这样一个分布:$(f(x_{1}),....f(x_{N}))\sim N(\mu,K)$,其中K为协方差矩阵,$\mu$为均值向量,$k_{ij} = cov(f(x_{i}),f(x_{j}))$,$\mu = E[f(x_{i})]$

假定这样一个形式:
$$
y_{i} = f(x_{i})+\epsilon_{i},\epsilon_{i}\sim N(0,\sigma_{y}^{2})
$$
我们给定的数据，去得$y|\theta \sim N(\theta,\sigma_{y}^{2}I_{N})$,$\theta =(\theta_{1},...\theta_{N})^{T} \sim N(\mu,k)$

![image-20260527185740211](E:\杂七杂八\typora,picture\image-20260527185740211.png)

我们去训练就是去估计中间的$f(x)$

通过给定条件 去预测其分布函数，可得y。

## GP模型的贝叶斯推断

模型大致如下

$\begin{cases}
   y|\theta \sim N(\theta,\sigma_{y}^{2}) \\
   \theta \sim N(\mu,K) 
\end{cases}$

去估计$\theta$的先验分布,通过构建似然函数去估计

$\pi(\theta|y) \propto f(y|\theta)\pi(\theta) \propto exp(-\frac{(y-\theta)^{T}(y-\theta)}{2\sigma_{y}^{2}})exp(-\frac{(\theta-\mu)^{T}K^{-1}(\theta-\mu)}{2})$ 

对于多元正态分布 $X \sim N(\mu,\varSigma)$,有如下概率分布
$$
exp(-\frac{(x-\mu)^{T}\varSigma^{-1}(x-\mu)}{2})=exp(-\frac{X^{T}\varSigma^{-1}X+2\mu^{T}\varSigma^{-1}X}{2})
$$
因此可以对似然函数化简
$$
exp(-\frac{\theta^{T}(I_{N}+K^{-1}\sigma_{y}^{2})\theta+2(y^{T}+\sigma_{y}^{2}\mu^{T}K^{-1})\theta}{2\sigma_{y}^{2}})
$$
可得

$cov(\theta|y)=(I_{N}+\sigma_{y}^{2}K^{-1})^{-1}$

$E(\theta|y) = (I_{N}+\sigma_{y}^{2}K^{-1})^{-1}(y+\sigma_{y}^{2}K^{-1}\mu)$，这就是回归的后验均值

但是以上仅仅只能对已知的进行fit拟合，但是要对未知的进行预测需要去计算预测值的分布函数

## 预测分布

即去计算如下似然函数
$$
\pi(f(x_{*})|x_{*},x,y)
$$
根据全期望公式以及全方差公式可得$E_{y} = E[E(y|\theta)]=E(\theta)=\mu$,$Var(y)=E[Var(y|\theta)]+Var[E(y|\theta)]=\sigma_{y}^{2}I_{N}+K$

于是有$\begin{bmatrix} y \\f(x_{*})  \end{bmatrix} \sim N(\begin{bmatrix} \mu \\   \mu_{*},\end{bmatrix},\begin{bmatrix} K_{y} ,&K_{*} \\ K_{*}^{T} & K_{**},\end{bmatrix})$

$K(x_{1},x_{*}) = cov(f(x_{1}),f(x_{*}))$

假设其为正定矩阵，则我们如上分布为多元正态分布,因此我们协方差可以用核函数来表示

则其条件分布公式可以写为$\pi(f(x_{*})|x_{*},x,y)=N(K_{*}^{T}K_{y}^{-1}y,K_{**}-K_{*}^{T}K_{y}^{-1}K_{*})$

要想得到其预测值，则为去寻找其后验均值$K_{*}^{T}K_{y}^{-1}y=K_{*}^{T}(I_{N}+\sigma_{y}^{2}K)^{-1}y$,同时也就可以得出其置信区间

kernelridge regression estimate

核函数的选择,已知核函数是构成协方差的关键,高斯核