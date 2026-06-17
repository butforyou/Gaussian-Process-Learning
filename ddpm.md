## 扩散模型(DDPM,Denoising Diffusion Probabilistic Models)

以往的深度生成模型，如GANs,自回归模型,以及VAEs，都取得了不错的效果。扩散模型论文主要呈现了通过马尔科夫链进行概率扩散的过程，通过有限步的噪声采样去进行生成。

但是模型的学习却是通过反方向的采样

#### 逆向过程(reverse process)

扩散模型是形如$p_{\theta}(x_0) = \int p_{\theta}(x_{0:T})dx_{1:T}$,其中$x_{1},.......x_{T}$都是相同维度的潜在数据。

$$ p_{\theta}(x_{0:T}) = p(x_{T})\displaystyle\prod_{t=1}^{T}p_{\theta}(x_{t-1}|x_{t}), \;\;\;\;p_{\theta}(x_{t-1}|x_{t})=N(x_{t-1};\mu_{\theta}(x_{t},t),\varSigma_{\theta}(x_{t},t))$$

扩散模型重在如下条件概率生成

$$ \displaystyle q(x_{1:T}|x_{0})=\prod_{t=1}^{T} q(x_{t}|x_{t-1}),\;\;\; q(x_{t}|x_{t-1})=N(x_{t};\sqrt{1-\beta_{t}}x_{t-1},\beta_{t}I)$$

通过如下式子进行优化训练:

$$\mathbb{E}[-log \:p_{\theta}(x_{0})]\le \mathbb{E}_{q}[-log\frac{p_{\theta}(x_{0:T})}{q(x_{1:T}|x_{0})}]= \mathbb{E}_{q}[-log\: p(x_{T})-\displaystyle\sum_{t \ge 1}log\; \frac{p_{\theta}(x_{t-1}|x_{t})}{q(x_{t}|x_{t-1})}]=L$$

从中可以训练参数$\alpha$,我们可以通过前向传播性质得到,$\alpha_{t}=1-\beta_{t},\bar{\alpha}=\prod^{t}_{s=1}\alpha_{s}$

得到$q(x_{t}|x_{0}) = N(x_{t};\sqrt{\bar\alpha_{t}}x_{0},(1-\bar\alpha_{t})I)$

重写优化函数$L$可有如下形式

$$\mathbb{E} [D_{KL}(q(x_{T}|x_{0})||p(x_{T}))+\displaystyle \sum_{t>1}D_{KL}(q(x_{t-1}|x_{t},x_{0})||p_{\theta}(x_{t-1|x_{t}}))-log\:p_{\theta}(x_{0}|x_{1})]$$

通过KL散度去衡量前向传播和反向传播之间数据分布差异

$q(x_{t-1}|x_{t},x_{0}) = N(x_{t-1};\bar{\mu_{t}}(x_{t},x_{0}),\bar{\beta_{t}}I)$

其中$\bar{\mu_{t}}(x_{t},x_{0})=\frac{\sqrt{\bar{\alpha}_{t-1}}\beta_{t}}{1-\bar{\alpha}_{t}}x_{0}+\frac{\sqrt{\alpha_{t}}(1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_{t}}x_{t}$,$\bar{\beta_{t}}=\frac{1-\bar{\alpha}_{t-1}}{q-\bar{\alpha}_{t}}\beta_{t}$

最开始在反向传播,我们设置$\varSigma_{\theta}(x_{t},t)=\sigma_{t}^{2}I$为一个未经训练的常数，