### Neural Nets Overfitting

Given the huge amount of parameters (high model complexity) in a Neural Net, Neural Nets are more likely run into the problem of overfitting.  There are techniques to mitigate overfitting problems of Neural Nets.

### L2 Regularization and Weight Decay

L2 Regularization in Neural Net shares the same idea of [Ridge Regression (L2 Regularization of Linear Regression)](https://github.com/chanchishing/Machine-Learning-Basic/wiki/05-Regularization#types-of-regularization): Overfit models often have large weights, we penalize Loss that has large weights using Norm 2 of all weights.

$$
L_{reg}=L_{data}+\lambda \left\Vert W \right\Vert_{2}^2
$$

where:
- $L_{reg}$ is the reguarlized Loss
- $L_{data}=\dfrac{1}{n}L(y_i,\widehat{y}_i)$ is the original Loss (MSE, Cross Entropy,etc)
- $\lambda$ is the strength of regularization
- $\left\Vert W \right\Vert_{2}^2=\sum_l \sum_{i,j}\left(W_{ij}^{(l)}\right)^2$ sums of all weights squared (Norm 2 squared)

The original gradient (w/o regularization) is: 

$$
\dfrac{\partial L}{\partial w}=\dfrac{\partial L_{data}}{\partial w}
$$

The regularized gradient is: 

$$
\dfrac{\partial L_{reg}}{\partial w}=\dfrac{\partial L_{data}}{\partial w} + 2\lambda w
$$

The weight update using the original gradient is:

$$
w \leftarrow w - \alpha \left( \dfrac{\partial L_{data}}{\partial w} \right)
$$

The weight update using the L2 regularized  gradient is:

$$
\begin{alignat*}{3}
w & \leftarrow w - \alpha \left( \dfrac{\partial L_{data}}{\partial w} +2 \lambda w \right) && \Rightarrow\\
w & \leftarrow (1 -2 \alpha \lambda) w - \alpha \left( \dfrac{\partial L_{data}}{\partial w} \right) && \\
\end{alignat*}
$$

Since learning rate $\alpha$ and regularization parameter $\lambda$ are between 0 and 1, $(1-2\alpha\lambda)$ is beween zero and 1. The weight will decay in each mini-batch of SGD or each epoch for Full-batch Gradient Descent
