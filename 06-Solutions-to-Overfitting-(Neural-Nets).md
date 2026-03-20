### Neural Nets Overfitting

Given the huge amount of parameters (high model complexity) in a Neural Net, Neural Nets are more likely to run into the problem of overfitting. There are several techniques to mitigate the overfitting problems of Neural Nets.

### L2 Regularization and Weight Decay

L2 Regularization in Neural Nets shares the same idea as [Ridge Regression (L2 Regularization of Linear Regression)](https://github.com/chanchishing/Machine-Learning-Basic/wiki/05-Regularization#types-of-regularization): Overfit models often rely on excessively large weights. We penalize models that have large weights by adding the squared L2 Norm of all weights to the Loss function.

$$
L_{reg} = L_{data} + \lambda \left\Vert W \right\Vert_{2}^2
$$

where:
- $L_{reg}$ is the regularized Loss.
- $L_{data} = \dfrac{1}{n} \sum_{i=1}^{n} L(y_i, \widehat{y}_i)$ is the original Loss (e.g., MSE, Cross Entropy).
- $\lambda$ is the strength of the regularization penalty.
- $\left\Vert W \right\Vert_{2}^2 = \sum_l \sum_{i,j}\left(W_{ij}^{(l)}\right)^2$ is the sum of all squared weights in the network (Norm 2 squared).

*(Note: Capital $W$ represents the entire matrix of weights, while lowercase $w$ represents a single specific weight parameter during backpropagation).*

The original gradient (w/o regularization) for a single weight $w$ is: 

$$
\dfrac{\partial L}{\partial w} = \dfrac{\partial L_{data}}{\partial w}
$$

The regularized gradient applies the power rule to the penalty term, resulting in: 

$$
\dfrac{\partial L_{reg}}{\partial w} = \dfrac{\partial L_{data}}{\partial w} + 2\lambda w
$$

The weight update using the original gradient is:

$$
w \leftarrow w - \alpha \left( \dfrac{\partial L_{data}}{\partial w} \right)
$$

The weight update using the L2 regularized gradient becomes:

$$
\begin{alignat*}{3}
w & \leftarrow w - \alpha \left( \dfrac{\partial L_{data}}{\partial w} + 2 \lambda w \right) && \Rightarrow\\
w & \leftarrow (1 - 2 \alpha \lambda) w - \alpha \left( \dfrac{\partial L_{data}}{\partial w} \right) && \\
\end{alignat*}
$$

Because the learning rate ($\alpha$) and regularization parameter ($\lambda$) are chosen to be small positive fractions (ensuring $2\alpha\lambda < 1$), the multiplier $(1 - 2\alpha\lambda)$ is strictly between 0 and 1. This means the weight experiences **exponential decay**, proportionally shrinking by a tiny fraction at each update step (e.g., at every mini-batch for SGD, or every epoch for Full-batch Gradient Descent).

Modern Note (Adam vs AdamW): While L2 Regularization and Weight Decay result in the exact same mathematical update rule in standard Stochastic Gradient Descent (SGD), they behave differently in adaptive optimizers like Adam. Modern frameworks use a specific optimizer called AdamW to ensure true weight decay is applied independently of the loss gradient.  AdamW explicitly separates the two concepts: it calculates the normal data gradients using Adam, and then applies the proportional Weight Decay directly to the weights at the very end of the step. 