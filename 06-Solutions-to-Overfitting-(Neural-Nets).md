### Neural Nets Overfitting

Given the huge amount of parameters (high model complexity) in a Neural Net, Neural Nets are more likely run into the problem of overfitting.  There are techniques to mitigate overfitting problems of Neural Nets.

### L2 Regularization

L2 Regularization in Neural Net shares the same idea of [Ridge Regression (L2 Regularization of Linear Regression)](https://github.com/chanchishing/Machine-Learning-Basic/wiki/05-Regularization#types-of-regularization): Overfit models often have large weights, we penalize Loss that has large weights.

$$
L_{reg}=L_{data}+\lambda \sum_i w_i^2
$$

where:
- $L_{reg}$ is the reguarlized Loss
- $L_{data}$ is the original Loss (MSE, Cross Entropy,etc)
- $\lambda$ is the strength of regularization
- $\sum_i w_i^2$ sum of squared weights




