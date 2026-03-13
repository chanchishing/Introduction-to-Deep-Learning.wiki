## Loss Function

Loss Function ($L$)measures prediction errors. 

$$
L(y,\widehat{y})=\text{how wrong is $\widehat{y}$ when truth is $y$ ?}
$$

In Neural Net, we train the model to find the Weights (and Basis) that minimize the average loss.

$$
\min_{W,b} \dfrac{1}{n} \sum_{i=1}^{n} L(y_i,\widehat{y}_i)
$$

In order for Gradient Descent to find $W$ and $b$ that minimize the Loss, the Loss Function needed to be differentiable.

## Regression Loss - Mean Squared Error

For Regression Task (predicting continuous values), Mean Squared Error (MSE) is choosed as the Loss Function.

$$
L_{MSE}=\sum_{i=1}^{n} (y_i-\widehat{y}_i)^2
$$

The Gradient of $L_{MSE}$ is:

$$
\dfrac{\partial L}{\partial \widehat{y}} = -2 (y_i-\widehat{y}_i) = 2 (\widehat{y}_i-y_i)
$$

if $\widehat{y}_i \gt y_i$ (gradient is +ve), decrease $\widehat{y}_i$

if $\widehat{y}_i \lt y_i$ (gradient is -ve), increase $\widehat{y}_i$
