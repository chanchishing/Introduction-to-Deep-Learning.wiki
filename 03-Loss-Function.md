## Loss Function

Loss Function ($L$)measures prediction errors. 

$$
L(y,\widehat{y})=\text{how wrong is $\widehat{y}$ when truth is $y$ ?}
$$

In Neural Net, we train the model to find the Weights (and Basis) that minimize the average loss.

$$
\min_{W,b} \dfrac{1}{n} \sum_{i=1}^{n} L(y_i,\widehat{y}_i)
$$

