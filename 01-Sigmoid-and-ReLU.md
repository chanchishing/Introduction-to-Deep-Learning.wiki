## Sigmoid Function

The Sigmoid Function $\sigma(z)=\dfrac{1}{1+e^{-z}}$ was traditionally (in the 60's) use as the activation function of neuron in neural net as it has a nice property that its output is naturally bounded between 0 and 1, making it ideal for representing probabilities or "firing" a neuron.  However, the below shows that the derivate of a sigmoid function is the sigmoid times its complement.  When the input is zero the derivate is 0.25 However when the input is not close to zero, the derivative (gradient) become vanishing (very close to zero), it means it will take a long time for gradient descent to converge to minima or even stuck making no progress.  

$$
\begin{alignat*}{3}
\sigma(z) &= \dfrac {1}{1+e^{-z}} &&\\
\dfrac{d}{dz} \sigma(z)&= \dfrac{d}{dz} \left(\dfrac {1}{1+e^{-z}} \right)&&\\
                       &= \dfrac{d}{dz} (1+e^{-z})^{-1} &&\\
                       &= -(1+e^{-z})^{-2} \dfrac{d}{dz} (1+e^{-z}) &&\\
                       &= -(1+e^{-z})^{-2}~(0-e^{-z}) &&\\
                       &= \dfrac{e^{-z}}{(1-e^{-z})^{2}} &&\\
                       &= \dfrac{1}{(1+e^{-z})}~\dfrac{e^{-z}}{(1+e^{-z})} &&\\
                       &= \sigma(z)~\sigma(z)~e^{-z} &&\\
                       &= \sigma(z)~(1-\sigma(z)) &&\because \sigma(z)=\dfrac {1}{1-e^{-z}} \Rightarrow \sigma(z)~e^{-z}=(1-\sigma(z))\\
\end{alignat*}
$$

Sigmoid function is still being used as the activation function for the output layer of binary classification as its output is always between 0 and 1.

## ReLU Function (Rectified Linear Unit)

In later neural network studies, ReLU replaced Sigmoid as activation function in Hidden Layer as in ReLU has a better derivative shape that the would coverage quicker when the input is greater than zero. ReLU is defined as:


$$
\begin{alignat*}{3}
ReLU(z)& =\max(0,z) && \\
&=
    \begin{cases}
        0 && z\le 0 \\
        z && z\gt 0 \\
    \end{cases}
&& \\
\end{alignat*}
$$

$$
\begin{alignat*}{3}
\dfrac{d}{dz}ReLU(z)
&=
    \begin{cases}
        0 && z\le 0 \\
        1 && z\gt 0 \\
    \end{cases}
&& \\
\end{alignat*}
$$

For ReLU, the gradient will be always 1 when z is greater than zero. It mean swe will always make some progress in Gradient Descent when z is is greater than zero.

## Softmax Function

The Softmax Function is used as the activation function for the **output layer** of **multi-class classification** problems. It is a generalization of the Sigmoid function. While Sigmoid is used for 2 classes (0 or 1), Softmax handles $K$ classes.

It takes a vector of raw scores (logits) $z$ and transforms them into a vector of probabilities. It ensures two critical properties:
1.  All output values are positive.
2.  The sum of all output values equals 1.

$$
\widehat{y}_k = \text{Softmax}(z)_k = \dfrac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}
$$

Where:
- $z$ is the input vector (logits) of size $K$.
- $e^{z_k}$ is the standard exponential function applied to the $k$-th element.
- The denominator is the sum of exponentials of all elements in the vector.

### Derivative of Softmax

Unlike Sigmoid or ReLU, where the output of a neuron depends only on its own input, the Softmax output $\widehat{y}_k$ depends on **all** inputs in the layer (because of the denominator summation). Therefore, the derivative is split into two cases: when the index of the output matches the input ($i=j$) and when it does not ($i \neq j$).

Let $\Sigma = \sum_{j=1}^{K} e^{z_j}$. Then $\widehat{y}_i = \dfrac{e^{z_i}}{\Sigma}$.

**Case 1: When $i = j$** (Derivative with respect to its own input):

Using the Quotient Rule: $\left( \frac{u}{v} \right)' = \frac{u'v - uv'}{v^2}$

$$
\begin{alignat*}{3}
\dfrac{\partial \widehat{y}_i}{\partial z_i} &= \dfrac{\partial}{\partial z_i} \left( \dfrac{e^{z_i}}{\Sigma} \right) &&\\
&= \dfrac{(e^{z_i})'(\Sigma) - (e^{z_i})(\Sigma)'}{(\Sigma)^2} && \text{Note: } \dfrac{\partial \Sigma}{\partial z_i} = e^{z_i} \\
&= \dfrac{e^{z_i}\Sigma - e^{z_i}e^{z_i}}{\Sigma^2} &&\\
&= \dfrac{e^{z_i}}{\Sigma} \left( \dfrac{\Sigma - e^{z_i}}{\Sigma} \right) &&\\
&= \widehat{y}_i (1 - \widehat{y}_i) &&\\
\end{alignat*}
$$

**Case 2: When $i \neq j$** (Derivative with respect to another input):

$$
\begin{alignat*}{3}
\dfrac{\partial \widehat{y}_i}{\partial z_j} &= \dfrac{\partial}{\partial z_j} \left( \dfrac{e^{z_i}}{\Sigma} \right) &&\\
&= \dfrac{(0)(\Sigma) - (e^{z_i})(e^{z_j})}{(\Sigma)^2} && \text{Note: } (e^{z_i})' \text{ is 0 w.r.t } z_j \\
&= -\dfrac{e^{z_i}}{\Sigma} \dfrac{e^{z_j}}{\Sigma} &&\\
&= -\widehat{y}_i \widehat{y}_j &&\\
\end{alignat*}
$$

**Summary:**

When Softmax is combined with Categorical Cross Entropy (CCE) Loss, these derivatives combine with the CCE gradient. The complex terms cancel out, resulting in a very simple gradient for the output layer (similar to Regression):

$$ \dfrac{\partial L}{\partial z} = \widehat{y} - y $$

