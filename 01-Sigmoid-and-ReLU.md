## Sigmoid Function

The Sigmoid Function $\sigma(z)=\dfrac{1}{1+e^{-z}}$ was traditionally use as the activation function of neuron in neural net as it has a nice property that its output is naturally bounded between 0 and 1, making it ideal for representing probabilities or "firing" a neuron.  However, the below shows that the derivate of a sigmoid function is the the sigmoid times its complement.  When the input is zeoro the derivate is 0.25 However when the input is not close to zero, the derivative become very close to zero, it means it will take a long time for gradient descent to converge to minima.  

$$
\begin{alignat*}{3}
\sigma(z) &= \dfrac {1}{1-e^{-z}} &&\\
\dfrac{d}{dz} \sigma(z)&= \dfrac{d}{dz} \left(\dfrac {1}{1-e^{-z}} \right)&&\\
                       &= \dfrac{d}{dz} (1-e^{-z})^{-1} &&\\
                       &= -(1-e^{-z})^{-2} \dfrac{d}{dz} (1-e^{-z}) &&\\
                       &= -(1-e^{-z})^{-2}~(-e^{-z}) &&\\
                       &= \dfrac{e^{-z}}{(1-e^{-z})^{2}} &&\\
                       &= \dfrac{1}{(1-e^{-z})}~\dfrac{e^{-z}}{(1-e^{-z})} &&\\
                       &= \sigma(z)~\sigma(z)~e^{-z} &&\\
                       &= \sigma(z)~(1-\sigma(z)) &&\because \sigma(z)=\dfrac {1}{1-e^{-z}} \Rightarrow \sigma(z)~e^{-z}=(1-\sigma(z))\\
\end{alignat*}
$$

Sigmoid function is still being used as the activation function for the output layer of binary classification as its ouput is always between 0 and 1.

## ReLU Function

In later neural network studies, ReLU replaced Sigmoid as activation function in Hidden Layer as in ReLU has a better derivative shape that the would coverage quicker when the input is greater than zero. 