## Sigmoid Function

The Sigmoid Function $\sigma(z)=\dfrac{1}{1+e^{-z}}$ was traditionally use as the activation function of neuron in neural net as it has a nice property that its output is naturally bounded between 0 and 1, making it ideal for representing probabilities or "firing" a neuron.  However, its derivative is close to zero when its input ($z$) is not near zero meaning it will take a longer time for gradient descent to converge to minimas.  It is replaced by ReLU function as activation function in Hidden Layer as in ReLU has a better derivative shape that the would coverage quicker when the input is greater than zero.

$$
$$    

