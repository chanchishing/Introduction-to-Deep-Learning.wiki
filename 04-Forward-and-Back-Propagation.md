## Derivative Chain Rule Quick Review

The chain rule tells us how to find the derivative of a composite function.  If $h(x)=g(f(x))$,

$$
h'(x)=g'\left(f(x)\right) \cdot f('x)
$$

or

$$
\dfrac {d} {dx}~h(x) = \dfrac{d}{dx}~g\left(f(x)\right) = \dfrac{dg}{df} \cdot \dfrac{df}{dx}
$$

**Intuitive Explanation**
- If a car travels twice as fast as a bicycle and the bicycle is four times as fast as a walking man, then the car travels 2 × 4 = 8 times as fast as the man.

## Applying Chain Rule to a single Neuron

Loss depends on weight through many intermediate steps, we need to find $w$ that minimize $L$ 

$$
\begin{alignat*}{3}
L &= L(a) &&\\
a &= \sigma(z) && \\
z &= wx + b && \\
\end{alignat*}
$$

Chain Rule helps in tracing how changes in $w$ propagate to $L$:

$$
\dfrac{\partial  L} {\partial w}= \dfrac{\partial L} {\partial a} \cdot \dfrac{\partial a} {\partial z} \cdot \dfrac{\partial z} {\partial w}
$$

For example, a neuron with input $x$, weight $w$, activation is sigmoid and the Loss in Binary Cross Entropy is:

$$
\begin{alignat*}{3}
z &= wx + b && \Rightarrow \dfrac{\partial z} {\partial w}=x\\
a &= \sigma(z) = \dfrac{1}{1+e^{-z}}&& \Rightarrow \dfrac{\partial a} {\partial z}=\sigma(z)(1-\sigma(z))=a(1-a)\\
L &= -[y~\log(a)+(1-y)~\log(1-a)] &&\Rightarrow \dfrac{\partial L} {\partial a}=-\dfrac{y}{a} + \dfrac{(1-y)}{(1-a)}\\
\end{alignat*}
$$


- Derivation of $\dfrac{\partial a} {\partial z}$ [see here](https://github.com/chanchishing/Introduction-to-Deep-Learning/wiki/01-Sigmoid,-ReLU-and-Softmax#sigmoid-function)

- Derivation of $\dfrac{\partial L} {\partial a}$ [see here](https://github.com/chanchishing/Introduction-to-Deep-Learning/wiki/03-Loss-Function#binary-classification-loss---binary-cross-entropy)

$$
\begin{alignat*}{3}
\therefore \dfrac{\partial  L} {\partial w}& = \dfrac{\partial L} {\partial a} \cdot \dfrac{\partial a} {\partial z} \cdot \dfrac{\partial z} {\partial w} &&\\
&=\left(-\dfrac{y}{a} + \dfrac{(1-y)}{(1-a)} \right) \cdot a(1-a) \cdot x && \\
&=(a-y) \cdot x && \\
\end{alignat*}
$$

- **Forward Propagation:** Calculate $z$, then $a$, then Loss $L$.
- **Backward Propagation:** Calculate the gradient from $a$ and truth label $y$, $\frac{\partial L}{\partial w} = (a-y)x$.





