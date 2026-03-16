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

## Applying Chain Rule on Loss Function of Neurons

Loss depends on weight through many intermediate steps, we need to find $w$ that minimize $L$ 

$$
\begin{alignat*}{3}
L &= L(\widehat{y}) &&\\
\widehat{y} &= \sigma(z) && \\
z &= wx + b && \\
\end{alignat*}
$$

Chain Rule helps in tracing how changes in $w$ propagate to $L$:

$$
\dfrac{\partial  L} {\partial w}= \dfrac{\partial } {\partial} \cdot \dfrac{\partial} {\partial} \cdot \dfrac{\partial} {\partial}
$$



   
