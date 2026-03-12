## Matrix Representation

For a Neural Net layer $l$ it will takes its input from its previous layer $l-1$.  We can represent the input, weight/bias parameters and output of the layer using matrix notation as follow:

$$
z^{(l)}=W^{(l)}a^{(l-1))}+b^{(l)}
$$

$$
a^{(l)}=\sigma(z^{(l)})
$$

where
- $a^{(l)}$ is the activation output of layer $l$
- $a^{(l-1)}$ is the activation input form previous layer $l-1$
- $\sigma()$ is the activation function
- $W^{(l)}$ is the weight parameter of the layer
- $b^{(l)}$ is the bias parameter of the layer

For a layer with $n^{(l-1)}$ input neurons and $n^{(l)}$ output neurons, the dimension of the matrixes are as follow

|Matrix|Dimension|
|-------|---------|
|$z^{(l)}$|$n^{(l)}$ x1|
|$b^{(l)}$|$n^{(l)}$ x1|
|$W^{(l)}$|$n^{(l)}$ x $n^{(l-1)}$|
|$a^{(l-1)}$|$n^{(l-1)}$ x 1|
|$a^{(l)}$|$n^{(l)}$ x 1|


   