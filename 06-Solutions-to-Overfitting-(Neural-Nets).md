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

**Note on Adam vs AdamW:** While L2 Regularization and Weight Decay result in the exact same mathematical update rule in standard Stochastic Gradient Descent (SGD), they behave differently in adaptive optimizers like Adam. Modern frameworks use a specific optimizer called AdamW to ensure true weight decay is applied independently of the loss gradient.  AdamW explicitly separates the two concepts: it calculates the normal data gradients using Adam, and then applies the proportional Weight Decay directly to the weights at the very end of the step. 


### Dropout Regularization

Dropout is another highly effective regularization technique used to prevent overfitting in neural networks. Instead of modifying the loss function (like L2 Regularization), Dropout modifies the network architecture dynamically during training.

#### How Dropout Works During Training

At each training step (for every mini-batch), the network randomly "drops" a subset of neurons. 

1. For each neuron in a layer, drop the neuron with a probability of $p$.
2. For a dropped neuron, set that neuron's activation to 0 (effectively removing it from the network for this step).
3. Continue the forward and backward passes normally using only the remaining active (not dropped) neurons.

The new activation $\tilde{a}_j$ is the original activation $a_j$ multiplied by a mask $m_j$:

$$
\tilde{a}_j = a_j \cdot m_j \quad \text{where } m_j \sim \text{Bernoulli}(1 - p)
$$

**(Note: $1-p$ is the probability of keeping the neuron, often called the "keep probability").**

- **Common dropout rate:** $p = 0.2$ to $0.5$


#### Training vs. Inference (Testing)

Because neurons are dropped during training, the network's behavior must be adjusted during inference so that predictions remain scaled correctly.

**During Training:**
- Neurons are dropped randomly with probability $p$.
- The network sees a different "thinned" version of itself at each batch.

**During Inference (Testing):**
- **Use ALL neurons** (turn dropout off).
- **Standard Scaling:** Because the network now has more active neurons than it did during training, the overall output will be artificially high. To compensate, all activations must be scaled by $(1 - p)$.

**The Modern Approach: "Inverted Dropout"**
Instead of scaling at inference (which slows down prediction times), modern deep learning frameworks (like PyTorch and Keras) use **Inverted Dropout**:
- During training, the activations of the *kept* neurons are artificially boosted by dividing them by $(1 - p)$. 
- **Benefit:** Absolutely no scaling or math changes are needed at inference time!


#### Why Dropout Works

There are two primary theories for why this randomized dropping prevents overfitting so effectively:

**Theory 1: Prevents Co-adaptation**
- Because neurons are randomly turned off, they cannot rely on the outputs of specific neighboring neurons to fix their mistakes.
- Each neuron is forced to learn independently useful features.
- It forces the network to create redundant representations of the data, making the model highly robust.

**Theory 2: Implicit Ensemble**
- Every time a unique set of neurons is dropped, the model becomes a slightly different "thinned" network.
- Training across many epochs means the network is essentially training exponentially many different smaller networks simultaneously.
- When all neurons are turned back on during inference, it acts like an **ensemble average** of all those smaller networks' predictions.

#### Dropout in Practice

**Where to apply it:**
- **Typically:** After Fully Connected (Dense) layers.
- **Sometimes:** After Convolutional layers (though less common, and usually requires specialized spatial dropout).
- **Never:** On the Output layer (you don't want to randomly drop your final predictions!).

**Typical Dropout Rates ($p$):**
- Fully Connected (Dense) layers: **$0.5$** (Drops 50% of neurons)
- Convolutional layers: **$0.2$ to $0.3$** (Drops 20-30% of neurons)


### Dropout Regularization

Dropout is another highly effective regularization technique used to prevent overfitting in neural networks. Instead of modifying the loss function (like L2 Regularization), Dropout modifies the network architecture dynamically during training.

#### How Dropout Works During Training

At each training step (for every mini-batch), the network randomly "drops" a subset of neurons. 

1. For each neuron in a layer, drop the neuron with a probability of $p$.
2. For a dropped neuron, set that neuron's activation to 0 (effectively removing it from the network for this step).
3. Continue the forward and backward passes normally using only the remaining active (not dropped) neurons.

The new activation $\tilde{a}_j$ is the original activation $a_j$ multiplied by a mask $m_j$:

$$
\tilde{a}_j = a_j \cdot m_j \quad \text{where } m_j \sim \text{Bernoulli}(1 - p)
$$

**(Note: $1-p$ is the probability of keeping the neuron, often called the "keep probability").**

- **Common dropout rate:** $p = 0.2$ to $0.5$


#### Training vs. Inference (Testing)

Because neurons are dropped during training, the network's behavior must be adjusted during inference so that predictions remain scaled correctly.

#### Training vs. Inference (Testing)

Because neurons are dropped during training, the network's behavior must be adjusted during inference so that predictions remain scaled correctly.

**During Training:**
- Neurons are dropped randomly with probability $p$.
- The network sees a different "thinned" version of itself at each batch.
- Because fewer neurons are passing signals forward, the network learns larger weights for the remaining active neurons to compensate. The active neurons effectively "work harder" than they would if all neurons were present.

**During Inference (Testing):**
- **Use ALL neurons** (turn dropout off).
- **Standard Scaling:** Because all neurons are now working (and they were trained to output stronger signals), the overall output will be artificially high. To compensate, all activations must be scaled down by $(1 - p)$.
> **The Statistical Reason (Expected Value)**
> Why scale by exactly $(1-p)$? Neural networks rely on the **Expected Value** ($\mathbb{E}$) of their activations remaining consistent between training and testing so that internal summations do not explode. 
> 
> Let an original neuron's activation be $a$.
> During training, we apply a mask $m$ that is $1$ (with keep probability $1-p$) or $0$ (with drop probability $p$). 
> The expected value of the activation during training is:
>
> $$ \mathbb{E}[a_{\text{train}}] = (a \times P(\text{keeping})) + (0 \times P(\text{dropping})) $$
>
> $$ \mathbb{E}[a_{\text{train}}] = a(1-p) + 0(p) = \mathbf{a(1-p)} $$
>
> 
> During inference, there is no randomness, so the output is simply $a$. To make the inference activation match the expected scale it learned during training, we must artificially apply that scaling factor:
>
> $$ a_{\text{inference}} = \mathbf{a(1-p)} $$

**The Modern Approach: "Inverted Dropout"**
Instead of scaling at inference (which slows down prediction times), modern deep learning frameworks (like PyTorch and Keras) use **Inverted Dropout**:
- During training, the activations of the *kept* neurons are artificially boosted by dividing them by $(1 - p)$. 
- **Benefit:** Absolutely no scaling or math changes are needed at inference time, making predictions mathematically consistent and computationally faster!


#### Why Dropout Works

There are two primary theories for why this randomized dropping prevents overfitting so effectively:

**Theory 1: Prevents Co-adaptation**
- Because neurons are randomly turned off, they cannot rely on the outputs of specific neighboring neurons to fix their mistakes.
- Each neuron is forced to learn independently useful features.
- It forces the network to create redundant representations of the data, making the model highly robust.

**Theory 2: Implicit Ensemble**
- Every time a unique set of neurons is dropped, the model becomes a slightly different "thinned" network.
- Training across many epochs means the network is essentially training exponentially many different smaller networks simultaneously.
- When all neurons are turned back on during inference, it acts like an **ensemble average** of all those smaller networks' predictions.

#### Dropout in Practice

**Where to apply it:**
- **Typically:** After Fully Connected (Dense) layers.
- **Sometimes:** After Convolutional layers (though less common, and usually requires specialized spatial dropout).
- **Never:** On the Output layer (you don't want to randomly drop your final predictions!).

**Typical Dropout Rates ($p$):**
- Fully Connected (Dense) layers: **$0.5$** (Drops 50% of neurons)
- Convolutional layers: **$0.2$ to $0.3$** (Drops 20-30% of neurons)
