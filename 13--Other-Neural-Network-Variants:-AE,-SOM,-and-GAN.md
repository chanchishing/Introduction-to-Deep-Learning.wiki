# Neural Network Variants: AE, SOM, and GAN

This section provides a general introduction to three specialized Neural Network architectures used primarily in unsupervised learning and generative modeling.

## 1. Autoencoder (AE)

### Purpose
The primary goal of an Autoencoder is **Unsupervised Representation Learning**. It is designed to learn a compressed, efficient "code" (latent representation) of input data, typically for dimensionality reduction, feature extraction, or denoising.

### Architecture
An AE consists of a symmetrical structure with two main components:
*   **Encoder ($f$):** Maps the input $x$ to a lower-dimensional latent space $z$.
*   **Bottleneck:** The layer containing $z$, which represents the compressed information.
*   **Decoder ($g$):** Maps the latent representation $z$ back to the original input space to produce a reconstruction $\hat{x}$.

```mermaid
graph LR
    subgraph Encoder
        A[Input Layer: x] --> B[Hidden Layer 1]
        B --> C[Hidden Layer 2]
    end

    subgraph Bottleneck
        C --> D((Latent Space: z))
    end

    subgraph Decoder
        D --> E[Hidden Layer 3]
        E --> F[Hidden Layer 4]
        F --> G[Reconstructed: x̂]
    end

    style D fill:#f96,stroke:#333,stroke-width:2px
    style A fill:#dfd
    style G fill:#dfd
```

### Intuition
By forcing the network to pass information through a lower-dimensional bottleneck, the model is prevented from simply learning the identity function (memorization). It must capture the most salient features (the "signal") while discarding the "noise" to successfully reconstruct the data.

### Loss Function
The model is trained by minimizing the **Reconstruction Loss**, which quantifies the difference between the input and the output.

$$
\begin{alignat*}{4}
&& L(x, \hat{x}) &= \|x - \hat{x}\|^2 && \text{For continuous data (MSE)} \\
&& L(x, \hat{x}) &= -\sum [x \log(\hat{x}) + (1-x) \log(1-\hat{x})] \quad && \text{For binary data (Cross-Entropy)}
\end{alignat*}
$$

## 2. Self-Organizing Maps (SOM)

### Purpose
The SOM (or Kohonen Map) is used for **Dimensionality Reduction** and **Data Visualization**. Unlike other networks, it produces a discrete, low-dimensional (usually 2D) representation of the input space while preserving its **topological properties**.

### Architecture
*   **Input Layer:** Fully connected to the output layer.
*   **Output Layer (2D Grid):** A lattice of neurons, where each neuron $j$ is associated with a weight vector $w_j$ of the same dimension as the input.

```mermaid
graph TD
    subgraph Input_Space
        In[Input Vector: x]
    end

    subgraph Competitive_Layer_2D_Grid
        direction TB
        N1((n1)) --- N2((n2)) --- N3((n3))
        N4((n4)) --- BMU(((BMU))) --- N5((n5))
        N6((n6)) --- N7((n7)) --- N8((n8))
    end

    In -- "Weights: w_j" --> N1
    In -- "Weights: w_j" --> BMU
    In -- "Weights: w_j" --> N8

    style BMU fill:#f96,stroke:#333,stroke-width:4px
    note1[Weights of BMU and Neighbors move toward x]
```


### Intuition
SOMs utilize **Competitive Learning**. Instead of backpropagation, neurons compete for the right to respond to an input. The neuron with weights most similar to the input is the "winner," and it (along with its neighbors) updates its weights to become more like the input. Imagine a 2D mesh "wrapping" itself around a 3D data cloud.

### Optimization Logic
The SOM identifies the **Best Matching Unit (BMU)** for an input $x$:

$$ i(x) = \arg\min_j \|x - w_j\| $$

The weight update rule for neuron $j$ is:

$$ w_j(t+1) = w_j(t) + \eta(t) \cdot h_{ij}(t) \cdot [x - w_j(t)] $$

where $\eta(t)$ is the learning rate and $h_{ij}(t)$ is the neighborhood function.

## 3. Generative Adversarial Networks (GAN)

### Purpose
GANs are **Generative Models** designed to create new, synthetic data samples that are indistinguishable from a target distribution. Unlike Autoencoders, which map inputs to a latent space, GANs learn to sample from a prior distribution (noise) to generate novel data.

### Architecture
GANs consist of two neural networks playing a **Zero-Sum Game**:
*   **Generator ($G$):** A differentiable function that transforms random noise $z$ into a synthetic sample $G(z)$.
*   **Discriminator ($D$):** A binary classifier that outputs a probability $D(x)$ representing the likelihood that $x$ came from the real data distribution rather than $G$.

```mermaid
graph LR
    subgraph Latent_Space
        Z[Random Noise: z]
    end

    subgraph Networks
        G[Generator: G]
        D[Discriminator: D]
    end

    subgraph Data_Sources
        Real[Real Dataset: p_data]
    end

    Z --> G
    G -- "Fake Sample: G(z)" --> D
    Real -- "Real Sample: x" --> D

    D -- "D(x) / D(G(z))" --> Out{Classification}
    
    Out -- "Feedback to D" --> D
    Out -- "Feedback to G" --> G

    style G fill:#bbdefb,stroke:#1976d2,stroke-width:2px
    style D fill:#ffcdd2,stroke:#d32f2f,stroke-width:2px
    style Out fill:#fff9c4,stroke:#fbc02d
```


### Intuition
The Generator acts as a "counterfeiter," trying to produce realistic fakes, while the Discriminator acts as "police," trying to detect them. As they train simultaneously, the Generator becomes better at creating realism, and the Discriminator becomes better at detection. Ideally, the system reaches a **Nash Equilibrium** where $D(x) = 0.5$, meaning the Discriminator can no longer distinguish real from fake.

### Loss Function: The Minimax Game
The objective is modeled using Binary Cross-Entropy (BCE). The goal is to find a saddle point where $V(D, G)$ is maximized with respect to $D$ and minimized with respect to $G$.

$$
\begin{alignat*}{4}
&& \min_{G} \max_{D} V(D, G) &= \mathbb{E}_{x \sim p_{data}(x)}[\log D(x)] + \mathbb{E}_{z \sim p_{z}(z)}[\log(1 - D(G(z)))] &&
\end{alignat*}
$$

**What is the loss measuring?**
*   **For the Discriminator ($D$):** The loss measures its ability to correctly label real data as "1" ( the first term $\log D(x)$ ) and generated data as "0" ( the second term $\log(1 - D(G(z)))$ ). $D$ wants to maximize this value.
*   **For the Generator ($G$):** The loss measures its failure to fool the Discriminator. $G$ wants to minimize the second term, which is equivalent to maximizing $D(G(z))$ — making the Discriminator believe the fake data is real.

**Notation Key:**
*   $V(D, G)$: The Value function of the minimax game.
*   $D(x)$: The Discriminator's estimate of the probability that real data instance $x$ is real.
*   $G(z)$: The Generator's output when given noise $z$.
*   $D(G(z))$: The Discriminator's estimate of the probability that a fake instance is real.
*   $\mathbb{E}$: The expected value over the indicated distribution.

> **Tutor Insight:** 
> In practice, the Generator often suffers from "Vanishing Gradients" early in training because $D$ can easily tell the fakes are fake ( $D(G(z)) \approx 0$ ). To fix this, researchers often train the Generator to maximize $\log D(G(z))$ instead of minimizing $\log(1 - D(G(z)))$. This provides much stronger gradients in the early stages of the game.