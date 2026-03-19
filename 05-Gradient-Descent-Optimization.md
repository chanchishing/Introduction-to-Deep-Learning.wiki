### Full-Batch Gradient Descent

Full-Batch Gradient Descent uses the entire data set for each gradient update, it is accurate but slow as gradient of all data points is calculated 

$$
w \leftarrow w-\alpha \dfrac{1}{n} \sum_{i=1}^n \nabla L_i
$$

### Stochastic Gradient Descent
Stochastic Gradient Descent uses one random sample from dataset to calculate gradient to update weight, it is fast but each step may go in the wrong direction

$$
w \leftarrow w - \alpha \nabla L_i~~~~~\text{(one random sample)}
$$

### Mini-batch Gradient Descent
Mini-batch Gradient Descent is a intermediate between Full-batch Gradient Descent and Stochastic Gradient Descent. $B$ samples (typically between 32 to 256) are drawn from dataset is used to calculate gradient.  The noise (not the prefect gradient direction of full dataset) in mini-batch may help to escape local minima.

$$
w \leftarrow w - \alpha \dfrac{1}{B} \sum_{i \in batch} \nabla L_i
$$

### Momentum

In Gradient Descent with Momentum, instead of stepping proportionally to the current gradient, we accumulate gradients using the momentum coefficient $\beta$ (typically $0.9$) to calculate velocity $v$.  Adding Momentum has the advantage that the descent will less likely to oscillate in shallow gradient as there is a higher tendency to travel in the same direction of the last step.

$$
v_t=\beta v_{t-1} +\nabla L(w_t)
$$

$$
w_{t+1}=w_t - \alpha v_t
$$

### Adam: Adaptive Moment Estimation

**Adam** computes **adaptive learning rates** for **each parameter**.  It tracks the moving averages of both the gradient and its square to adjust the step size dynamically.

#### Step 1: Accumulate Moments
At each timestep $t$, we calculate the gradient $g_t$ (which is $\nabla L(w_t)$ ) and update the two moments:

> **Note:** $g_t$, $m_t$, and $v_t$ are vectors with the same shape as the weights. All operations below (multiplication, squaring) are performed **element-wise**, meaning every single weight has its own specific $m_t$ and $v_t$ value.

*   **First Moment ($m_t$ - The Momentum):** Tracks the average direction.

    $$m_t = \beta_1 m_{t-1} + (1 - \beta_1)g_t$$

*   **Second Moment ($v_t$ - The Scaling):** Tracks the average magnitude (uncentered variance).

    $$v_t = \beta_2 v_{t-1} + (1 - \beta_2)g_t^2$$

#### Step 2: Bias Correction
Since $m_t$ and $v_t$ are initialized at $0$, they are biased toward zero during the early stages of training. We correct them using:

$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t} \quad \text{and} \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$

#### Step 3: Parameter Update
The weights are updated by combining the "direction" ( $\hat{m}_t$ ) and the "scale" ( $\sqrt{\hat{v}_t} $):

$$w_{t+1} = w_t - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

### 2. Key Hyperparameters (Standard Defaults)


| Parameter | Recommended Value | Description |
| :--- | :--- | :--- |
| **$\alpha$** | 0.001 | **Learning Rate**: The global step size. |
| **$\beta_1$** | 0.9 | **Momentum decay**: How much we trust past directions. |
| **$\beta_2$** | 0.999 | **Scaling decay**: How much we trust past gradient magnitudes. |
| **$\epsilon$** | 1E-8 | **Epsilon**: A tiny value to prevent division by zero. |


### 3. Why use Adam over standard Momentum?

1.  **Adaptive per-parameter**: While the learning rate $\alpha$ is fixed globally, Adam divides it by $\sqrt{\hat{v}_t}$ **separately for each weight**. This means parameters with large gradients get smaller effective steps (for stability), and parameters with small gradients get larger steps (for speed).
2.  **Handles Sparse Gradients**: Because it divides by the second moment, weights that rarely get updated receive a "boost" when they finally do.
3.  **Automatic "Braking"**: If gradients become very volatile (large variance), the denominator $\sqrt{\hat{v}_t}$ increases, which automatically shrinks the step size to keep training stable.

Note: Some research shown SGD+Momentum sometimes find better minima (especially in image classification).  In practice, it is suggest to try Adam first and if there is signs of overfitting, then try SGD+Momentum with tuning.  

---
##Learning Rate and Batch Size

### Learning Rate
- Too Small: Loss decreases slowly, has no trend to stablize (converge)
- Too Large: Loss oscillates (increase and decrease) widely, may even diverge

### Batch Size trade-off
- Small(8-32):
  - Noisy Gradient estimate as sample size small but the noise may have regularization effect, as a result generalize better
  - Require less memory
  - More update per epoch

- Large(128-512+):  
  - More accurate Gradient estimate, training become more stable, may converge faster 
  - Require more memory
  - More update per epoch
  - Can use a larger learning rate (less likely to oscillate as Gradient estimate more accurate)

In empirical practice suggest linear scaling of batch size and learning rate (if batch size not large). If multiply batch size by $k$, multiply learning rate by $k$.

If Loss does not decrease, try larger learning rate

If Loss oscillate, decrease learning rate

If training is slow, increase batch size


