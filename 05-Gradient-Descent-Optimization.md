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

In Gradient Descent with Momentum, instead of stepping proportionally to the current gradient, we accumulate gradients over the last epoch using the momentum coefficient $\beta$ (typically $0.9$) to calculate velocity $v$.  Adding Momentum has the advantage that the descent will less likely to oscillate in shallow gradient as there is a higher tendency to travel in the same direction of the last epochs.

$$
v_t=\beta v_{t-1} +\nabla L(w_t)
$$

$$
w_{t+1}=w_t - \alpha v_t
$$
