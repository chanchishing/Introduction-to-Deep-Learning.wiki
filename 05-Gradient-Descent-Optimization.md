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
Mini-batch Gradient Descent is a intermediate between Full-batch Gradient Descent and Stochastic Gradient Descent. $B$ samples (typically between 32 to 256) are drawn from dataset is used to calculate gradient.

$$
w \leftarrow w - \alpha \dfrac{1}{B} \sum_{i \in batch} \nabla L_i
$$

### Momentum

$$
v_t=\beta v_{t-1} +\nabla L(w_t)
$$

$$
w_{t+1}=w_t - \alpha v_t
$$
