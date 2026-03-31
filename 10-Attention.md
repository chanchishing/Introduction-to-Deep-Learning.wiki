# Module: Word Embeddings - Vector Representation of Meaning

## 1. The Concept: From One-Hot to Dense Vectors
Before embeddings, we used **One-Hot Encoding**. If our vocabulary size ($V$) was 50,000, the word "Apple" was a vector of 49,999 zeros and a single one.

### Problems with One-Hot Encoding:
1.  **Sparsity:** High memory usage ($V \times V$ matrices).
2.  **Lack of Semantics:** The dot product of "Apple" and "Orange" is $0$. The model thinks they are as unrelated as "Apple" and "Physics."

**Word Embeddings** solve this by mapping words into a continuous, low-dimensional space $\mathbb{R}^d$ (where $d$ is typically 50 to 1024).

---

## 2. How Vectors are Generated: The Word2Vec Framework
We don't "assign" numbers to words; we **train** them. The core intuition is the **Distributional Hypothesis**: *"A word is characterized by the company it keeps."*



### A. The Architecture (Skip-gram)
In the **Skip-gram** model, we use a center word ($w_t$) to predict its surrounding context words.

1.  **Input:** A one-hot encoded vector $x \in \mathbb{R}^V$.
2.  **Hidden Layer (The Embedding):** A weight matrix $W_{embed} \in \mathbb{R}^{V \times d}$. 
    * When you multiply the one-hot vector by $W_{embed}$, you are effectively "selecting" one row of the matrix. This row is the **Word Embedding**.
3.  **Output Layer:** A second matrix $W_{output} \in \mathbb{R}^{d \times V}$ followed by a Softmax to predict context probabilities.

### B. The Objective Function
We maximize the log-likelihood of observing the context words $c$ given the target word $w$:
$$J(\theta) = \frac{1}{T} \sum_{t=1}^{T} \sum_{-m \le j \le m, j \neq 0} \log P(w_{t+j} | w_t)$$

---

## 3. Mathematical Intuition: The "Lookup Table"
Technically, an Embedding layer is just a **Linear Layer without a bias or activation function**.

$$e_w = x_w \cdot W_{embed}$$

Where:
* $x_w$ is the One-Hot vector $[0, 0, 1, ..., 0]$.
* $W_{embed}$ contains the learnable weights.
* $e_w$ is the resulting dense vector.

**During Backpropagation:** If the model sees "Coffee" and "Tea" in similar contexts (e.g., "...drank hot ___"), the gradients will push the vectors for "Coffee" and "Tea" closer together in the $d$-dimensional space to minimize the loss.

---

## 4. Geometric Properties
Once trained, these vectors exhibit spatial relationships often visualized through **Cosine Similarity**:
$$\cos(\theta) = \frac{A \cdot B}{\|A\| \|B\|}$$

> **Note:** This leads to the famous linguistic analogies: 
> $$Vector(\text{"King"}) - Vector(\text{"Man"}) + Vector(\text{"Woman"}) \approx Vector(\text{"Queen"})$$

---

## 💡 Tutor Deep Dive: Why this matters for Transformers
In your upcoming Attention lectures, remember that the **Input $X$** is actually a sequence of these pre-trained (or randomly initialized but trainable) rows from $W_{embed}$. 

If the embedding for "Apple" is at index $i$ in your vocabulary, the Transformer first grabs row $i$ from the embedding matrix. This vector is what then gets multiplied by $W^Q, W^K,$ and $W^V$. Without a good embedding, the Attention mechanism has no "meaning" to compare.