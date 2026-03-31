## 1. Word Embeddings - Vector Representation of Meaning

### 1.1 The Concept: From One-Hot to Dense Vectors
Before embeddings, we used **One-Hot Encoding**. If our vocabulary size ($V$) was 50,000, the word "Apple" was a vector of 49,999 zeros and a single one.

#### Problems with One-Hot Encoding:
1.  **Sparsity:** High memory usage ($V \times V$ matrices).
2.  **Lack of Semantics:** The dot product of "Apple" and "Orange" is $0$. The model thinks they are as unrelated as "Apple" and "Physics."

**Word Embeddings** solve this by mapping words into a continuous, low-dimensional space $\mathbb{R}^d$ (where $d$ is typically 50 to 1024).

### 1.2 How Vectors are Generated: The Word2Vec Framework
We don't "assign" numbers to words; we **train** them. The core intuition is the **Distributional Hypothesis**: *"A word is characterized by the company it keeps."*

#### A. The Architecture (Skip-gram)
In the **Skip-gram** model, we use a center word ($w_t$) to predict its surrounding context words.

1.  **Input:** A one-hot encoded vector $x \in \mathbb{R}^V$.
2.  **Hidden Layer (The Embedding):** A weight matrix $W_{embed} \in \mathbb{R}^{V \times d}$. 
    * When you multiply the one-hot vector by $W_{embed}$, you are effectively "selecting" one row of the matrix. This row is the **Word Embedding**.
3.  **Output Layer:** A second matrix $W_{output} \in \mathbb{R}^{d \times V}$ followed by a Softmax to predict context probabilities.

#### B. The Objective Function
We maximize the log-likelihood of observing the context words $c$ given the target word $w$:

$$J(\theta) = \frac{1}{T} \sum_{t=1}^{T} \sum_{-m \le j \le m, j \neq 0} \log P(w_{t+j} | w_t)$$


### 1.3 Mathematical Intuition: The "Lookup Table"
Technically, an Embedding layer is just a **Linear Layer without a bias or activation function**.

$$e_w = x_w \cdot W_{embed}$$

Where:
* $x_w$ is the One-Hot vector $[0, 0, 1, ..., 0]$.
* $W_{embed}$ contains the learnable weights.
* $e_w$ is the resulting dense vector.

**During Backpropagation:** If the model sees "Coffee" and "Tea" in similar contexts (e.g., "...drank hot ___"), the gradients will push the vectors for "Coffee" and "Tea" closer together in the $d$-dimensional space to minimize the loss.

### 1.4 Geometric Properties
Once trained, these vectors exhibit spatial relationships often visualized through **Cosine Similarity**:
$$\cos(\theta) = \frac{A \cdot B}{\|A\| \|B\|}$$

> **Note:** This leads to the famous linguistic analogies: 
> $$Vector(\text{"King"}) - Vector(\text{"Man"}) + Vector(\text{"Woman"}) \approx Vector(\text{"Queen"})$$

## 2. Positional Encoding

### 2.1 The Problem: Permutation Invariance
In RNNs and LSTMs, the model processes tokens one by one, inherently capturing the order of the sequence. However, the **Attention Mechanism** processes all tokens in parallel. 

* **The Issue:** If we shuffle the input sentence (e.g., "Dog bites man" vs. "Man bites dog"), the Attention mechanism would produce the exact same relationships/outputs. 
* **The Goal:** We need to "inject" information about the relative or absolute position of the tokens in the sequence.

### 2.2 Sinusoidal Positional Encoding
The original Transformer uses fixed sinusoidal functions to map each position to a unique vector. For a position $pos$ and a dimension index $i$ within a model of dimension $d$:

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right)$$
$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)$$

#### How it is Integrated:
We do not append the position; we **add** it directly to the word embedding.

$$\text{Input to Model} = \text{Token Embedding} + \text{Positional Encoding}$$

### 2.3 Why Sinusoids Work
Sinusoidal encodings were chosen for several mathematical advantages:
1. **Uniqueness:** Every position $(0, 1, 2, \dots)$ results in a unique vector signature.
2. **Smooth Variation:** Nearby positions have similar encoding vectors, helping the model generalize distance.
3. **Relative Positions:** Because of trigonometric identities, $PE_{pos+k}$ can be represented as a **linear function** of $PE_{pos}$. This allows the model to easily learn to attend by relative distances.

For any fixed offset $k$, there exists a linear transformation matrix $M$ such that $PE_{pos+k} = M \cdot PE_{pos}$.

For a given dimension pair $(2i, 2i+1)$ with frequency $\omega_i$, the transformation is:

$$
\begin{bmatrix} 
\sin(\omega_i(pos+k)) \\ 
\cos(\omega_i(pos+k)) 
\end{bmatrix} = 
\begin{bmatrix} 
\cos(\omega_i k) & \sin(\omega_i k) \\ 
-\sin(\omega_i k) & \cos(\omega_i k) 
\end{bmatrix}
\begin{bmatrix} 
\sin(\omega_i pos) \\ 
\cos(\omega_i pos) 
\end{bmatrix}
$$


4. **Extrapolation:** Theoretically, this method allows the model to handle sequence lengths longer than those seen during training (unlike learned embeddings).


### 2.4 Fixed vs. Learned Encodings
While the original Transformer uses fixed sinusoids, modern models (like BERT and GPT) often use **Learned Positional Embeddings**.

| Feature | Fixed (Sinusoidal) | Learned (Embedding) |
| :--- | :--- | :--- |
| **Parameters** | 0 (Computed via formula) | $Max\_Length \times d$ (Trainable) |
| **Extrapolation** | Can generalize to longer sequences | Limited to $Max\_Length$ |
| **Complexity** | Mathematically rigid | Can capture more complex patterns |
| **Usage** | Original Transformer | BERT, GPT, RoBERTa |

---

### 💡 Tutor Deep Dive: Addition vs. Concatenation
A common question is: *"Why do we ADD the position vector to the embedding instead of CONCATENATING it?"*

If we concatenated, the model would have a clear separation between "meaning" and "position," but it would increase the input dimensionality ($d$). By **adding**, we are essentially "coloring" the word embedding with a positional signal. Because word embeddings typically occupy a high-dimensional space ($d=512$ or $768$), there is enough "room" for the model to learn to separate the semantic signal from the positional signal during training without increasing memory overhead.



## 2. Positional Encoding (PE)

### 2.1 The Need for Position
As established in Section 1, embeddings provide semantic meaning but lack structural order. Because the Transformer's attention mechanism is **permutation invariant** (treating a sequence like a "bag of words"), we must inject positional information.

* **The Problem:** Without PE, "Dog bites man" and "Man bites dog" result in identical hidden representations.
* **The Solution:** We add a unique positional signal to each token embedding.

---

### 2.2 Sinusoidal Positional Encoding
The original Transformer uses fixed sinusoidal functions of varying frequencies to map each position $pos$ and dimension index $i$ to a unique value.

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right)$$
$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)$$

#### Integration Method:
Unlike some architectures that concatenate, Transformers **add** the encoding directly to the embedding.
$$\text{Input} = \text{Token\_Embedding} + \text{Positional\_Encoding}$$

> **Note:** $i$ refers to the dimension index within the embedding vector. This ensures that every "slot" in the $d_{model}$ vector is modified by a unique wave frequency.

---

### 2.3 Mathematical Proof: Relative Position Property
A key property of sinusoids is that $PE_{pos+k}$ can be expressed as a linear function of $PE_{pos}$. This allows the model to easily learn and attend to **relative distances**.

#### The Rotation Matrix
For each pair of dimensions $(2i, 2i+1)$, the transformation between a position and its offset $k$ is a **Rotation Matrix**:

$$
\begin{bmatrix} 
PE_{pos+k, 2i} \\ 
PE_{pos+k, 2i+1} 
\end{bmatrix} = 
\begin{bmatrix} 
\cos(\omega_i k) & \sin(\omega_i k) \\ 
-\sin(\omega_i k) & \cos(\omega_i k) 
\end{bmatrix}
\begin{bmatrix} 
PE_{pos, 2i} \\ 
PE_{pos, 2i+1} 
\end{bmatrix}
$$

**Why this matters:**
1. **Linearity:** The transformation $M_k$ consists only of constants ($\sin(\omega k)$ and $\cos(\omega k)$).
2. **Position Independence:** The matrix $M_k$ depends only on the distance $k$, not the absolute position $pos$. 
3. **Intuition:** The model can learn to attend to "the word 3 positions to the left" using the same weights regardless of where in the sentence it is.

---

### 2.4 Comparison: Fixed vs. Learned Encodings
| Feature | Fixed (Sinusoidal) | Learned (Embedding) |
| :--- | :--- | :--- |
| **Parameters** | 0 (Calculated via formula) | $Max\_Len \times d$ (Trainable) |
| **Extrapolation** | Can generalize to longer sequences | Limited to max length seen in training |
| **Usage** | Original Transformer | BERT, GPT |



## 3. The Attention Mechanism (Sequence-to-Sequence)

### 3.1 The Encoder-Decoder Bottleneck
In a standard Sequence-to-Sequence (Seq2Seq) model, the Encoder must compress the entire input sentence into a single **fixed-size context vector** ($c$).


#### The Problem:
1.  **Information Loss:** For long sentences, a single vector cannot capture all the nuances.
2.  **Vanishing Gradient:** By the time the decoder starts, the "signal" from the beginning of the input sentence has often faded.
3.  **Efficiency:** The model tries to "force-fit" variable-length input into a fixed-length bottleneck.

### 3.2 The Attention Intuition: "Looking Back"
Instead of forcing the Decoder to rely on one static vector, **Attention** allows the Decoder to "look back" at all hidden states produced by the Encoder.

* **Human Analogy:** When a human translates "The cat sat on the mat." (English) to "Le chat était assis sur le tapis." (French) as they write the French word *"chat"*, they are specifically looking at the English word *"cat"*. 
* **Mechanism:** The model assigns a "weight" to each input word based on its relevance to the current word being generated.


### 3.3 Mathematical Formulation of Attention
Attention is computed in three distinct steps for every timestep $t$ in the Decoder.

#### Step 1: Scoring ($e_{ti}$)
Compare the current Decoder hidden state ($s_t$) with every Encoder hidden state ($h_i$) to find a "match" score.
$$e_{ti} = \text{score}(s_t, h_i)$$

#### Step 2: Normalization ($\alpha_{ti}$)
Convert these raw scores into a probability distribution using the **Softmax** function.
$$\alpha_{ti} = \frac{\exp(e_{ti})}{\sum_{j} \exp(e_{tj})}$$
* **Property:** $\sum_{i} \alpha_{ti} = 1$. This ensures the "attention" is distributed across the input.

#### Step 3: The Context Vector ($c_t$)
Calculate a **weighted sum** of all Encoder states. Unlike the bottleneck model, this $c_t$ is dynamic and changes at every timestep $t$.
$$c_t = \sum_{i} \alpha_{ti} h_i$$


### 3.4 Architecture Flow
```mermaid
graph LR
    subgraph Encoder
    h1[h1: The]
    h2[h2: cat]
    h3[h3: sat]
    end

    subgraph Attention_Layer
    Score[Score & Softmax]
    end

    subgraph Decoder
    st[st: Decoder State]
    ct[ct: Context Vector]
    end

    h1 --> Score
    h2 --> Score
    h3 --> Score
    st --> Score
    Score --> ct
    ct --> Output[Output: chat]
```

### 💡 Tutor Deep Dive: Word Embeddings vs. Attention Context Vectors

One common point of confusion in exams is the difference between the **Word Embedding** ($e_w$) we discussed in Section 1 and the **Context Vector** ($c_t$) discussed here. Here is the breakdown:

### 1. The Inputs (Static)
* **What:** Word Embeddings (from Word2Vec/GloVe).
* **Source:** A pre-trained lookup table.
* **Property:** The vector for "bank" is always the same, regardless of whether it's a "river bank" or a "savings bank."
* **Role:** These are the **inputs** fed into the Encoder RNN.

### 2. The Hidden States (Encoded)
* **What:** Encoder Hidden States ($h_i$).
* **Source:** The output of an LSTM/RNN at each timestep.
* **Property:** These are **context-aware**. The $h_i$ for "bank" will look different if the previous words were "river" vs. "money."

### 3. The Context Vector (Dynamic)
* **What:** The Attention Context Vector ($c_t$).
* **Source:** A weighted sum of all $h_i$ ($c_t = \sum \alpha_{ti} h_i$).
* **Property:** This is **task-specific**. At decoder step $t=1$, $c_t$ might focus on the Subject. At $t=2$, it might focus on the Verb.
* **Role:** It effectively "solves" the bottleneck by allowing the Decoder to selectively ignore or emphasize specific parts of the input sentence at every step of the translation.

| Feature | Word Embedding | Hidden State ($h_i$) | Context Vector ($c_t$) |
| :--- | :--- | :--- | :--- |
| **Level** | Word-level | Sequence-level | Decoder-level |
| **Context?** | No (Static) | Yes (Local/Past) | Yes (Global/Relevant) |
| **Changes?** | Fixed after training | Changes per word | Changes per output word |

