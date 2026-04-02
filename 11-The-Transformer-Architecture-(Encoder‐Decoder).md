## 1. High-Level Architecture Overview

The Transformer follows an **Encoder-Decoder** structure:
* **Encoder:** Processes the input sequence into a continuous representation (contextual embeddings).
* **Decoder:** Uses the encoder's representation to generate an output sequence, one token at a time.

```mermaid
graph TD
    In[Input Tokens] --> PE1[Embeddings + Positional Encoding]
    PE1 --> Enc[Encoder Stack]
    Enc --> Cross[Cross-Attention Bridge]
    Out[Shifted Output Tokens] --> PE2[Embeddings + Positional Encoding]
    PE2 --> Dec[Decoder Stack]
    Cross --> Dec
    Dec --> Lin[Linear + Softmax]
    Lin --> Prob[Output Probabilities]
```

### The Information Flow: From Context to Generation

The Transformer architecture represents a fundamental departure from the sequential processing of Recurrent Neural Networks (RNNs). At its core, the model is designed to handle long-range dependencies and enable massive parallelization by replacing recurrence with a mechanism known as **Attention**. The diagram above illustrates the macro-level interaction between the two primary components: the **Encoder** and the **Decoder**.

The process begins at the **Input Stage**, where raw tokens are converted into high-dimensional vectors via **Embeddings**. Because the Transformer lacks an inherent sense of sequence, **Positional Encodings** are injected into these embeddings to preserve the structural order of the sentence. This combined representation then flows into the **Encoder Stack**. The Encoder acts as a deep feature extractor; it processes the entire input sequence simultaneously using bidirectional self-attention. This allows every token to "attend" to every other token in the sequence, resulting in a rich, contextualized latent representation where the meaning of a specific word (e.g., "bank") is informed by its surrounding context ("river" vs. "money").

Once the Encoder has distilled the input into these complex feature vectors, they are passed across the **Cross-Attention Bridge**. This is the critical intersection where the model aligns the source data with the target output. The **Decoder** uses this information to begin the generation process. Unlike the Encoder, the Decoder is **auto-regressive**—it generates the output sequence one token at a time. It utilizes its own previous outputs as its current input, ensuring that the generation remains coherent based on what has already been produced, while simultaneously "looking back" at the Encoder's notes to stay grounded in the original input.

Finally, the Decoder’s internal representations are passed through a **Linear layer** and a **Softmax function**. This converts abstract hidden states into a probability distribution across the entire vocabulary, allowing the model to select the most likely next token. This cycle repeats—appending each new token to the decoder input—until an end-of-sequence signal is reached. By decoupling the "understanding" phase from the "generation" phase, the Transformer achieves a level of efficiency and accuracy that forms the basis of all modern Large Language Models (LLMs).

> **Tutor Insight:** Think of the Encoder as the "reader" that understands the full context of the source text, and the Decoder as the "writer" that generates the target text while periodically looking back at the "reader's" notes.

## 2. Input Processing: Positional Encoding

Since the Transformer does not use recurrence or convolution, it has no inherent way of knowing the relative or absolute positions of tokens in a sequence. To address this, we inject **Positional Encodings** into the input embeddings.

### The Problem of Permutation Invariance
Without positional info, the self-attention mechanism treats the sequence as a "bag of words." The attention score between "Dog" and "Bites" would be identical regardless of whether the sentence is "Dog bites man" or "Man bites dog."

### Implementation: Sinusoidal Encodings
The original Transformer uses fixed trigonometric functions to generate a unique signature for each position $pos$ and dimension $i$:

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$
$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

* **Why Sine/Cosine?** These functions allow the model to easily learn to attend by relative positions, as for any fixed offset $k$, $PE_{pos+k}$ can be represented as a linear function of $PE_{pos}$.
* **Integration:** These encoding vectors are added (not concatenated) directly to the input word embeddings.

> **Deep Dive:** Why add instead of concatenate? Adding preserves the dimensionality ($d_{model}$), keeping the model computationally efficient. Even though it "corrupts" the embedding slightly, the model learns during training to separate the semantic signal from the positional signal.


## 3. The Encoder: Multi-Head Self-Attention (MHSA)

The Encoder's job is to create a high-level representation of the input. It consists of a stack of $N$ identical layers.

### Step A: Scaled Dot-Product Attention
The fundamental building block is the Attention mechanism. For every input, we generate three vectors via learned weight matrices $W^Q, W^K, W^V$:
1.  **Query ($Q$):** Represents the current token looking for context.
2.  **Key ($K$):** Represents all tokens being looked at (acts as an index).
3.  **Value ($V$):** The actual content information to be extracted.

The attention output is calculated as:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

### Step B: The "Multi-Head" Concept
Rather than performing a single attention function, we split the $Q, K, V$ into $h$ different "heads."
* **Parallel Learning:** Each head can focus on a different type of relationship (e.g., one head focuses on grammar, another on coreference resolution like "he" referring to "John").
* **Concatenation:** The outputs of all heads are concatenated and projected back to the original dimension.

> **Tutor Insight:** In exams, you might be asked why we scale by $\sqrt{d_k}$. Remember: as dimensions grow, the dot product $QK^\top$ can grow very large in magnitude, pushing the softmax into regions with extremely small gradients. The scaling factor "tames" these values to ensure stable backpropagation.

### Step C: Position-wise Feed-Forward Network (FFN)

While the Attention mechanism is responsible for "routing" information between tokens, the **FFN** is responsible for "processing" that information. It is applied to each token position separately and identically.

#### The Formula
The FFN consists of two linear transformations with a **ReLU** activation in between:

$$\text{FFN}(x) = \left[ \text{ReLU}(xW_1 + b_1) \right] W_2 + b_2$$

#### Key Characteristics
* **Expansion-Contraction:** It typically follows a "bottleneck" structure. The first layer expands the input dimension ($d_{model} = 512$) to a larger latent space ($d_{ff} = 2048$), and the second layer projects it back to $d_{model}$.
* **Position-wise:** The same weights ($W_1, W_2$) are applied to every token in the sequence. There is no interaction between different tokens in this step.

#### Why is it needed?
1.  **Non-Linearity:** Self-attention is essentially a weighted average (a linear operation). The FFN introduces the non-linearity (via ReLU) necessary for the model to learn complex, high-order functions.
2.  **Knowledge Storage:** If Attention is the "search engine" that finds relevant context, the FFN is the "processor" that transforms those raw signals into meaningful features. It acts as a local memory for the model to store factual and syntactic patterns.

> **Deep Dive:** In practice, the FFN accounts for roughly **two-thirds** of the total parameters in a Transformer. This confirms its role as the primary "computational engine" where the actual transformation of data occurs.

## 4. The Decoder: Auto-regressive Generation

While the Encoder is designed to understand the entire input at once, the **Decoder** is designed to generate the output sequence one token at a time. This is known as **auto-regressive** generation.

```mermaid
graph BT
    subgraph Decoder_Block
    MHA[Masked Self-Attention] --> AN1[Add & Norm]
    AN1 --> CA[Cross-Attention]
    EncOut[Encoder Output] -.-> CA
    CA --> AN2[Add & Norm]
    AN2 --> FFN[Feed Forward]
    FFN --> AN3[Add & Norm]
    end
    In[Shifted Output Tokens] --> MHA
    AN3 --> Out[To Linear/Softmax]
```

### 4.1 Masked Multi-Head Self-Attention
The first sub-layer in the decoder is a modified version of the self-attention found in the encoder. Its primary purpose is to ensure the model remains **causal**.

- **The Problem:** During training (Teacher Forcing), we provide the model with the entire target sentence. Without a mask, the model would simply "look ahead" at the next word in the sequence rather than learning to predict it.
- **The Solution (Look-Ahead Mask):** We apply a mask to the attention scores. Specifically, for any position $i$, the model is prevented from attending to any position $j$ where $j > i$. 
- **Mathematical Implementation:** In the attention calculation, we set the values of the future positions to $-\infty$ before the softmax:
    
  $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top + \text{Mask}}{\sqrt{d_k}}\right)V$$
  
    Where the mask is $0$ for allowed positions and $-\infty$ for illegal (future) positions.



### 4.2 Multi-Head Cross-Attention (Encoder-Decoder Attention)
This layer is the "bridge" that allows the decoder to access the information processed by the encoder. It works similarly to standard attention, but the source of the vectors changes:

* **Queries ($Q$):** Come from the previous layer of the **Decoder** (representing the current word being generated).
* **Keys ($K$) and Values ($V$):** Come from the final output of the **Encoder** stack (representing the context of the entire input sentence).



By using the Decoder's query to probe the Encoder's keys, the model identifies which parts of the input sentence are most relevant to the word currently being produced.

### 4.3 Position-wise Feed-Forward Network (FFN)
After the two attention stages, the decoder uses the same FFN architecture as the encoder to process the combined information.

#### The Formula
As established, we use the bracketed notation to clearly separate the expansion and contraction phases:

$$\text{FFN}(x) = \left[ \text{ReLU}(xW_1 + b_1) \right] W_2 + b_2$$

#### Function in the Decoder
1.  **Integration:** It takes the output of the cross-attention layer—which contains both "what has been said" and "what was in the input"—and transforms it into a richer representation.
2.  **Preparation:** This representation is then ready for the final Linear and Softmax layers to convert the hidden state into an actual word prediction.

> **Deep Dive:** Why have two attention layers in the decoder but only one in the encoder? The encoder only needs to understand the input. The decoder, however, has two tasks: it must understand the **internal consistency** of the output it has generated so far (Masked Self-Attention) and it must maintain **faithfulness** to the original input (Cross-Attention).