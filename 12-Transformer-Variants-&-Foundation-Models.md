# Modern Transformer Variants: BERT & GPT

## 1. BERT: Bidirectional Encoder Representations from Transformers

BERT marks a pivotal shift toward **Transfer Learning** in NLP. Instead of training a specialized model from scratch for every new task, we pre-train an **Encoder-only** architecture on a massive, unlabeled corpus to learn general linguistic patterns. 

For different specific downstream applications, this pre-trained BERT model serves as a high-quality "starting point." Through **Fine-Tuning**, we add a small task-specific layer on top and train the entire stack on a much smaller, labeled dataset. This allows the model to leverage its existing "knowledge" of language to excel at specific tasks with far less data.


```mermaid
graph TD
    subgraph BERT_Architecture [BERT: Encoder-Only / Bidirectional]
        B_In[Input Tokens: CLS, The, cat, sat, SEP] --> B_Enc[BERT Encoder: 12-24 Layers]
        B_Enc --> B_Attn{Bidirectional Attention}
        B_Attn --> B_Out["Contextualized Embeddings: h_CLS, h_1, h_2, h_3, h_SEP"]
        B_Out -- "Use h_CLS" --> B_Task[Task: Classification/NER]
    end

    subgraph GPT_Architecture [GPT: Decoder-Only / Causal]
        G_In[Input Tokens: The, cat, sat, on] --> G_Dec[GPT Decoder]
        G_Dec --> G_Mask{Causal Masked Attention}
        G_Mask --> G_Pred[Predict Next Token: 'the']
        G_Pred --> G_Loop[Append & Repeat]
    end
```

```mermaid
graph TD
    subgraph BERT_Architecture [BERT: Encoder-Only / Bidirectional]
        B_In[Input Tokens: CLS, The, cat, sat, SEP] --> B_Enc[BERT Encoder: 12-24 Layers]
        B_Enc --> B_Attn{Bidirectional Attention}
        B_Attn --> B_Out["Contextualized Embeddings: h_CLS, h_1, h_2, h_3, h_SEP"]
        B_Out -- "Use h_CLS" --> B_Task[Task: Classification/NER]
    end
```

### 1.1 Architecture: Encoder-Only
* **Structure:** Composed of 12 (Base) to 24 (Large) layers of Transformer Encoders.
* **Key Mechanism:** **Bidirectional Self-Attention**. Unlike traditional models that read text left-to-right, BERT looks at the entire sequence simultaneously.
* **Output:** Generates **Contextualized Embeddings** ($h_0, h_1, \dots, h_n$) where the representation of a word (e.g., "bank") changes based on its surrounding context ("river bank" vs. "bank account").

### 1.2 Pre-training: Masked Language Modeling (MLM)
Standard language modeling (predicting the next word) is impossible for a bidirectional model because the model could "see" the answer in the future context. BERT solves this via **Masking**:
* **The Task:** Randomly mask $15\%$ of input tokens (using the `[MASK]` token) and force the model to predict them.
* **Objective:** Forces the model to learn deep semantic relationships and syntax to "fill in the blanks."

> **Tutor Insight:** Before BERT, we used static embeddings like Word2Vec. The problem? "Bank" always had the same vector regardless of meaning. BERT’s transfer learning approach changed the game because the "starting point" isn't just a vocabulary list; it's a model that understands how words interact in a sentence.

### 1.3 The [CLS] and [SEP] Tokens
* **`[CLS]` (Classification):** A special token always placed at **Position 0**. Its final hidden state ($h_{CLS}$) serves as a summary of the entire sequence for sentence-level tasks.
* **`[SEP]` (Separator):** Used to denote the end of a sentence or to separate two different sentences in tasks like Natural Language Inference (NLI).

### 1.4 Downstream Fine-Tuning
| Task | Approach |
| :--- | :--- |
| **Sentiment Analysis** | Attach a classifier head to the `[CLS]` token output. |
| **NER (Named Entity Recognition)** | Predict a label for *every* individual token output ($h_1, h_2...$). |
| **Q&A (SQuAD)** | Predict the start and end token positions within the text. |
| **Sentence Similarity** | Compare the cosine similarity between two `[CLS]` embeddings. |

> **Tutor Insight:** Think of BERT as a "Context Expert." It is excellent at extracting features and understanding nuance, making it the industry standard for search, classification, and entity extraction. However, it is fundamentally bad at generating long-form text because it wasn't trained to predict the "next" word.


### 1.5 Deep Dive: The [CLS] Token
The `[CLS]` token is a "dummy" token added to the start of every input sequence. It does not represent a real word, but rather acts as a **pooling mechanism** for the entire sentence.

### Why is it at the beginning?
Technically, because the Transformer uses **Self-Attention**, the `[CLS]` token could be placed anywhere (beginning, middle, or end) and it would still "see" every other word in the sentence. However, placing it at **Position 0** offers several advantages:
1.  **Consistency:** It provides a fixed, predictable location for the model to extract a single vector representing the whole sequence, regardless of how long the sentence is.
2.  **Engineering Simplicity:** When writing code (e.g., in PyTorch or TensorFlow), you can always slice the output tensor at index `0` (`output[:, 0, :]`) to get the sentence-level representation.

### How does it relate to Classification?
In a Transformer Encoder, every token in a layer attends to every other token in the previous layer. This means:
* By the time the signal reaches the final layer, the hidden state of the `[CLS]` token ($h_{CLS}$) has "absorbed" information from every other token in the sentence via self-attention.
* **The Math:** For a classification task (like Sentiment Analysis), we take $h_{CLS} \in \mathbb{R}^d$ and pass it through a simple linear layer with weights $W$:

$$\text{Logits} = \text{Softmax}(W \cdot h_{CLS} + b)$$

* The model is trained to compress the "essence" of the entire sentence into this single vector during the pre-training phase (specifically for the **Next Sentence Prediction** task).

> **Tutor Insight:** Think of the `[CLS]` token as the **"Class Representative."** While the other tokens are busy figuring out their own contextual meanings, the `[CLS]` token's only job is to sit in the front of the room, listen to everyone else, and summarize the collective "vibe" of the sentence for the final classifier.

## 2. GPT: Generative Pre-trained Transformer

While BERT focuses on understanding, the GPT family focuses on **Autoregressive Generation**.

```mermaid
graph TD
    subgraph GPT_Architecture [GPT: Decoder-Only / Causal]
        G_In[Input Tokens: The, cat, sat, on] --> G_Dec[GPT Decoder]
        G_Dec --> G_Mask{Causal Masked Attention}
        G_Mask --> G_Pred[Predict Next Token: 'the']
        G_Pred --> G_Loop[Append & Repeat]
    end
```

```mermaid
graph TD
    subgraph GPT_Process [GPT: Autoregressive Decoder-Only]
        direction TB
        Prompt["Input Context (Prompt): 'The cat'"] --> G_Block["GPT Decoder Stack"]
        G_Block --> Mask["Causal Masking (Prevents seeing future)"]
        Mask --> Out1["Output: 'sat'"]
        
        Out1 -- "Append to Sequence" --> Feedback["New Context: 'The cat sat'"]
        Feedback --> G_Block
        G_Block --> Out2["Output: 'on'"]
    end

    subgraph Comparison [Quick Comparison]
        ED[Encoder-Decoder] -- "Used for" --> Trans[Translation]
        DO[Decoder-Only / GPT] -- "Used for" --> Gen[Generation/Chat]
    end
```

### 2.1 Architecture: Decoder-Only
* **Mechanism:** Uses **Causal (Masked) Self-Attention**. 
* **Directionality:** Each token can only attend to its **past** (left context). It is strictly prohibited from seeing the "future" during training.
* **Training Objective:** Predict the next token ($token_t$) given all previous tokens.
    $$P(token_t | token_1, \dots, token_{t-1})$$

### 2.2 Autoregressive Generation Process
1.  **Input:** A prompt (e.g., "The cat").
2.  **Predict:** The model outputs probabilities for the next token; we sample "sat".
3.  **Append:** The new input becomes "The cat sat" and is fed back into the model.
4.  **Repeat:** Continues until an `<End of String>` token is reached.

### 2.3 Scaling Laws
GPT development is driven by the observation that model performance improves predictably as we scale **Parameters**, **Data Size**, and **Compute**.
* **GPT-3 (175B parameters)**: Showed "emergent abilities" like **In-Context Learning**, where the model learns a task just from a few examples in the prompt without any weight updates.

### 2.3 Scaling Laws
GPT development is driven by the observation that model performance improves predictably as we scale **Parameters**, **Data Size**, and **Compute**.
* **GPT-3 (175B parameters)**: Showed "emergent abilities" like **In-Context Learning**, where the model learns a task just from a few examples in the prompt without any weight updates.

### 2.4 From GPT to ChatGPT: The Role of RLHF
While a standard GPT model is an expert at predicting the next word, it doesn't naturally know how to be a "helpful assistant." To bridge this gap, ChatGPT uses **Reinforcement Learning from Human Feedback (RLHF)**.

* **The Intuition:** Imagine the base GPT model is a student who has read the entire internet but has no manners. RLHF is like a "polishing" phase where human tutors rank the model's various answers from "Best" to "Worst."
* **The Goal:** This process teaches the model to prioritize answers that are **Helpful, Honest, and Harmless**, moving it from simply "predicting text" to "following instructions."



> **Tutor Insight:** For your exams, remember that "Pre-training" (the next-token prediction) provides the **knowledge**, while "RLHF" (the reinforcement learning) provides the **behavior and safety**. This is why ChatGPT feels much more conversational than the raw GPT-3 model.

## 3. Comparison: BERT vs. GPT

| Feature | BERT | GPT |
| :--- | :--- | :--- |
| **Architecture** | Encoder-Only | Decoder-Only |
| **Context** | Bidirectional (Left + Right) | Causal (Left Only) |
| **Goal** | Natural Language Understanding (NLU) | Natural Language Generation (NLG) |
| **Pre-training** | Masked Language Modeling (MLM) | Autoregressive (Next Token Prediction) |
| **Best For** | Classification, NER, Sentiment | Chatbots, Summarization, Coding |



---

## 2. GPT: Generative Pre-trained Transformer

Unlike the original Transformer (which had both an Encoder and a Decoder), GPT is a **Decoder-only** architecture. It does not receive input from an external encoder; instead, it treats the initial user prompt as the starting "context."

### 2.1 Architecture: Decoder-Only
* **Mechanism:** Uses **Causal (Masked) Self-Attention**. 
* **No Cross-Attention:** Since there is no encoder, the "Cross-Attention" layers found in the original Transformer are removed. Every layer in GPT is a self-attention layer.
* **Directionality:** Each token can only attend to its **past** (left context). It is strictly prohibited from seeing the "future" during training.
* **Training Objective:** Predict the next token ($token_t$) given all previous tokens.
    $$P(token_t | token_1, \dots, token_{t-1})$$



### 2.2 Autoregressive Generation Process
GPT generates text one step at a time, where the output of step $n$ becomes part of the input for step $n+1$.

1.  **Input (The Prompt):** "The cat" (Tokens $x_1, x_2$)
2.  **Predict:** The model outputs a distribution; we sample "sat" ($x_3$).
3.  **Feedback Loop:** The new input sequence is now ["The", "cat", "sat"].
4.  **Repeat:** The model now predicts $x_4$ based on $x_1, x_2, x_3$.

### 2.3 Why "Decoder-Only"?
By stripping away the encoder, GPT is optimized for **unconstrained generation**. While BERT is great at "filling in the blanks" (understanding), GPT is optimized for "continuing the thought" (generation).

> **Tutor Insight:** If you see a diagram with two towers connected in the middle, that's an **Encoder-Decoder** (like T5 or the original Transformer for translation). If you see a single tower that only looks backward, that's a **Decoder-only** (GPT). The "context" isn't coming from another model; it's just the history of the conversation so far.

### 2.4 Causal Masking: Preventing "Cheating"
To train GPT effectively, we use a **Triangular Mask** in the self-attention calculation. This ensures that when the model is learning to predict the 3rd word, it physically cannot see the 4th, 5th, or 6th words in the training data.

| Token | Can See |
| :--- | :--- |
| **The** | [The] |
| **cat** | [The, cat] |
| **sat** | [The, cat, sat] |

### 2.5 From GPT to ChatGPT: The Role of RLHF
While a standard GPT model is an expert at predicting the next word, it doesn't naturally know how to be a "helpful assistant." To bridge this gap, ChatGPT uses **Reinforcement Learning from Human Feedback (RLHF)**.

* **The Intuition:** Imagine the base GPT model is a student who has read the entire internet but has no manners. RLHF is like a "polishing" phase where human tutors rank the model's various answers from "Best" to "Worst."
* **The Goal:** This process teaches the model to prioritize answers that are **Helpful, Honest, and Harmless**, moving it from simply "predicting text" to "following instructions."

```mermaid
graph LR
    Base[Base GPT Model] -- "Trained on: 'The Internet'" --> Knowledge["Result: Knowledgeable but Unpredictable"]
    Knowledge -- "Human Trainers Rank Outputs" --> RLHF{RLHF Process}
    RLHF -- "Learns Human Preferences" --> Assistant["Result: ChatGPT (Instruction Follower)"]

    style Base fill:#f9f,stroke:#333
    style Assistant fill:#bbf,stroke:#333
```

> **Tutor Insight:** For your exams, remember that "Pre-training" (the next-token prediction) provides the **knowledge**, while "RLHF" (the reinforcement learning) provides the **behavior and safety**. This is why ChatGPT feels much more conversational than the raw GPT-3 model.
