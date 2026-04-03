# Modern Transformer Variants: BERT & GPT

This module explores the two primary branches of the Transformer evolution: **Encoder-only** architectures (optimized for understanding) and **Decoder-only** architectures (optimized for generation).

---

## 1. BERT: Bidirectional Encoder Representations from Transformers

BERT marks a shift toward **Transfer Learning** in NLP. Instead of training a model from scratch for every task, we pre-train a **Encoder-only** model, BERT, on a massive corpus and "fine-tune" it. For different specific downstream applications BERT serves as the starting point of further training using Transfer Learning.

### 1.1 Architecture: Encoder-Only
* **Structure:** Composed of 12 (Base) to 24 (Large) layers of Transformer Encoders.
* **Key Mechanism:** **Bidirectional Self-Attention**. Unlike traditional models that read text left-to-right, BERT looks at the entire sequence simultaneously.
* **Output:** Generates **Contextualized Embeddings** ($h_0, h_1, ... h_n$) where the representation of a word (e.g., "bank") changes based on its surrounding context ("river bank" vs. "bank account").

---

## 1. BERT: Bidirectional Encoder Representations from Transformers

BERT marks a pivotal shift toward **Transfer Learning** in NLP. Instead of training a specialized model from scratch for every new task, we pre-train an **Encoder-only** architecture on a massive, unlabeled corpus to learn general linguistic patterns. 

For different specific downstream applications, this pre-trained BERT model serves as a high-quality "starting point." Through **Fine-Tuning**, we add a small task-specific layer on top and train the entire stack on a much smaller, labeled dataset. This allows the model to leverage its existing "knowledge" of language to excel at specific tasks with far less data.

### 1.1 Architecture: Encoder-Only
* **Structure:** Composed of 12 (Base) to 24 (Large) layers of Transformer Encoders.
* **Key Mechanism:** **Bidirectional Self-Attention**. Unlike traditional models that read text left-to-right, BERT looks at the entire sequence simultaneously.
* **Output:** Generates **Contextualized Embeddings** ($h_0, h_1, \dots, h_n$) where the representation of a word (e.g., "bank") changes based on its surrounding context ("river bank" vs. "bank account").

### 1.2 Pre-training: Masked Language Modeling (MLM)
Standard language modeling (predicting the next word) is impossible for a bidirectional model because the model could "see" the answer in the future context. BERT solves this via **Masking**:
* **The Task:** Randomly mask $15\%$ of input tokens (using the `[MASK]` token) and force the model to predict them.
* **Objective:** Forces the model to learn deep semantic relationships and syntax to "fill in the blanks."



> **Tutor Insight:** Before BERT, we used static embeddings like Word2Vec. The problem? "Bank" always had the same vector regardless of meaning. BERT’s transfer learning approach changed the game because the "starting point" isn't just a vocabulary list; it's a model that understands how words interact in a sentence.

### 1.2 Pre-training: Masked Language Modeling (MLM)
Standard language modeling (predicting the next word) is impossible for a bidirectional model because the model could "see" the answer in the future context. BERT solves this via **Masking**:
* **The Task:** Randomly mask $15\%$ of input tokens (using the `[MASK]` token) and force the model to predict them.
* **Objective:** Forces the model to learn deep semantic relationships and syntax to "fill in the blanks."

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

---

## 2. GPT: Generative Pre-trained Transformer

While BERT focuses on understanding, the GPT family focuses on **Autoregressive Generation**.

### 2.1 Architecture: Decoder-Only
* **Mechanism:** Uses **Causal (Masked) Self-Attention**. 
* **Directionality:** Each token can only attend to its **past** (left context). It is strictly prohibited from seeing the "future" during training.
* **Training Objective:** Predict the next token given all previous tokens.
    $$P(token_t | token_1, \dots, token_{t-1})$$

### 2.2 Autoregressive Generation Process
1.  **Input:** A prompt (e.g., "The cat").
2.  **Predict:** The model outputs a probability distribution for the next token; we sample "sat".
3.  **Append:** The new input becomes "The cat sat".
4.  **Repeat:** This continues until an `<End of String>` token is generated.

### 2.3 Scaling Laws & The GPT Family
A core finding of the GPT project is that model performance (measured by Loss) improves predictably as we scale three factors: **Parameters**, **Data Size**, and **Compute**.

| Model | Year | Parameters | Notable Feature |
| :--- | :--- | :--- | :--- |
| **GPT-1** | 2018 | 117M | Proved generative pre-training works. |
| **GPT-2** | 2019 | 1.5B | Zero-shot capabilities emerged. |
| **GPT-3** | 2020 | 175B | **Emergent abilities**: In-context learning (few-shot). |
| **ChatGPT** | 2022 | ~GPT-3.5 | Added **RLHF** (Reinforcement Learning from Human Feedback). |
| **GPT-4** | 2023 | ~1T? | Multimodal and massive reasoning jump. |

> **Deep Dive:** Why the "Masked" Attention in GPT? If we didn't mask the future tokens in the self-attention matrix, the model would simply "cheat" by looking at the word it is supposed to predict. The causal mask ensures the model actually learns the underlying patterns of language.

---

## 3. Comparison: BERT vs. GPT

| Feature | BERT | GPT |
| :--- | :--- | :--- |
| **Architecture** | Encoder-Only | Decoder-Only |
| **Context** | Bidirectional (Left + Right) | Causal (Left Only) |
| **Goal** | Natural Language Understanding (NLU) | Natural Language Generation (NLG) |
| **Pre-training** | Masked Language Modeling (MLM) | Autoregressive (Next Token Prediction) |
| **Best For** | Classification, NER, Sentiment | Chatbots, Summarization, Coding |