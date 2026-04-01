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