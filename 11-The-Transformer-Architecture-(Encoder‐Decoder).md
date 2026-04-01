# The Transformer Architecture (Encoder-Decoder)

The Transformer model, introduced in "Attention is All You Need" (2017), replaces recurrence with **Attention**, allowing the model to process entire sequences simultaneously. This architecture is the backbone of modern LLMs like GPT and BERT.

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