# Module: Introduction to Recurrent Neural Networks (RNNs)

## 1. Understanding Sequential Data
Unlike standard tabular data, **sequential data** relies on the order of elements to convey meaning. 

* **Text:** Words depend on previous context. *"I love machine learning"* is meaningful; *"learning machine love I"* is gibberish.
* **Time Series:** Stock prices, weather, and sensor readings. The current value is a function of historical data.
* **Speech:** Audio waveforms where meaning emerges from the sequence of sounds over time.

## 2. Limitations of Feedforward Networks
Traditional Fully Connected (FC) or Feedforward networks struggle with sequences for two primary reasons:

| Problem | Description |
| :--- | :--- |
| **Fixed Input Size** | FC networks require a specific number of inputs. They can't natively handle a 5-word sentence and a 50-word sentence using the same architecture. |
| **Lack of Memory** | Inputs are processed independently. The network "forgets" the first word by the time it reaches the third, losing all contextual flow. |

## 3. The RNN Solution: Persistent State
The core innovation of an RNN is the **Hidden State ($h_t$)**. This acts as the network's memory, carrying information from one time step to the next.

> **Key Idea:** The output at time $t$ is influenced not just by the current input, but by everything the network has "learned" from the past.

### Unrolling Through Time
While we often see RNNs drawn as a single cell with a loop, it is easier to visualize them **unrolled**. In this view, we see the same RNN cell applied at each time step, passing the hidden state forward like a baton in a relay race.
* **Crucial Note:** The **weights are shared** across every time step. We aren't learning new weights for every word; we are applying the same logic repeatedly.

## 4. RNN Cell Computation
For every timestep $t$, the cell performs two main calculations:

### The Hidden State (Memory update)
$$h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b_h)$$

### The Output
$$y_t = W_{hy} h_t + b_y$$

**Variable Definitions:**
* $x_t$: Input at the current time.
* $h_{t-1}$: Hidden state from the previous time step.
* $W_{hh}, W_{xh}, W_{hy}$: Weight matrices (Shared across all $t$).
* $\tanh$: Activation function used to regulate the flow of information (squashing values between -1 and 1).

```mermaid
graph LR
    %% This defines the first cell
    subgraph Cell_t_minus_1 [Time Step t-1]
    xt1((x_t-1)) --> RNN1[RNN Cell]
    ht2[h_t-2] --> RNN1
    RNN1 --> yt1((y_t-1))
    end

    %% This connects the first cell to the second via the hidden state
    RNN1 -- "h_t-1 (Memory)" --> RNN2

    %% This defines the second cell
    subgraph Cell_t [Time Step t]
    xt((x_t)) --> RNN2[RNN Cell]
    RNN2 --> yt((y_t))
    RNN2 --> ht[h_t]
    end

    %% Adding some color to make it look like your slides
    style RNN1 fill:#ffcc99,stroke:#333,stroke-width:2px
    style RNN2 fill:#ffcc99,stroke:#333,stroke-width:2px
```

## 5. Types of RNN Architectures
RNNs are flexible and can be configured based on the task:

1.  **Many-to-One:** Multiple inputs, one final output (e.g., **Sentiment Analysis**—reading a whole review to give one star rating).
2.  **Many-to-Many:** Multiple inputs, multiple outputs (e.g., **POS Tagging**—labeling every word in a sentence as a noun, verb, etc.).
3.  **Encoder-Decoder:** Sequence in, sequence out (e.g., **Machine Translation**—reading a full English sentence then generating a full French sentence).

