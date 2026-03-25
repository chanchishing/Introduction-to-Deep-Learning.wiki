## 1. Convolution Operation

The basic convolution operation works by placing a small **filter (kernel)** over a local region of the input image.

At each position:

1. Multiply each input value by the corresponding filter value
2. Sum all the results
3. Store the sum as one value in the output

Convolution is:

> **element-wise multiply, then sum**

A single filter applied to one local patch produces **one output value**.

### Example

Imagine we are looking at a **3×3 patch** of an image, and we apply a **3×3 filter**.

**Image Patch:**

<table>
  <tr>
    <td align="center">1</td>
    <td align="center">2</td>
    <td align="center">0</td>
  </tr>
  <tr>
    <td align="center">0</td>
    <td align="center">1</td>
    <td align="center">3</td>
  </tr>
  <tr>
    <td align="center">2</td>
    <td align="center">3</td>
    <td align="center">1</td>
  </tr>
</table>

**Filter:**

<table>
  <tr>
    <td align="center">1</td>
    <td align="center">0</td>
    <td align="center">-1</td>
  </tr>
  <tr>
    <td align="center">1</td>
    <td align="center">0</td>
    <td align="center">-1</td>
  </tr>
  <tr>
    <td align="center">1</td>
    <td align="center">0</td>
    <td align="center">-1</td>
  </tr>
</table>

**Calculation (Element-wise multiply, then sum):**

- Top row: $(1×1) + (2×0) + (0×-1) = 1 + 0 + 0$
- Middle row: $(0×1) + (1×0) + (3×-1) = 0 + 0 - 3$
- Bottom row: $(2×1) + (3×0) + (1×-1) = 2 + 0 - 1$

So the convolution output for this patch is the total sum:

$$
(1 + 0 + 0) + (0 + 0 - 3) + (2 + 0 - 1) = -1
$$

## 2. Sliding the Filter

The filter does not stay in one place.  
It **slides across the image** from left to right and top to bottom.

At every location, the same computation is repeated:
- take the local patch
- apply the filter
- compute one number

All of these output values together form a **feature map**:
- one patch → one output value
- sliding across the image → full output feature map

After convolution produces a raw feature map, a nonlinear activation function such as ReLU is typically applied element-wise. The resulting activated feature map is then passed to the next layer.

## 3. Filters Detect Features

Different filters detect different visual patterns, such as:

- **Vertical edge detectors**
- **Horizontal edge detectors**
- **Averaging filters (blurring)**

This implies that CNN filters can learn to identify informative visual features, including:
- edges
- corners
- textures
- shapes

Each filter tends to specialize in responding to a particular type of pattern present in the input.

In traditional image processing, filters such as horizontal edge detectors or vertical edge detectors are usually **manually designed** and remain **fixed** during computation.

In contrast, in a CNN, the filter weights are typically **initialized randomly** and are then **learned automatically from data** during training through **backpropagation** and **gradient-based optimization**.

As training progresses, the network adjusts these filter weights so that they become effective feature detectors for the target task.

In general:
- **earlier convolutional layers** tend to learn low-level features such as edges, lines, and color contrasts
- **deeper convolutional layers** tend to learn higher-level and more abstract features such as textures, object parts, and complex shapes

## 4. Stride

**Stride** means how many pixels the filter moves each step.

### Stride = 1
- move one pixel at a time
- more overlap between neighboring patches
- more computation
- larger output

### Stride = 2
- move two pixels at a time
- less overlap
- less computation
- smaller output

A **higher stride produces a smaller output**, so increasing the stride is a form of downsampling.

## 5. Padding

Without padding, the output becomes smaller than the input because the filter cannot fully cover the border pixels.

### Valid Padding
- no padding added
- output is smaller than input

Example:
- input: **5 × 5**
- filter: **3 × 3**
- output: **3 × 3**

### Same Padding
- add zeros around the border before convolution
- output size is preserved (for stride 1)

Example:
- input: **5 × 5**
- filter: **3 × 3**
- output: **5 × 5**

So padding helps preserve border information and control output size.

## 6. Output Size Formula

$$
\text{Output Size} = \left\lfloor \frac{\text{Input} + 2 \times \text{Padding} - \text{Filter Size}}{\text{Stride}} \right\rfloor + 1
$$

### 1. Apply Separately to Height and Width
A CNN processes images in a **2D grid**. The filter slides both horizontally (Left → Right) and vertically (Top → Bottom).

The formula above is used **independently** for both dimensions:

- To find **Output Height**: plug in `Input Height`
- To find **Output Width**: plug in `Input Width`

**Example:**  
If your input is **5×5** pixels, and the math tells you the output length is **3**, then your full output feature map is **3×3** (3 rows × 3 columns).

### 2. Derivation (for a single dimension)

Think of the sliding filter as walking along a path. Here is how the parts correspond to the movement:

#### A. Available Distance (`Input + 2×Padding - Filter`)
Before the filter can slide, we must determine how much room it has.
- **Start with** the input size
- **Add Padding** (extends the space on both sides: left+right or top+bottom)
- **Subtract Filter Size** because the filter occupies space; you cannot place it such that it hangs off the edge

This gives you the **total distance available for movement**.

#### B. Number of Steps (`÷ Stride`)
Now, divide that available distance by the **Stride** (how many pixels you jump at a time).
- If **Stride = 1**, you take many small steps
- If **Stride = 2**, you skip pixels
- We use **floor brackets** ($\lfloor \dots \rfloor$) because partial steps at the end do not count as valid output positions

#### C. The Starting Position (`+ 1`)
Finally, add **1** to the count.
- Because taking **0 steps** still means the filter can be placed at **1 valid starting position**
- In math terms: **Total Positions = Total Steps + 1**

## 7. Multiple Filters Produce Multiple Feature Maps

A convolutional layer usually uses **multiple filters**, not just one.

Each filter is applied across the input, and **each filter produces one feature map**.  
Therefore, if a layer uses **K filters**, the output will contain **K feature maps** stacked along the channel dimension.

> **Number of filters = output depth (number of output channels)**

### Filter Shape and Input Channels

In a filter of shape **height × width × depth**, the third dimension is the **depth** (or **channel dimension**) of the filter, and it must match the number of channels in the input.

For example, if the input is an RGB image of shape:

$$
8 \times 8 \times 3
$$

then a single **3 × 3** filter is actually:

$$
3 \times 3 \times 3
$$

This is considered **one single filter**, not three separate filters.  
The three channel slices correspond to the three input channels (e.g., Red, Green, Blue), and their contributions are summed together to produce **one output value** at each spatial location.

### Example: Multiple Filters

Suppose the input has shape:

$$
8 \times 8 \times 3
$$

and the convolutional layer uses **4 filters**, each of size:

$$
3 \times 3 \times 3
$$

Then:
- each filter spans the full input depth of **3**
- each filter produces **one feature map**
- using **4 filters** produces **4 output feature maps**

So the output depth becomes:

$$
4
$$

and the output shape is approximately:

$$
H_{out} \times W_{out} \times 4
$$

where $H_{out}$ and $W_{out}$ depend on the filter size, stride, and padding.

### Relationship Between Consecutive Layers

In a CNN, the **output depth** of one layer becomes the **input depth** of the next layer.  
Therefore, the depth of each filter in the next layer must match the number of output channels produced by the previous layer.

For example:
- if one layer outputs **32** feature maps
- then the next layer receives input depth **32**
- so each filter in the next layer must have depth **32**

### Important Terminology Note

The term **depth** can be confusing in CNNs because it may refer to two different things:

1. **Filter depth**: the number of input channels that a filter spans
2. **Output depth**: the number of output feature maps produced by a layer

### Design Choice vs Structural Constraint

The **number of filters** in a convolutional layer is chosen by the CNN designer.  
It is an architectural hyperparameter and is often selected based on prior knowledge, common design patterns, or empirical experimentation.

In contrast, the **depth of each filter is not chosen independently**.  
It is constrained by the input to that layer and must match the number of input channels, which is usually the output depth of the previous layer.

## 8. Pooling

Pooling is a downsampling operation commonly used in CNNs to reduce the **spatial dimensions** (height and width) of feature maps.

### Why Use Pooling?

Without pooling, convolution layers may preserve the spatial size of the input (for example, when using same padding and stride 1).  Pooling is a common way to reduce spatial dimensions. Although convolution can also reduce spatial size when using larger strides or no padding, pooling is often used as an explicit downsampling operation.  For example,

$$
224 \times 224 \rightarrow 112 \times 112 \rightarrow 56 \times 56 \rightarrow 28 \times 28 \rightarrow 14 \times 14 \rightarrow 7 \times 7
$$

In standard pooling operations, pooling is applied independently to each feature map. Therefore, pooling reduces the spatial dimensions (height and width) but preserves the depth (number of channels).

### Benefits of Pooling

Pooling provides several advantages:

- reduces the spatial size of feature maps
- reduces computation in later layers
- reduces the number of parameters in later layers
- increases the effective receptive field of later neurons
- provides some robustness to small translations in the input


### 8.1 Max Pooling

**Max pooling** divides the feature map into small regions and outputs the **maximum value** from each region.

For example, using a **2 × 2** pooling window with **stride = 2**:

**Input**

<table>
  <tr><td align="center">1</td><td align="center">3</td><td align="center">2</td><td align="center">4</td></tr>
  <tr><td align="center">5</td><td align="center">6</td><td align="center">1</td><td align="center">2</td></tr>
  <tr><td align="center">3</td><td align="center">2</td><td align="center">7</td><td align="center">8</td></tr>
  <tr><td align="center">1</td><td align="center">0</td><td align="center">3</td><td align="center">4</td></tr>
</table>

The **2 × 2** pooling regions are:

- top-left block:
<table>
  <tr><td align="center">1</td><td align="center">3</td></tr>
  <tr><td align="center">5</td><td align="center">6</td></tr>
</table>

- top-right block:
<table>
  <tr><td align="center">2</td><td align="center">4</td></tr>
  <tr><td align="center">1</td><td align="center">2</td></tr>
</table>

- bottom-left block:
<table>
  <tr><td align="center">3</td><td align="center">2</td></tr>
  <tr><td align="center">1</td><td align="center">0</td></tr>
</table>

- bottom-right block:
<table>
  <tr><td align="center">7</td><td align="center">8</td></tr>
  <tr><td align="center">3</td><td align="center">4</td></tr>
</table>

Take the maximum from each block:

- top-left block: `max(1, 3, 5, 6) = 6`
- top-right block: `max(2, 4, 1, 2) = 4`
- bottom-left block: `max(3, 2, 1, 0) = 3`
- bottom-right block: `max(7, 8, 3, 4) = 8`

**Output after Max Pooling**

<table>
  <tr><td align="center">6</td><td align="center">4</td></tr>
  <tr><td align="center">3</td><td align="center">8</td></tr>
</table>

Max pooling keeps the strongest activation in each region.

### 8.2 Average Pooling

**Average pooling** divides the feature map into small regions and outputs the **average value** from each region.

Using the same **2 × 2** pooling window with **stride = 2** on the same input example of Max Pooling:

We take the average from each **2 × 2** block:

- top-left block: `(1 + 3 + 5 + 6) / 4 = 3.75`
- top-right block: `(2 + 4 + 1 + 2) / 4 = 2.25`
- bottom-left block: `(3 + 2 + 1 + 0) / 4 = 1.5`
- bottom-right block: `(7 + 8 + 3 + 4) / 4 = 5.5`

**Output after Average Pooling**

<table>
  <tr><td align="center">3.75</td><td align="center">2.25</td></tr>
  <tr><td align="center">1.5</td><td align="center">5.5</td></tr>
</table>

Average pooling keeps the average response in each region instead of the strongest one.

### 8.3 Translation Invariance

One important benefit of pooling, especially **max pooling**, is that it provides some robustness to **small shifts** in the input.

If a strong feature moves slightly within the same pooling window, the pooled output may remain unchanged.

For example:
- if a high activation value appears at one position inside a pooling region
- and then shifts by 1 pixel but still stays inside that same region
- max pooling may still output the same maximum value

This gives the network a degree of **translation invariance** (more precisely, robustness to small translations).

- Common Pooling Settings

Typical pooling settings in CNNs are:

- **Pool size:** `2 × 2`
- **Stride:** `2`
- **Type:** `Max pooling`

### 8.4 Global Average Pooling

**Global Average Pooling (GAP)** is a special form of average pooling where the pooling window covers the **entire spatial dimension** of each feature map.

For example:

$$
7 \times 7 \times 512 \rightarrow 1 \times 1 \times 512
$$

This means:
- each of the **512 feature maps** is reduced to a single average value
- the final output contains **512 numbers**

Global Average Pooling is often used near the end of a CNN, before the final classification layer.

### Why use Global Average Pooling?
- greatly reduces the number of parameters
- avoids flattening a large feature map into a huge vector
- commonly used before the final dense / softmax classification layer

## 9. Typical CNN Architecture Pattern

A CNN is typically divided into two distinct stages:

1.  **Feature Extraction**
2.  **Classification**

The data flows sequentially:
`Input Image` → `Feature Extraction` → `Flatten` → `Classification`

### Feature Extraction

This stage consists of repeated blocks of operations. A standard block usually follows the pattern: **Conv + ReLU + Pool**.

**Operations within a block:**

| Layer | Operation | Effect |
| :--- | :--- | :--- |
| **Conv** | Apply filters | Detect features |
| **ReLU** | Non-linearity | Enable complex patterns |
| **Pool** | Downsample | Reduce size, add invariance |

**Changes to the data shape:**
As the signal passes through multiple Conv + Pool blocks, a specific structural pattern emerges:
- **Spatial dimensions decrease:** Height and width are **halved** (roughly) at each block.
- **Number of filters increases:** The depth is **doubled** (roughly) at each block.
- **Feature Abstraction:** The network builds **more abstract features** as it goes deeper.

### Transition: Flattening

After the feature extraction stage, a **Flatten** layer is used. This converts the multi-dimensional feature maps (3D) into a single long vector (1D) to serve as input for the next stage.

**How Flattening works:**
The layer "unrolls" the 3D volume. The feature maps (channels) are **stacked** end-to-end to form a single continuous list of numbers.

> **Note:** The exact order—whether it goes row-by-row then channel-by-channel, or pixel-by-pixel across channels—depends on the specific code framework, but conceptually, **all values are retained**.

**Formula (Vector Length):**
Although the values are strictly rearranged (stacked), the total length of the resulting 1D vector is the product of the dimensions:

$$
\text{Vector Length} = \text{Height} \times \text{Width} \times \text{Depth}
$$

**Example:**
If the final feature maps have shape **4 × 4** and there are **512 filters** (depth):
- The 3D Input is: $4 \times 4 \times 512$
- The 1D Output vector length is: $8,192$ (derived from $4 \times 4 \times 512$)

This long vector of 8,192 values is then passed to the classification stage.

### Classification

The final stage is responsible for assigning the input to a class. It uses **Dense** (Fully Connected) layers.

- **Dense + ReLU:** Further processing of the flattened features.
- **Dense (Softmax):** The final layer that outputs the classification probabilities.