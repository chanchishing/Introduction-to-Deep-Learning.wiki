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

So the convolution output for this patch is Total Sum of:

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

After the convolution operation produces a raw feature map, an activation function such as ReLU is usually applied element-wise to introduce nonlinearity. This activated feature map is then passed to the next layer.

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

A **Higher stride produces a smaller output**, a higher stride is a form of downsampling.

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

- To find **Output Height**: Plug in `Input Height`.
- To find **Output Width**: Plug in `Input Width`.

**Example:**  
If your input is **5×5** pixels, and the math tells you the output length is **3**, then your full output feature map is **3×3** (3 rows × 3 columns).

### 2. Derivation (for a single dimension)

Think of the sliding filter as walking along a path. Here is how the parts correspond to the movement:

#### A. Available Distance (`Input + 2×Padding - Filter`)
Before the filter can slide, we must determine how much room it has.
- **Start with** the Input size.
- **Add Padding** (extends the space on both sides: left+right or top+bottom).
- **Subtract Filter Size** because the filter occupies space; you cannot place it such that it hangs off the edge.

This gives you the **total distance available for movement**.

#### B. Number of Steps (`÷ Stride`)
Now, divide that available distance by the **Stride** (how many pixels you jump at a time).
- If **Stride = 1**, you take many small steps (fine-grained).
- If **Stride = 2**, you skip pixels (coarse-grained/downsampling).
- We use **Floor brackets** ($\lfloor \dots \rfloor$) because partial steps at the end don't count as valid output positions.

#### C. The Starting Position (`+ 1`)
Finally, add **1** to the count.
- Because having **0 steps** still means you occupy **1 position** (the starting spot).
- In math terms: **Total Positions = Total Steps + 1**.


## 7. Multiple Filters Produce Multiple Feature Maps

A CNN usually uses **many filters**, not just one.

- each filter produces **one feature map**
- if we use **K filters**, we get **K output feature maps**
- these are stacked together along the depth dimension

So:

> **Number of filters = output depth**

For example:
- input: **8 × 8 × 3**
- use **4 filters**
- output depth becomes **4**

Each filter learns a different type of feature.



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

A CNN usually uses **many filters**, not just one.

- each filter produces **one feature map**
- if we use **K filters**, we get **K output feature maps**
- these are stacked together along the depth dimension

So:

> **Number of filters = output depth**

For example:
- input: **8 × 8 × 3**
- use **4 filters**
- output depth becomes **4**

For multi-channel inputs (e.g., RGB images), each filter spans the full input depth.  
For example, if the input is **8 × 8 × 3**, then a **3 × 3** filter is actually **3 × 3 × 3**.

Each filter learns a different type of feature.