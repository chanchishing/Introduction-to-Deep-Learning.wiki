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

The spatial output size of a convolution layer is:

$$
\text{Output} = \left\lfloor \frac{\text{Input} + 2 \times \text{Padding} - \text{Filter Size}}{\text{Stride}} \right\rfloor + 1
$$

This formula tells us how large the output feature map will be.

### Example 1: No Padding
- input = 32
- filter = 3
- stride = 1
- padding = 0

$$
\text{Output} = \frac{32 + 0 - 3}{1} + 1 = 30
$$

### Example 2: Same Padding
- input = 32
- filter = 3
- stride = 1
- padding = 1

$$
\text{Output} = \frac{32 + 2 - 3}{1} + 1 = 32
$$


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


## Key Takeaways

CNN operations are based on these main ideas:

- **Convolution:** multiply local patch and filter, then sum
- **Sliding filter:** repeat the same filter across the whole image
- **Feature detection:** different filters detect different patterns
- **Stride:** controls how far the filter moves
- **Padding:** controls border handling and output size
- **Multiple filters:** produce multiple feature maps

These operations allow CNNs to efficiently learn spatial patterns in images.