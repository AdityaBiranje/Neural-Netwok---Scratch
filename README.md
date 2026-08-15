# Neural Network From Scratch Using NumPy

> A fully connected neural network implemented from first principles using **Python and NumPy**, without TensorFlow, PyTorch, Keras, or other deep-learning frameworks.

## 📌 Overview

This project implements a **feed-forward neural network from scratch** using only Python and NumPy.

The primary objective was not simply to train a classifier, but to understand what actually happens inside a neural network during:

* Data preprocessing
* Forward propagation
* Activation functions
* Softmax classification
* Loss computation
* Backpropagation
* Gradient calculation
* Parameter updates
* Prediction
* Accuracy evaluation

Instead of relying on high-level APIs such as:

```python
model.fit(X, y)
```

the complete learning process is explicitly implemented using **matrix operations and mathematical equations**.

This project was developed as a hands-on exploration of the mathematical and computational foundations behind neural networks.

---

## 🎯 Project Objective

The objective of this project is to answer a fundamental question:

> **What is actually happening inside a neural network when it learns?**

Modern frameworks hide most of the underlying mathematics behind abstractions such as layers, optimizers, automatic differentiation, and loss functions.

In this implementation, those operations are explicitly constructed using NumPy.

The project therefore focuses on understanding the relationship between:

$$
\text{Input}
\rightarrow
\text{Linear Transformation}
\rightarrow
\text{Activation}
\rightarrow
\text{Linear Transformation}
\rightarrow
\text{Softmax}
\rightarrow
\text{Prediction}
$$

and how the prediction error propagates backward to update the network's parameters.

---

# 🧠 Neural Network Architecture

The implemented model follows a simple fully connected architecture:

```text
Input Image
     │
     ▼
Flattened Pixel Values
     │
     ▼
Fully Connected Layer
     │
     ▼
ReLU Activation
     │
     ▼
Fully Connected Output Layer
     │
     ▼
Softmax
     │
     ▼
Class Probabilities
     │
     ▼
Predicted Class
```

For an MNIST-style handwritten digit classification problem:

```text
Input Layer
784 neurons
   │
   ▼
Hidden Layer
n neurons
   │
   ▼
Output Layer
10 neurons
   │
   ▼
Softmax
```

where:

* 784 = 28 × 28 image pixels
* 10 = digit classes `0–9`
* `n` = number of hidden neurons used in the implementation

---

# 📊 Dataset Representation

The dataset consists of handwritten digit images.

Each image contains:

$$
28 \times 28 = 784
$$

pixel values.

The original pixel values lie approximately in the range:

$$
0 \leq x \leq 255
$$

Therefore, the input data is normalized:

$$
X_{normalized} = \frac{X}{255}
$$

This transforms the input range from:

$$
[0,255]
$$

to:

$$
[0,1]
$$

### Why normalization?

Neural networks generally train more effectively when input features have comparable and relatively small numerical ranges.

For example:

```text
Original:

0
128
255

After normalization:

0
0.502
1
```

This also helps keep the values flowing through the network at manageable magnitudes.

---

# 🔄 Data Orientation

One important implementation decision is the orientation of the training matrix.

Instead of representing the data as:

```text
(number of examples, number of features)
```

the implementation uses:

```text
(number of features, number of examples)
```

For MNIST:

$$
X \in \mathbb{R}^{784 \times m}
$$

where:

* 784 = number of input features
* $m$ = number of training examples

For example:

```python
_, m_train = x_train.shape
```

extracts the number of training examples.

If:

```python
x_train.shape = (784, 60000)
```

then:

```text
m_train = 60000
```

This orientation makes the forward propagation equations naturally expressible using matrix multiplication.

---

# 🧮 Mathematical Foundation

## 1. Linear Transformation

Each neural network layer first performs a linear transformation:

$$
Z = WX + b
$$

where:

* $X$ = input matrix
* $W$ = weight matrix
* $b$ = bias vector
* $Z$ = pre-activation value

For the first layer:

$$
Z_1 = W_1X + b_1
$$

The result is then passed through an activation function.

---

# ⚡ 2. ReLU Activation

The hidden layer uses the **Rectified Linear Unit (ReLU)** activation function.

$$
ReLU(z) = \max(0,z)
$$

Therefore:

$$
A_1 = ReLU(Z_1)
$$

Example:

```text
z = [-3, -1, 0, 2, 5]

ReLU(z)

= [0, 0, 0, 2, 5]
```

### Why ReLU?

Without nonlinear activation functions, stacking multiple linear layers would still result in a linear transformation.

For example:

$$
W_2(W_1X)
$$

can be represented as another linear transformation.

Therefore, simply stacking linear layers would not give the network the ability to learn complex nonlinear decision boundaries.

ReLU introduces the required non-linearity.

---

# 📤 3. Output Layer

The second layer performs another linear transformation:

$$
Z_2 = W_2A_1 + b_2
$$

The output contains raw scores, often called **logits**.

For a 10-class classification problem:

$$
Z_2 \in \mathbb{R}^{10 \times m}
$$

Each column corresponds to one input example, while each row corresponds to one class.

---

# 🎯 4. Softmax Activation

The output layer uses Softmax to convert logits into probabilities.

For class $i$:

$$
Softmax(z_i)
============

\frac{e^{z_i}}
{\sum_{j=1}^{K} e^{z_j}}
$$

where $K$ is the number of classes.

In NumPy, the basic implementation is:

```python
a2 = np.exp(z) / np.sum(np.exp(z))
```

The resulting values satisfy:

$$
0 \leq P(y=i|x) \leq 1
$$

and:

$$
\sum_{i=1}^{K} P(y=i|x)=1
$$

Therefore, the output can be interpreted as a probability distribution over the possible classes.

### Example

Suppose the network produces:

```text
Class 0 → 0.02
Class 1 → 0.05
Class 2 → 0.87
Class 3 → 0.01
...
```

The model predicts:

```text
Class 2
```

because it has the highest probability.

---

# 🔢 Prediction

The predicted class is obtained using `argmax`.

Conceptually:

$$
\hat{y} = \arg\max_i P(y=i|x)
$$

The implementation:

```python
def get_pred(a2):
    return np.argmax(a2, 0)
```

finds the class with the maximum probability for every example.

The `axis=0` argument is important because each **column represents one training example**.

Therefore:

```text
a2.shape = (10, m)
```

and:

```python
np.argmax(a2, axis=0)
```

returns:

```text
[m predicted classes]
```

---

# 📉 Loss Function

For multi-class classification, the natural loss function is **cross-entropy loss**.

For one example:

$$
L = -\sum_{i=1}^{K} y_i\log(\hat{y}_i)
$$

where:

* $y_i$ = true one-hot encoded label
* $\hat{y}_i$ = predicted probability
* $K$ = number of classes

For $m$ examples:

$$
J =
-\frac{1}{m}
\sum_{i=1}^{m}
\sum_{k=1}^{K}
y_{k}^{(i)}
\log(\hat{y}_{k}^{(i)})
$$

The objective of training is to minimize this loss.

In simple terms:

> If the model assigns high probability to the correct class, the loss is small.

> If the model assigns low probability to the correct class, the loss becomes large.

---

# 🔙 Backpropagation

The most important part of implementing a neural network from scratch is understanding **backpropagation**.

Backpropagation applies the chain rule of calculus to determine how much each parameter contributed to the final error.

The process can be summarized as:

```text
Forward Pass
     │
     ▼
Prediction
     │
     ▼
Loss
     │
     ▼
Calculate Gradients
     │
     ▼
Backpropagation
     │
     ▼
Update Weights
     │
     ▼
Repeat
```

---

# 🧮 Gradient Descent

Once gradients have been calculated, the weights and biases are updated using gradient descent.

For a weight parameter:

$$
W := W - \alpha \frac{\partial J}{\partial W}
$$

For a bias:

$$
b := b - \alpha \frac{\partial J}{\partial b}
$$

where:

* $W$ = weights
* $b$ = bias
* $J$ = loss
* $\alpha$ = learning rate

The learning rate determines how large each update is.

### Small learning rate

```text
Slow learning
More stable updates
```

### Large learning rate

```text
Faster updates
Potential instability / overshooting
```

---

# 🔁 Training Process

Training repeatedly performs the following operations:

### Step 1 — Initialize parameters

Weights and biases are initialized.

```text
W1
b1
W2
b2
```

### Step 2 — Forward propagation

$$
Z_1 = W_1X+b_1
$$

$$
A_1 = ReLU(Z_1)
$$

$$
Z_2 = W_2A_1+b_2
$$

$$
A_2 = Softmax(Z_2)
$$

### Step 3 — Calculate loss

Compare:

```text
Predicted probabilities
        vs
True labels
```

### Step 4 — Backpropagate

Calculate:

$$
\frac{\partial J}{\partial W_1},
\frac{\partial J}{\partial b_1},
\frac{\partial J}{\partial W_2},
\frac{\partial J}{\partial b_2}
$$

### Step 5 — Update parameters

$$
W := W-\alpha dW
$$

$$
b := b-\alpha db
$$

### Step 6 — Repeat

The complete process is repeated for multiple iterations.

---

# 📐 Important Backpropagation Equations

For Softmax combined with cross-entropy loss, the output-layer gradient simplifies elegantly to:

$$
dZ_2 = A_2-Y
$$

where:

* $A_2$ = predicted probabilities
* $Y$ = true labels

Then:

$$
dW_2 =
\frac{1}{m}dZ_2A_1^T
$$

and:

$$
db_2 =
\frac{1}{m}\sum dZ_2
$$

The gradient is then propagated into the hidden layer:

$$
dA_1 = W_2^TdZ_2
$$

For ReLU:

$$
ReLU'(z)=
\begin{cases}
1 & z>0\
0 & z\leq0
\end{cases}
$$

Therefore:

$$
dZ_1 = dA_1 \odot ReLU'(Z_1)
$$

where $\odot$ represents element-wise multiplication.

Then:

$$
dW_1 =
\frac{1}{m}dZ_1X^T
$$

and:

$$
db_1 =
\frac{1}{m}\sum dZ_1
$$

These gradients are then used by gradient descent to update the parameters.

---

# 📊 Accuracy

After obtaining predictions:

```python
pred = get_pred(a2)
```

the implementation compares them against the true labels.

Conceptually:

$$
Accuracy =
\frac{\text{Number of Correct Predictions}}
{\text{Total Predictions}}
$$

The implementation:

```python
def get_acc(pred, y):
    return np.sum(pred == y) / y.size
```

works because NumPy converts:

```text
True  → 1
False → 0
```

For example:

```text
Predicted: [2, 3, 6, 1, 7]
Actual:    [2, 3, 4, 1, 7]

Correct: 4 / 5

Accuracy = 0.80 = 80%
```

---

# 🧪 Why NumPy Instead of TensorFlow/PyTorch?

This project intentionally avoids high-level deep-learning frameworks.

No:

```python
TensorFlow
PyTorch
Keras
JAX
```

was required for the core neural-network implementation.

The purpose was to explicitly implement:

* Matrix multiplication
* Weight initialization
* Bias addition
* ReLU
* Softmax
* Loss calculation
* Gradient calculation
* Backpropagation
* Gradient descent
* Prediction
* Accuracy

NumPy is used primarily as a numerical computing library for vectorized mathematical operations.

This makes the implementation closer to the underlying mathematics of a neural network.

---

# 🔬 Research / Learning Perspective

This implementation was developed as a **from-first-principles study of neural networks**.

Instead of treating a neural network as a black-box API, the project investigates the complete computational pipeline:

$$
X
\rightarrow
W_1X+b_1
\rightarrow
ReLU
\rightarrow
W_2A_1+b_2
\rightarrow
Softmax
\rightarrow
Loss
\rightarrow
Backpropagation
\rightarrow
Gradient\ Descent
$$

This approach helped connect three different levels of understanding:

### 1. Mathematical level

Understanding:

* Linear algebra
* Matrix multiplication
* Derivatives
* Chain rule
* Probability
* Cross-entropy
* Gradient descent

### 2. Algorithmic level

Understanding:

* Forward propagation
* Backpropagation
* Parameter optimization
* Classification

### 3. Implementation level

Understanding how those mathematical equations translate into:

```python
NumPy arrays
matrix multiplication
element-wise operations
vectorization
```

---

# ⚙️ Implementation Principles

The project follows several principles.

### 1. Vectorization

Rather than processing every image individually, the implementation processes multiple examples simultaneously using matrix operations.

For example:

$$
Z_1=W_1X+b_1
$$

allows an entire batch of examples to be processed through a single matrix multiplication.

This is substantially more efficient than writing Python loops for every neuron and every example.

---

### 2. Explicit Mathematical Operations

Instead of hiding the implementation behind:

```python
Dense(...)
```

or:

```python
model.fit(...)
```

the underlying operations are directly represented using NumPy.

---

### 3. Understanding Before Abstraction

The goal was to first understand how the network works internally before relying on high-level frameworks.

Once the underlying mechanics are understood, frameworks such as PyTorch and TensorFlow become abstractions over concepts that are already familiar.

---

# 🗂️ Project Structure

A suggested structure for the repository is:

```text
neural-networks-from-scratch/
│
├── neural_network.py
├── README.md
├── requirements.txt
└── assets/
    └── results.png
```

If the implementation is currently maintained as a Kaggle notebook:

```text
Neural Networks Scratch
└── Kaggle Notebook
```

can be used as the primary implementation.

---

# 🚀 Running the Project

## Requirements

Install NumPy:

```bash
pip install numpy
```

If the project uses Pandas for loading the dataset:

```bash
pip install numpy pandas
```

---

## Run

If using the Python implementation:

```bash
python neural_network.py
```

If using the Kaggle notebook, execute the notebook cells sequentially.

---

# 📈 Results

The model's performance can be evaluated using:

```python
pred = get_pred(a2)
accuracy = get_acc(pred, y)
```

The accuracy should be interpreted together with the training configuration, including:

* Number of training examples
* Number of iterations
* Learning rate
* Hidden-layer size
* Weight initialization
* Dataset split

> **Note:** Exact accuracy values should be reported from the actual experiment rather than hard-coded into the documentation.

---

# 🧠 What I Learned

Building the network from scratch provided practical understanding of several concepts that are often abstracted away by modern frameworks.

### Neural Network Fundamentals

* How neurons perform weighted sums
* Why biases are required
* Why nonlinear activation functions are necessary
* How layers transform representations

### Mathematics

* Matrix multiplication
* Vectorized computation
* Derivatives
* Chain rule
* Gradients
* Probability distributions

### Optimization

* Loss functions
* Gradient descent
* Learning rates
* Parameter updates

### Deep Learning Internals

* Forward propagation
* Backpropagation
* Softmax
* Cross-entropy
* Gradient flow

Most importantly, the project helped establish an understanding of **why the equations work**, rather than only knowing how to call a framework API.

---

# ⚠️ Numerical Stability Considerations

A basic Softmax implementation can be written as:

```python
np.exp(z) / np.sum(np.exp(z))
```

However, exponential functions can overflow for very large values.

A numerically safer formulation is:

```python
exp_z = np.exp(z - np.max(z))
a = exp_z / np.sum(exp_z)
```

This works because subtracting the same constant from every logit does not change the resulting Softmax probabilities:

$$
\frac{e^{z_i-c}}
{\sum_j e^{z_j-c}}
==================

\frac{e^{z_i}}
{\sum_j e^{z_j}}
$$

Choosing:

$$
c=\max(z)
$$

keeps the exponent values numerically manageable.

This is an important consideration when moving from an educational implementation toward a more robust implementation.

---

# 🔮 Future Improvements

Possible extensions include:

* [ ] Mini-batch gradient descent
* [ ] Better weight initialization such as He initialization
* [ ] Numerically stable Softmax
* [ ] Numerically stable cross-entropy
* [ ] Learning-rate scheduling
* [ ] Validation set
* [ ] Confusion matrix
* [ ] Precision, recall, and F1-score
* [ ] Multiple hidden layers
* [ ] Dropout
* [ ] L2 regularization
* [ ] Batch normalization
* [ ] Experiment tracking
* [ ] Visualization of learned weights
* [ ] Comparison against PyTorch/TensorFlow implementation
* [ ] Hyperparameter experiments

These extensions would allow the project to evolve from a basic educational implementation into a more complete deep-learning framework built from first principles.

---

# 💡 Why This Project Matters

Modern deep-learning frameworks make neural networks extremely easy to use:

```python
model.fit(X, y)
```

But this abstraction can hide the mechanisms responsible for learning.

This project intentionally takes the opposite approach.

Instead of asking:

> "How do I train a neural network?"

the project explores:

> **"What mathematical operations make a neural network learn?"**

The implementation demonstrates that the fundamental components of a neural network can be expressed using relatively simple mathematical operations:

$$
WX+b
$$

$$
ReLU(x)
$$

$$
Softmax(x)
$$

$$
CrossEntropy(y,\hat y)
$$

$$
\nabla J
$$

$$
\theta := \theta-\alpha\nabla J
$$

Together, these operations form the foundation of gradient-based neural-network learning.

---

# 📚 References & Further Reading

The implementation is based on the mathematical foundations of neural networks, linear algebra, calculus, and optimization.

Recommended references for further study:

1. **Deep Learning — Ian Goodfellow, Yoshua Bengio, Aaron Courville**
2. **Neural Networks and Deep Learning — Michael Nielsen**
3. **CS231n — Convolutional Neural Networks for Visual Recognition**
4. **Pattern Recognition and Machine Learning — Christopher Bishop**
5. NumPy documentation for vectorized numerical computation

The purpose of consulting these resources is to understand the mathematical foundations while implementing the actual computational pipeline independently.

---

# 🏁 Conclusion

This project represents an attempt to move beyond using neural networks as black-box tools and instead understand their internal mechanics.

Starting with raw input data, the implementation constructs the complete learning pipeline:

```text
Dataset
   ↓
Normalization
   ↓
Parameter Initialization
   ↓
Forward Propagation
   ↓
ReLU
   ↓
Softmax
   ↓
Prediction
   ↓
Loss
   ↓
Backpropagation
   ↓
Gradients
   ↓
Gradient Descent
   ↓
Updated Parameters
   ↓
Repeat
```

The project demonstrates that a neural network is fundamentally a combination of:

**linear algebra + nonlinear functions + probability + calculus + optimization.**

Implementing these components directly with NumPy provides a much deeper understanding of what frameworks such as PyTorch and TensorFlow automate internally.

---

## 👨‍💻 Author

**Aditya Sunil Biranje**

Artificial Intelligence & Data Science Undergraduate

Interested in:

* Machine Learning
* Deep Learning
* Generative AI
* LLMs
* AI Engineering
* Mathematical foundations of AI

---

## ⭐ Project Philosophy

> **Don't just use the framework. Understand what the framework is doing underneath.**

This project was built with that philosophy in mind.
