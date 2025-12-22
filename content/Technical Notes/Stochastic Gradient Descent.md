---
title: Stochastic Gradient Descent
draft: false
tags:
---

# Stochastic Gradient Descent

## 1. Definition
**Stochastic Gradient Descent** is an iterative optimization algorithm used to minimize a loss function. Unlike **Batch Gradient Descent**, which calculates the gradient using the *entire* dataset, SGD calculates the gradient using a **single training example** (or a small mini-batch) at each iteration.

This introduces "noise" into the gradient estimation, which can be viewed as a feature (escaping local minima) or a bug (slow convergence).

---

## 2. Mathematical Formulation

Given a loss function $J(\theta)$ parameterized by weights $\theta$, and a dataset with inputs $x$ and targets $y$.

The standard Gradient Descent update is:
$$\theta_{t+1} = \theta_t - \eta \cdot \nabla_\theta J(\theta_t; X_{all})$$

**The SGD update** uses just one sample $(x^{(i)}, y^{(i)})$:
$$\theta_{t+1} = \theta_t - \eta \cdot \nabla_\theta J(\theta_t; x^{(i)}, y^{(i)})$$

Where:
* $\eta$ (eta) is the ==learning rate==.
* $\nabla$ denotes the gradient vector.

---

## 3. Algorithm Steps

1. **Shuffle** the training dataset randomly.
2. **Iterate** over the dataset $i = 1$ to $m$:
   3. Compute gradient $\nabla L$ for sample $i$.
   4. Update weights $\theta \leftarrow \theta - \eta \nabla L$.
5. Repeat for $E$ epochs or until convergence.

### Python Implementation
```python
def sgd(data, theta, lr=0.01, epochs=5):
    """
    Performs Vanilla SGD.
    """
    m = len(data)
    for epoch in range(epochs):
        np.random.shuffle(data) # Vital step!
        
        for i in range(m):
            x_i, y_i = data[i]
            
            # Compute gradient for THIS sample only
            gradient = compute_gradient(x_i, y_i, theta)
            
            # Update immediatey
            theta = theta - lr * gradient
            
    return theta
```

---

## 4. Comparison: Batch vs. Stochastic

| Feature | Batch Gradient Descent | Stochastic Gradient Descent (SGD) |
| :--- | :--- | :--- |
| **Update Frequency** | Once per epoch | Once per sample |
| **Computation** | High (uses all data) | Low (uses one sample) |
| **Trajectory** | Smooth, straight to minimum | Noisy, zigzag path |
| **Memory** | High | Low |

---

## 5. Challenges

> [!WARNING] The Noise Problem
> Because SGD updates based on single examples, the loss function fluctuates heavily. The path to the minimum looks like a "drunk man's walk" rather than a straight line.
> 
> *See  for a visual comparison of the descent paths.*

> [!example] Solution
> To fix the oscillation and slow convergence in ravines, we typically use extensions of SGD, such as:
> * **[[SGD-Momentum]]** (Adds velocity to smooth the path)
> * **RMSProp** (Adaptive learning rates)
> * **Adam** (Combination of Momentum and RMSProp)

---

## 6. Related Notes
* [[Stochastic Gradient Descent using Momentum|SGD with Momentum]] - Describes adding a momentum term $\gamma$ to this algorithm.
* [[Loss Functions]] - The objective functions we are minimizing.
* [[Backpropagation]] - How we actually calculate $\nabla_\theta$.