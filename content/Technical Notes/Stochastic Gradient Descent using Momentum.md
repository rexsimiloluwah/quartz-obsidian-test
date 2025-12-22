---
title: Stochastic Gradient Descent using Momentum
draft: false
tags:
---

# Stochastic Gradient Descent using Momentum
## 1. Overview
**Momentum** is a method that helps accelerate [[Stochastic Gradient Descent]] in the relevant direction and dampens oscillations. It does this by adding a fraction of the update vector of the past time step to the current update vector. 

> "Momentum accumulates an exponentially decaying moving average of past gradients and continues to move in their direction." — *Ian Goodfellow*

### Key Benefits
* **Faster Convergence:** Navigates ravines much faster than vanilla SGD.
* **Reduced Oscillation:** Dampens the noise in stochastic gradients.

---

## 2. Mathematical Formulation

### The Update Rule
For standard SGD, the update is simply $\theta = \theta - \eta \cdot \nabla_\theta J(\theta)$. 

With momentum, we introduce a velocity variable $v$. The update rule at time step $t$ is given by:

$$
\begin{aligned}
v_t &= \gamma v_{t-1} + \eta \nabla_\theta J(\theta) \\
\theta_t &= \theta_{t-1} - v_t
\end{aligned}
$$


Where:
* $v_t$ is the velocity vector at time $t$.
* $\gamma$ (gamma) is the **momentum term** (usually $0.9$).
* $\eta$ (eta) is the **learning rate**.
* $\nabla_\theta J(\theta)$ is the gradient of the loss function.

### Vector Representation
If we visualize the vectors involved:

$$
\vec{v}_{new} = \underbrace{\gamma \cdot \vec{v}_{old}}_{\text{History}} + \underbrace{\eta \cdot \vec{g}_{current}}_{\text{Current Gradient}}
$$

---

## 3. Implementation

Here is a Python implementation using a standard Class structure suitable for a library like `NumPy`.

```python
import numpy as np

class SGD_Momentum:
    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.v = None # Velocity initialization

    def update(self, params, grads):
        """
        Updates parameters based on gradients.
        """
        if self.v is None:
            self.v = np.zeros_like(params)
            
        # Compute velocity
        self.v = self.momentum * self.v - self.lr * grads
        
        # Update parameters
        params += self.v
        return params
```

