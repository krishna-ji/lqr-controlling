#  LQR-RRT*: Optimal Motion Planning with Control Theory

<div align="center">

![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-impl_Ready-orange.svg)

**Combining Linear Quadratic Regulator (LQR) with RRT* for Physics-Based Optimal Path Planning**

[Overview](#-overview) • [Theory](#-mathematical-foundation) • [Installation](#-installation) • [Results](#-results) • [Usage](#-usage)

</div>

---

##  Overview

This project implements **LQR-RRT\***, a novel motion planning algorithm that integrates optimal control theory with sampling-based planning. Instead of using Euclidean distance, we use the **LQR cost-to-go** as the distance metric, ensuring paths are not only collision-free but also **energy-optimal** and **dynamically feasible**.

### Key Innovation

Traditional RRT* uses geometric distance metrics. **We use physics**:

$$
d(x_1, x_2) = (x_1 - x_2)^T P (x_1 - x_2)
$$

where $P$ is the solution to the **Discrete Algebraic Riccati Equation (DARE)**:

$$
A^T P A - P - A^T P B (R + B^T P B)^{-1} B^T P A + Q = 0
$$

This metric accounts for:
-  **System dynamics** (how the robot actually moves)
-  **Control effort** (energy consumption)
-  **State penalties** (tracking accuracy)

---

##  Mathematical Foundation

### The Cost Functional

We minimize the infinite-horizon quadratic cost:

$$
J = \sum_{t=0}^{\infty} \left( x_t^T Q x_t + u_t^T R u_t \right)
$$

where:
- $x_t \in \mathbb{R}^n$ is the state vector
- $u_t \in \mathbb{R}^m$ is the control input
- $Q \succeq 0$ penalizes state deviations
- $R \succ 0$ penalizes control effort

### LQR Optimal Control Law

The optimal control policy is a linear state feedback:

$$
u^* = -K(x - x_{\text{goal}})
$$

where the gain matrix is:

$$
K = (R + B^T P B)^{-1} B^T P A
$$

### System Dynamics

We implement two systems:

#### 1. Double Integrator (2D)

State: $x = [x, y, v_x, v_y]^T$  
Control: $u = [a_x, a_y]^T$

$$
\dot{x} = \begin{bmatrix} 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 \end{bmatrix} x + \begin{bmatrix} 0 & 0 \\ 0 & 0 \\ 1 & 0 \\ 0 & 1 \end{bmatrix} u
$$

#### 2. Dubins Vehicle (Car-like Robot)

State: $x = [x, y, \theta, v]^T$  
Control: $u = [a, \omega]^T$

$$
\dot{x} = \begin{bmatrix} v \cos(\theta) \\ v \sin(\theta) \\ \omega \\ a \end{bmatrix}
$$

---

##  Results

### 3D State-Space Exploration Tree

The algorithm explores a 3D manifold: **Position (X, Y) + Velocity (Z)**.

![3D Tree](figures/3d_state_space_tree.png)

*The tree structure shows how the planner efficiently explores the state-space, with the yellow path representing the optimal solution.*

---

### Vector Field & Control Lyapunov Function

![Vector Field](figures/vector_field_clf.png)

**Left**: Control vector field showing acceleration commands  
**Right**: CLF contours showing "basins of attraction" toward the goal

*The contours demonstrate how the LQR controller creates a smooth potential field guiding states toward the target.*

---

### Phase Portrait Animation

![Phase Portrait](figures/phase_portrait.gif)

*Animation showing multiple trajectories converging to the goal in phase space (Position vs. Velocity). The cost-to-go decreases monotonically.*

---

### Final Path Result

![Result](figures/lqr_rrt_star_result.png)

*Optimal path (yellow) through obstacles with complete state-space exploration tree.*

---

## ⚙️ Installation

### Requirements

- Python 3.12+
- NumPy
- SciPy
- Matplotlib

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/lqr-controlling.git
cd lqr-controlling

# Install dependencies using uv
uv sync

# Or using pip
pip install numpy scipy matplotlib
```

---

##  Usage

### Run Main Demo

```bash
python main.py
```

This will:
1. Solve the DARE for the LQR cost-to-go matrix
2. Run LQR-RRT* planning for 800 iterations
3. Generate a 2D visualization with the optimal path

### Generate Visualizations

```bash
# 3D State-Space Tree
python scripts/visualize_3d_tree.py

# Vector Field & CLF Contours
python scripts/visualize_vector_field.py

# Phase Portrait Animation
python scripts/animate_phase_portrait.py
```

---

## 🏗️ Project Structure

```
lqr-controlling/
├── src/
│   ├── dynamics/
│   │   ├── integrator.py      # RK4 numerical solver
│   │   └── systems.py         # Double Integrator & Dubins Vehicle
│   └── optimizer/
│       ├── lqr.py             # DARE solver & LQR utilities
│       └── rrt_star.py        # LQR-RRT* algorithm
├── scripts/
│   ├── visualize_3d_tree.py   # 3D state-space visualization
│   ├── visualize_vector_field.py  # Vector field & CLF plots
│   └── animate_phase_portrait.py  # Phase portrait animation
├── figures/                    # Generated visualizations
├── main.py                     # Main demo script
└── README.md
```

---

##  Algorithm Overview

```python
class LQR_RRT_Star:
    def __init__(self, start, goal, A, B, Q, R, ...):
        # Solve DARE for cost-to-go matrix
        self.P = solve_discrete_are(A, B, Q, R)
        self.K = compute_lqr_gain(A, B, self.P, R)
    
    def get_lqr_cost(self, x1, x2):
        """LQR cost metric replaces Euclidean distance"""
        error = x1 - x2
        return error.T @ self.P @ error
    
    def steer(self, x_from, x_to):
        """Optimal control: u = -K(x - x_target)"""
        u = -self.K @ (x_from - x_to)
        x_new = self.A @ x_from + self.B @ u
        return x_new, u
    
    def plan(self, iterations):
        for _ in range(iterations):
            x_rand = sample_state()
            x_nearest = get_nearest(x_rand)  # Uses LQR cost
            x_new, u = steer(x_nearest, x_rand)
            
            if collision_free(x_nearest, x_new):
                rewire_tree(x_new)  # RRT* optimization
```

---

##  Technical Highlights

### Numerical Integration
- **Runge-Kutta 4th Order (RK4)** for accurate trajectory simulation
- Adaptive time-stepping for stiff systems

### Cost-to-Go Computation
- Efficient matrix operations using NumPy
- Precomputed DARE solution for real-time queries

### Visualization Techniques
- **Dark theme** with high contrast for presentation impact
- **3D projections** using `mplot3d`
- **Animated GIFs** using `matplotlib.animation`
- **Contour plots** for CLF visualization

---

##  Future Extensions

- [ ] **Model Predictive Control (MPC)** for inequality constraints
- [ ] **Dynamic obstacles** with time-varying environment
- [ ] **Multi-agent coordination** with collision avoidance
- [ ] **Nonlinear MPC** using Sequential Quadratic Programming (SQP)
- [ ] **Hardware deployment** on differential drive robot

---

##  References

1. S. Karaman and E. Frazzoli, "Sampling-based algorithms for optimal motion planning," *IJRR*, 2011.
2. T. Lozano-Pérez, "Spatial Planning: A Configuration Space Approach," *IEEE Trans. Computers*, 1983.
3. D. Liberzon, *Calculus of Variations and Optimal Control Theory*, Princeton University Press, 2012.
4. E. D. Sontag, *Mathematical Control Theory*, Springer, 1998.

---



## ‍ Author

**Krishna**  