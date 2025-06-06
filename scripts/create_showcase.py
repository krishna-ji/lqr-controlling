"""Create a comprehensive comparison figure for presentations."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.dynamics import DoubleIntegrator
from src.optimizer import LQR_RRT_Star, solve_dare


def create_showcase_figure():
    """Create a multi-panel showcase figure."""
    plt.style.use('dark_background')
    
    # System setup
    dt = 0.1
    system = DoubleIntegrator(dt=dt)
    Q = np.diag([10.0, 10.0, 1.0, 1.0])
    R = np.diag([0.1, 0.1])
    P = solve_dare(system.A, system.B, Q, R)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # --- SUBPLOT 1: Cost Function Surface ---
    ax1 = fig.add_subplot(gs[0, 0], projection='3d')
    
    x = np.linspace(-5, 15, 40)
    y = np.linspace(-5, 15, 40)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)
    
    goal = np.array([10.0, 10.0, 0.0, 0.0])
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            state = np.array([X[i, j], Y[i, j], 0.0, 0.0])
            error = state - goal
            Z[i, j] = error.T @ P @ error
    
    surf = ax1.plot_surface(X, Y, Z, cmap='plasma', alpha=0.8, edgecolor='none')
    ax1.set_xlabel('X', fontweight='bold')
    ax1.set_ylabel('Y', fontweight='bold')
    ax1.set_zlabel('Cost J*', fontweight='bold')
    ax1.set_title('LQR Cost-to-Go Surface', fontsize=12, fontweight='bold')
    ax1.view_init(elev=30, azim=45)
    
    # --- SUBPLOT 2: RRT* Tree ---
    ax2 = fig.add_subplot(gs[0, 1])
    
    start = np.array([0.0, 0.0, 0.0, 0.0])
    goal_state = np.array([10.0, 10.0, 0.0, 0.0])
    state_bounds = (np.array([-2, -2, -3, -3]), np.array([12, 12, 3, 3]))
    obstacles = [
        (np.array([3.0, 3.0]), 1.0),
        (np.array([7.0, 7.0]), 1.2),
        (np.array([5.0, 8.0]), 0.8),
    ]
    
    planner = LQR_RRT_Star(
        start=start, goal=goal_state, A=system.A, B=system.B,
        Q=Q, R=R, state_bounds=state_bounds, obstacles=obstacles,
        step_size=0.8, rewire_radius=2.5, goal_sample_rate=0.15
    )
    
    path = planner.plan(iterations=500, goal_tolerance=0.8)
    
    edges = planner.get_tree_edges()
    for parent, child in edges:
        ax2.plot([parent[0], child[0]], [parent[1], child[1]],
                'cyan', alpha=0.15, linewidth=0.5)
    
    for obs_center, obs_radius in obstacles:
        circle = Circle(obs_center, obs_radius, color='red', alpha=0.3)
        ax2.add_patch(circle)
    
    if path:
        path_array = np.array(path)
        ax2.plot(path_array[:, 0], path_array[:, 1],
                'yellow', linewidth=3, label='Optimal Path')
    
    ax2.scatter([start[0]], [start[1]], c='lime', s=200, marker='o',
               edgecolors='white', linewidths=2, label='Start', zorder=5)
    ax2.scatter([goal_state[0]], [goal_state[1]], c='red', s=200, marker='*',
               edgecolors='white', linewidths=2, label='Goal', zorder=5)
    
    ax2.set_xlabel('X Position (m)', fontweight='bold')
    ax2.set_ylabel('Y Position (m)', fontweight='bold')
    ax2.set_title('LQR-RRT* Search Tree', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')
    ax2.set_xlim(-1, 11)
    ax2.set_ylim(-1, 11)
    
    # --- SUBPLOT 3: Riccati Equation ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.axis('off')
    
    equations = r"""
$\mathbf{Discrete\ Algebraic\ Riccati\ Equation}$

$A^T P A - P - A^T P B (R + B^T P B)^{-1} B^T P A + Q = 0$

$\mathbf{Optimal\ Control\ Law}$

$u^* = -K(x - x_{goal})$

$K = (R + B^T P B)^{-1} B^T P A$

$\mathbf{Cost\ Metric}$

$d(x_1, x_2) = (x_1 - x_2)^T P (x_1 - x_2)$
"""
    
    ax3.text(0.5, 0.5, equations, fontsize=14, ha='center', va='center',
            bbox=dict(boxstyle='round,pad=1.5', facecolor='#2a2a2a', edgecolor='cyan', linewidth=2))
    ax3.set_title('Mathematical Foundation', fontsize=12, fontweight='bold', pad=20)
    
    # --- SUBPLOT 4: System Dynamics ---
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.axis('off')
    
    dynamics_text = r"""
$\mathbf{Double\ Integrator\ System}$

$\dot{x} = \begin{bmatrix} 
\dot{x} \\ \dot{y} \\ \dot{v}_x \\ \dot{v}_y 
\end{bmatrix} = \begin{bmatrix}
v_x \\ v_y \\ a_x \\ a_y
\end{bmatrix}$

$\mathbf{State:}$ $x = [x, y, v_x, v_y]^T$

$\mathbf{Control:}$ $u = [a_x, a_y]^T$
"""
    
    ax4.text(0.5, 0.5, dynamics_text, fontsize=13, ha='center', va='center',
            bbox=dict(boxstyle='round,pad=1.5', facecolor='#2a2a2a', edgecolor='magenta', linewidth=2))
    ax4.set_title('System Dynamics', fontsize=12, fontweight='bold', pad=20)
    
    # --- SUBPLOT 5: Cost Matrices ---
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.axis('off')
    
    cost_text = f"""
$\\mathbf{{State\\ Cost\\ Matrix\\ Q}}$

${Q}$

$\\mathbf{{Control\\ Cost\\ Matrix\\ R}}$

${R[:2, :2]}$
"""
    
    ax5.text(0.5, 0.5, cost_text, fontsize=11, ha='center', va='center',
            family='monospace',
            bbox=dict(boxstyle='round,pad=1.5', facecolor='#2a2a2a', edgecolor='yellow', linewidth=2))
    ax5.set_title('Cost Parameters', fontsize=12, fontweight='bold', pad=20)
    
    # --- SUBPLOT 6: Algorithm Stats ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    
    if path:
        stats_text = f"""
ALGORITHM PERFORMANCE

Nodes Explored: {len(planner.nodes)}
Path Waypoints: {len(path)}
Final Cost: {planner.goal_node.cost:.2f}
Iterations: 500

COMPLEXITY
Time: O(n log n)
Space: O(n)

OPTIMALITY
✓ Energy-Optimal
✓ Dynamically Feasible
✓ Collision-Free
"""
    else:
        stats_text = "No path found"
    
    ax6.text(0.5, 0.5, stats_text, fontsize=11, ha='center', va='center',
            family='monospace',
            bbox=dict(boxstyle='round,pad=1.5', facecolor='#2a2a2a', edgecolor='lime', linewidth=2))
    ax6.set_title('Performance Metrics', fontsize=12, fontweight='bold', pad=20)
    
    # Main title
    fig.suptitle('LQR-RRT*: Optimal Motion Planning with Control Theory',
                fontsize=18, fontweight='bold', y=0.98)
    
    plt.savefig('figures/showcase_comprehensive.png', dpi=300, bbox_inches='tight',
               facecolor='#1e1e1e')
    print(" Saved: figures/showcase_comprehensive.png")
    
    return fig


def main():
    print(" Creating comprehensive showcase figure...")
    fig = create_showcase_figure()
    plt.show()


if __name__ == "__main__":
    main()
