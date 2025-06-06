"""Vector Field and Control Lyapunov Function Visualization."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.dynamics import DoubleIntegrator
from src.optimizer import solve_dare, lqr_gain


def plot_vector_field(A, B, K, Q, R, P, save_path=None):
    """
    Plot the vector field and CLF contours showing basins of attraction.
    """
    plt.style.use('dark_background')
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    
    # Create grid
    x = np.linspace(-5, 15, 30)
    y = np.linspace(-5, 15, 30)
    X, Y = np.meshgrid(x, y)
    
    # --- LEFT PLOT: Vector Field ---
    ax1 = axes[0]
    
    U = np.zeros_like(X)
    V = np.zeros_like(Y)
    
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            state = np.array([X[i, j], Y[i, j], 0.0, 0.0])
            goal = np.array([10.0, 10.0, 0.0, 0.0])
            
            # LQR control
            u = -K @ (state - goal)
            
            # Dynamics (velocity in position space)
            x_dot = state[2]
            y_dot = state[3]
            
            # For visualization: show acceleration direction
            U[i, j] = u[0]
            V[i, j] = u[1]
    
    # Normalize for better visualization
    magnitude = np.sqrt(U**2 + V**2)
    U_norm = U / (magnitude + 1e-6)
    V_norm = V / (magnitude + 1e-6)
    
    # Plot vector field
    ax1.quiver(X, Y, U_norm, V_norm, magnitude, cmap='plasma', alpha=0.8,
               scale=25, width=0.004, headwidth=4)
    
    # Plot goal
    ax1.scatter([10], [10], c='red', s=300, marker='*', 
                edgecolors='white', linewidths=2, label='Goal', zorder=5)
    
    ax1.set_xlabel('X Position (m)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Y Position (m)', fontsize=12, fontweight='bold')
    ax1.set_title('Control Vector Field\n(Acceleration Commands)', 
                  fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal')
    
    # --- RIGHT PLOT: CLF Contours (Cost-to-Go) ---
    ax2 = axes[1]
    
    # Calculate cost-to-go for position only (velocity = 0)
    Cost = np.zeros_like(X)
    
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            state = np.array([X[i, j], Y[i, j], 0.0, 0.0])
            goal = np.array([10.0, 10.0, 0.0, 0.0])
            error = state - goal
            Cost[i, j] = error.T @ P @ error
    
    # Plot contours
    levels = np.logspace(0, 3, 20)
    contour = ax2.contour(X, Y, Cost, levels=levels, cmap='cool', alpha=0.8)
    ax2.clabel(contour, inline=True, fontsize=8, fmt='%.1f')
    
    # Fill contours with gradient
    contourf = ax2.contourf(X, Y, Cost, levels=levels, cmap='cool', alpha=0.4)
    
    # Plot goal
    ax2.scatter([10], [10], c='red', s=300, marker='*',
                edgecolors='white', linewidths=2, label='Goal', zorder=5)
    
    ax2.set_xlabel('X Position (m)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Y Position (m)', fontsize=12, fontweight='bold')
    ax2.set_title('Control Lyapunov Function\n(Cost-to-Go Contours)', 
                  fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')
    
    # Add colorbar
    cbar = plt.colorbar(contourf, ax=ax2)
    cbar.set_label('Cost $J^*$', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='#1e1e1e')
        print(f"Saved: {save_path}")
    
    return fig, axes


def main():
    """Run vector field visualization."""
    dt = 0.1
    system = DoubleIntegrator(dt=dt)
    
    # Cost matrices
    Q = np.diag([10.0, 10.0, 1.0, 1.0])
    R = np.diag([0.1, 0.1])
    
    print(" Solving DARE...")
    P = solve_dare(system.A, system.B, Q, R)
    K = lqr_gain(system.A, system.B, P, R)
    
    print(" Creating vector field visualization...")
    fig, axes = plot_vector_field(system.A, system.B, K, Q, R, P,
                                   save_path='figures/vector_field_clf.png')
    plt.show()


if __name__ == "__main__":
    main()
