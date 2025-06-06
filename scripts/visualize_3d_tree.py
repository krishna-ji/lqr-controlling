"""3D State-Space Tree Visualization with Dark Theme."""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.dynamics import DoubleIntegrator
from src.optimizer import LQR_RRT_Star


def plot_3d_tree(planner: LQR_RRT_Star, path: list = None, save_path: str = None):
    """
    Create a stunning 3D visualization of the search tree.
    
    Axes: X, Y (position), Z (velocity magnitude)
    """
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Extract tree edges
    edges = planner.get_tree_edges()
    
    # Plot tree edges with gradient coloring by cost
    for parent_state, child_state in edges:
        x_coords = [parent_state[0], child_state[0]]
        y_coords = [parent_state[1], child_state[1]]
        # Z-axis: velocity magnitude
        z_coords = [
            np.linalg.norm(parent_state[2:4]),
            np.linalg.norm(child_state[2:4])
        ]
        
        ax.plot(x_coords, y_coords, z_coords, 
                color='cyan', alpha=0.3, linewidth=0.8)
    
    # Plot nodes
    node_states = np.array([node.state for node in planner.nodes])
    ax.scatter(node_states[:, 0], node_states[:, 1], 
               np.linalg.norm(node_states[:, 2:4], axis=1),
               c='dodgerblue', s=10, alpha=0.6, label='Explored States')
    
    # Plot start
    start = planner.start
    ax.scatter([start[0]], [start[1]], [np.linalg.norm(start[2:4])],
               c='lime', s=200, marker='o', edgecolors='white', linewidths=2,
               label='Start', zorder=5)
    
    # Plot goal
    goal = planner.goal
    ax.scatter([goal[0]], [goal[1]], [np.linalg.norm(goal[2:4])],
               c='red', s=200, marker='*', edgecolors='white', linewidths=2,
               label='Goal', zorder=5)
    
    # Plot path if found
    if path:
        path_array = np.array(path)
        ax.plot(path_array[:, 0], path_array[:, 1],
                np.linalg.norm(path_array[:, 2:4], axis=1),
                color='yellow', linewidth=3, label='Optimal Path', zorder=4)
    
    # Plot obstacles as semi-transparent cylinders
    for obs_center, obs_radius in planner.obstacles:
        theta = np.linspace(0, 2*np.pi, 30)
        z_obs = np.linspace(0, 3, 20)
        Theta, Z_obs = np.meshgrid(theta, z_obs)
        X_obs = obs_center[0] + obs_radius * np.cos(Theta)
        Y_obs = obs_center[1] + obs_radius * np.sin(Theta)
        ax.plot_surface(X_obs, Y_obs, Z_obs, alpha=0.2, color='red')
    
    # Styling
    ax.set_xlabel('X Position (m)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y Position (m)', fontsize=12, fontweight='bold')
    ax.set_zlabel('Velocity Magnitude (m/s)', fontsize=12, fontweight='bold')
    ax.set_title('LQR-RRT*: State-Space Exploration Tree\n(Position + Velocity Manifold)',
                 fontsize=16, fontweight='bold', pad=20)
    
    ax.legend(fontsize=11, loc='upper left')
    ax.grid(True, alpha=0.3)
    
    # Set view angle
    ax.view_init(elev=25, azim=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='#1e1e1e')
        print(f"Saved: {save_path}")
    
    return fig, ax


def main():
    """Run 3D visualization example."""
    # System setup
    dt = 0.1
    system = DoubleIntegrator(dt=dt)
    
    # Cost matrices
    Q = np.diag([10.0, 10.0, 1.0, 1.0])  # Penalize position more
    R = np.diag([0.1, 0.1])  # Control cost
    
    # Planning problem
    start = np.array([0.0, 0.0, 0.0, 0.0])
    goal = np.array([10.0, 10.0, 0.0, 0.0])
    state_bounds = (np.array([-2, -2, -3, -3]), np.array([12, 12, 3, 3]))
    
    # Obstacles
    obstacles = [
        (np.array([3.0, 3.0]), 1.0),
        (np.array([7.0, 7.0]), 1.2),
        (np.array([5.0, 8.0]), 0.8),
    ]
    
    print(" Initializing LQR-RRT* Planner...")
    planner = LQR_RRT_Star(
        start=start,
        goal=goal,
        A=system.A,
        B=system.B,
        Q=Q,
        R=R,
        state_bounds=state_bounds,
        obstacles=obstacles,
        step_size=0.8,
        rewire_radius=2.5,
        goal_sample_rate=0.15
    )
    
    print(" Searching for optimal path...")
    path = planner.plan(iterations=800, goal_tolerance=0.8)
    
    if path:
        print(f" Path found with {len(path)} waypoints!")
        print(f"   Final cost: {planner.goal_node.cost:.2f}")
    else:
        print(" No path found. Visualizing tree anyway...")
    
    print(" Creating 3D visualization...")
    fig, ax = plot_3d_tree(planner, path, save_path='figures/3d_state_space_tree.png')
    plt.show()


if __name__ == "__main__":
    main()
