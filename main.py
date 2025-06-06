"""Main demonstration script for LQR-RRT* planning."""

import numpy as np
import matplotlib.pyplot as plt
from src.dynamics import DoubleIntegrator
from src.optimizer import LQR_RRT_Star


def main():
    """Run complete LQR-RRT* demonstration."""
    print("=" * 60)
    print(" LQR-RRT*: Optimal Motion Planning with Control Theory")
    print("=" * 60)
    
    # System setup
    dt = 0.1
    system = DoubleIntegrator(dt=dt)
    
    # Cost matrices
    Q = np.diag([10.0, 10.0, 1.0, 1.0])  # State cost (position, velocity)
    R = np.diag([0.1, 0.1])  # Control cost (acceleration)
    
    # Planning problem
    start = np.array([0.0, 0.0, 0.0, 0.0])  # [x, y, vx, vy]
    goal = np.array([10.0, 10.0, 0.0, 0.0])
    state_bounds = (
        np.array([-2, -2, -3, -3]),
        np.array([12, 12, 3, 3])
    )
    
    # Obstacles (center, radius)
    obstacles = [
        (np.array([3.0, 3.0]), 1.0),
        (np.array([7.0, 7.0]), 1.2),
        (np.array([5.0, 8.0]), 0.8),
    ]
    
    print(f"\n Start: {start[:2]} (pos), {start[2:]} (vel)")
    print(f" Goal:  {goal[:2]} (pos), {goal[2:]} (vel)")
    print(f" Obstacles: {len(obstacles)}")
    
    # Initialize planner
    print("\n⚙️  Initializing LQR-RRT* Planner...")
    print("   - Solving DARE for cost-to-go matrix P...")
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
    print("    DARE solved successfully!")
    print(f"   LQR Gain Matrix K shape: {planner.K.shape}")
    
    # Run planning
    print("\n Searching for optimal path...")
    iterations = 800
    path = planner.plan(iterations=iterations, goal_tolerance=0.8)
    
    if path:
        print(f"\n SUCCESS! Path found with {len(path)} waypoints")
        print(f"   Total nodes explored: {len(planner.nodes)}")
        print(f"   Final cost: {planner.goal_node.cost:.3f}")
        
        # Path statistics
        path_array = np.array(path)
        total_distance = np.sum(np.linalg.norm(np.diff(path_array[:, :2], axis=0), axis=1))
        print(f"   Path length: {total_distance:.2f} m")
        
        # Visualize
        print("\n Creating visualization...")
        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Plot tree
        edges = planner.get_tree_edges()
        for parent, child in edges:
            ax.plot([parent[0], child[0]], [parent[1], child[1]],
                   'cyan', alpha=0.2, linewidth=0.5)
        
        # Plot nodes
        node_states = np.array([node.state for node in planner.nodes])
        ax.scatter(node_states[:, 0], node_states[:, 1],
                  c='dodgerblue', s=5, alpha=0.5, label='Explored')
        
        # Plot obstacles
        for obs_center, obs_radius in obstacles:
            circle = plt.Circle(obs_center, obs_radius, color='red',
                              alpha=0.3, label='Obstacle' if obs_center[0] == 3.0 else '')
            ax.add_patch(circle)
        
        # Plot path
        ax.plot(path_array[:, 0], path_array[:, 1],
               'yellow', linewidth=3, label='Optimal Path', zorder=4)
        
        # Plot start and goal
        ax.scatter([start[0]], [start[1]], c='lime', s=300, marker='o',
                  edgecolors='white', linewidths=2, label='Start', zorder=5)
        ax.scatter([goal[0]], [goal[1]], c='red', s=300, marker='*',
                  edgecolors='white', linewidths=2, label='Goal', zorder=5)
        
        ax.set_xlabel('X Position (m)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Y Position (m)', fontsize=12, fontweight='bold')
        ax.set_title(f'LQR-RRT* Path Planning\nIterations: {iterations}, Cost: {planner.goal_node.cost:.2f}',
                    fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        ax.set_xlim(-1, 11)
        ax.set_ylim(-1, 11)
        
        plt.tight_layout()
        plt.savefig('figures/lqr_rrt_star_result.png', dpi=300, bbox_inches='tight',
                   facecolor='#1e1e1e')
        print("   Saved: figures/lqr_rrt_star_result.png")
        
        plt.show()
        
    else:
        print("\n No path found within iteration limit.")
        print("   Try increasing iterations or adjusting parameters.")
    
    print("\n" + "=" * 60)
    print(" Run visualization scripts for more cool figures!")
    print("   python scripts/visualize_3d_tree.py")
    print("   python scripts/visualize_vector_field.py")
    print("   python scripts/animate_phase_portrait.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
