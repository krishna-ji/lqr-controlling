"""
Interactive Live Demo Script for impl Presentations

This script provides an interactive demonstration of LQR-RRT* with
real-time parameter tuning and comparison visualizations.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.animation import FuncAnimation
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.dynamics import DoubleIntegrator
from src.optimizer import LQR_RRT_Star


class LiveDemo:
    """Interactive demo for presentations."""
    
    def __init__(self):
        self.dt = 0.1
        self.system = DoubleIntegrator(dt=self.dt)
        
    def demo_basic(self):
        """Basic demo with default parameters."""
        print("\n" + "="*60)
        print("DEMO 1: Basic LQR-RRT* Planning")
        print("="*60)
        
        Q = np.diag([10.0, 10.0, 1.0, 1.0])
        R = np.diag([0.1, 0.1])
        
        start = np.array([0.0, 0.0, 0.0, 0.0])
        goal = np.array([10.0, 10.0, 0.0, 0.0])
        state_bounds = (np.array([-2, -2, -3, -3]), np.array([12, 12, 3, 3]))
        
        obstacles = [
            (np.array([3.0, 3.0]), 1.0),
            (np.array([7.0, 7.0]), 1.2),
        ]
        
        print("\n Parameters:")
        print(f"   Q diagonal: {np.diag(Q)}")
        print(f"   R diagonal: {np.diag(R)}")
        print(f"   Obstacles: {len(obstacles)}")
        
        planner = LQR_RRT_Star(
            start=start, goal=goal,
            A=self.system.A, B=self.system.B,
            Q=Q, R=R,
            state_bounds=state_bounds,
            obstacles=obstacles,
            step_size=0.8,
            rewire_radius=2.5
        )
        
        print("\n Planning...")
        path = planner.plan(iterations=500, goal_tolerance=0.8)
        
        if path:
            print(f" Success! Cost: {planner.goal_node.cost:.2f}")
            self._visualize_result(planner, path, obstacles, "Basic Demo")
        
    def demo_high_control_cost(self):
        """Demo with high control cost (energy-conservative)."""
        print("\n" + "="*60)
        print("DEMO 2: High Control Cost (Energy-Conservative)")
        print("="*60)
        
        Q = np.diag([10.0, 10.0, 1.0, 1.0])
        R = np.diag([10.0, 10.0])  # HIGH control cost
        
        start = np.array([0.0, 0.0, 0.0, 0.0])
        goal = np.array([10.0, 10.0, 0.0, 0.0])
        state_bounds = (np.array([-2, -2, -3, -3]), np.array([12, 12, 3, 3]))
        
        obstacles = [
            (np.array([3.0, 3.0]), 1.0),
            (np.array([7.0, 7.0]), 1.2),
        ]
        
        print("\n Parameters:")
        print(f"   Q diagonal: {np.diag(Q)}")
        print(f"   R diagonal: {np.diag(R)} (10x higher!)")
        print(f"   Effect: Smoother, more energy-efficient paths")
        
        planner = LQR_RRT_Star(
            start=start, goal=goal,
            A=self.system.A, B=self.system.B,
            Q=Q, R=R,
            state_bounds=state_bounds,
            obstacles=obstacles,
            step_size=0.8,
            rewire_radius=2.5
        )
        
        print("\n Planning...")
        path = planner.plan(iterations=500, goal_tolerance=0.8)
        
        if path:
            print(f" Success! Cost: {planner.goal_node.cost:.2f}")
            self._visualize_result(planner, path, obstacles, "High Control Cost")
    
    def demo_cluttered_environment(self):
        """Demo with many obstacles."""
        print("\n" + "="*60)
        print("DEMO 3: Cluttered Environment")
        print("="*60)
        
        Q = np.diag([10.0, 10.0, 1.0, 1.0])
        R = np.diag([0.1, 0.1])
        
        start = np.array([0.0, 0.0, 0.0, 0.0])
        goal = np.array([10.0, 10.0, 0.0, 0.0])
        state_bounds = (np.array([-2, -2, -3, -3]), np.array([12, 12, 3, 3]))
        
        obstacles = [
            (np.array([2.0, 2.0]), 0.8),
            (np.array([4.0, 4.0]), 1.0),
            (np.array([6.0, 3.0]), 0.9),
            (np.array([3.0, 7.0]), 1.1),
            (np.array([7.0, 7.0]), 1.2),
            (np.array([8.0, 5.0]), 0.7),
        ]
        
        print(f"\n Obstacles: {len(obstacles)} (CLUTTERED!)")
        
        planner = LQR_RRT_Star(
            start=start, goal=goal,
            A=self.system.A, B=self.system.B,
            Q=Q, R=R,
            state_bounds=state_bounds,
            obstacles=obstacles,
            step_size=0.6,  # Smaller steps for tight spaces
            rewire_radius=2.0
        )
        
        print("\n Planning (this may take longer)...")
        path = planner.plan(iterations=1000, goal_tolerance=0.8)
        
        if path:
            print(f" Success! Cost: {planner.goal_node.cost:.2f}")
            self._visualize_result(planner, path, obstacles, "Cluttered Environment")
        else:
            print(" No path found. Try more iterations!")
    
    def _visualize_result(self, planner, path, obstacles, title):
        """Helper to visualize results."""
        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Tree
        edges = planner.get_tree_edges()
        for parent, child in edges:
            ax.plot([parent[0], child[0]], [parent[1], child[1]],
                   'cyan', alpha=0.15, linewidth=0.5)
        
        # Obstacles
        for obs_center, obs_radius in obstacles:
            circle = Circle(obs_center, obs_radius, color='red', alpha=0.3)
            ax.add_patch(circle)
        
        # Path
        if path:
            path_array = np.array(path)
            ax.plot(path_array[:, 0], path_array[:, 1],
                   'yellow', linewidth=3, label='Optimal Path', zorder=4)
        
        # Start/Goal
        ax.scatter([planner.start[0]], [planner.start[1]], c='lime', s=300,
                  marker='o', edgecolors='white', linewidths=2, label='Start', zorder=5)
        ax.scatter([planner.goal[0]], [planner.goal[1]], c='red', s=300,
                  marker='*', edgecolors='white', linewidths=2, label='Goal', zorder=5)
        
        ax.set_xlabel('X Position (m)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Y Position (m)', fontsize=12, fontweight='bold')
        ax.set_title(f'LQR-RRT*: {title}\nCost: {planner.goal_node.cost:.2f}',
                    fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        ax.set_xlim(-1, 11)
        ax.set_ylim(-1, 11)
        
        plt.tight_layout()
        plt.show()


def main():
    """Run all demos."""
    print("\n" + ""*30)
    print("  LQR-RRT* LIVE DEMO")
    print("  Optimal Motion Planning with Control Theory")
    print(""*30)
    
    demo = LiveDemo()
    
    print("\n Available Demos:")
    print("1. Basic Planning")
    print("2. High Control Cost (Energy-Conservative)")
    print("3. Cluttered Environment")
    print("4. Run All")
    
    choice = input("\nSelect demo (1-4): ").strip()
    
    if choice == "1":
        demo.demo_basic()
    elif choice == "2":
        demo.demo_high_control_cost()
    elif choice == "3":
        demo.demo_cluttered_environment()
    elif choice == "4":
        print("\n Running all demos...")
        demo.demo_basic()
        demo.demo_high_control_cost()
        demo.demo_cluttered_environment()
    else:
        print("Invalid choice. Running basic demo...")
        demo.demo_basic()
    
    print("\n" + "="*60)
    print(" Demo Complete!")
    print("="*60)


if __name__ == "__main__":
    main()
