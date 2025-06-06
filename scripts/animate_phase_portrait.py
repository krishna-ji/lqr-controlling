"""Phase Portrait Animation showing convergence to goal."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.dynamics import DoubleIntegrator
from src.optimizer import solve_dare, lqr_gain


def create_phase_portrait_animation(save_path=None):
    """
    Create an animated phase portrait showing robot convergence.
    Phase space: Position vs. Velocity
    """
    plt.style.use('dark_background')
    
    # System setup
    dt = 0.05
    system = DoubleIntegrator(dt=dt)
    
    Q = np.diag([10.0, 10.0, 1.0, 1.0])
    R = np.diag([0.1, 0.1])
    
    P = solve_dare(system.A, system.B, Q, R)
    K = lqr_gain(system.A, system.B, P, R)
    
    # Initial conditions (multiple trajectories)
    initial_states = [
        np.array([0.0, 0.0, 2.0, 1.5]),
        np.array([2.0, 1.0, -1.5, 2.0]),
        np.array([1.0, 3.0, 1.0, -1.0]),
        np.array([-1.0, -1.0, 1.5, 1.5]),
    ]
    
    goal = np.array([10.0, 10.0, 0.0, 0.0])
    
    # Simulate trajectories
    T = 300
    trajectories = []
    costs = []
    
    for x0 in initial_states:
        traj = [x0]
        cost_history = []
        x = x0.copy()
        
        for _ in range(T):
            u = -K @ (x - goal)
            x = system.step(x, u)
            traj.append(x)
            
            error = x - goal
            cost = error.T @ P @ error
            cost_history.append(cost)
        
        trajectories.append(np.array(traj))
        costs.append(cost_history)
    
    # Create figure
    fig = plt.figure(figsize=(16, 7))
    
    # Left: Position space
    ax1 = fig.add_subplot(121)
    # Right: Phase portrait (X position vs X velocity)
    ax2 = fig.add_subplot(122)
    
    # Initialize plots
    lines_pos = []
    lines_phase = []
    points_pos = []
    points_phase = []
    cost_texts = []
    
    colors = ['cyan', 'magenta', 'yellow', 'lime']
    
    for i, color in enumerate(colors):
        line_pos, = ax1.plot([], [], color=color, linewidth=2, alpha=0.7)
        point_pos, = ax1.plot([], [], 'o', color=color, markersize=12)
        
        line_phase, = ax2.plot([], [], color=color, linewidth=2, alpha=0.7)
        point_phase, = ax2.plot([], [], 'o', color=color, markersize=12)
        
        lines_pos.append(line_pos)
        points_pos.append(point_pos)
        lines_phase.append(line_phase)
        points_phase.append(point_phase)
    
    # Setup axes
    ax1.scatter([goal[0]], [goal[1]], c='red', s=300, marker='*',
                edgecolors='white', linewidths=2, label='Goal', zorder=5)
    ax1.set_xlabel('X Position (m)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Y Position (m)', fontsize=12, fontweight='bold')
    ax1.set_title('Position Space Convergence', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(-2, 12)
    ax1.set_ylim(-2, 12)
    ax1.legend(fontsize=11)
    ax1.set_aspect('equal')
    
    ax2.scatter([0], [0], c='red', s=300, marker='*',
                edgecolors='white', linewidths=2, label='Goal (v=0)', zorder=5)
    ax2.set_xlabel('X Position (m)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('X Velocity (m/s)', fontsize=12, fontweight='bold')
    ax2.set_title('Phase Portrait: Position vs Velocity', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(-2, 12)
    ax2.set_ylim(-3, 3)
    ax2.legend(fontsize=11)
    
    # Time and cost text
    time_text = ax1.text(0.02, 0.98, '', transform=ax1.transAxes,
                         fontsize=12, verticalalignment='top',
                         bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
    
    cost_text = ax2.text(0.02, 0.98, '', transform=ax2.transAxes,
                         fontsize=10, verticalalignment='top',
                         bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
    
    def init():
        for line_pos, line_phase in zip(lines_pos, lines_phase):
            line_pos.set_data([], [])
            line_phase.set_data([], [])
        return lines_pos + lines_phase + points_pos + points_phase + [time_text, cost_text]
    
    def animate(frame):
        time_text.set_text(f'Time: {frame * dt:.2f}s')
        
        cost_strs = []
        for i, (traj, cost_hist) in enumerate(zip(trajectories, costs)):
            if frame < len(traj):
                # Position space
                lines_pos[i].set_data(traj[:frame+1, 0], traj[:frame+1, 1])
                points_pos[i].set_data([traj[frame, 0]], [traj[frame, 1]])
                
                # Phase portrait
                lines_phase[i].set_data(traj[:frame+1, 0], traj[:frame+1, 2])
                points_phase[i].set_data([traj[frame, 0]], [traj[frame, 2]])
                
                if frame < len(cost_hist):
                    cost_strs.append(f'Traj {i+1}: J={cost_hist[frame]:.2f}')
        
        cost_text.set_text('\n'.join(cost_strs))
        
        return lines_pos + lines_phase + points_pos + points_phase + [time_text, cost_text]
    
    print(" Creating animation...")
    anim = animation.FuncAnimation(fig, animate, init_func=init,
                                   frames=T, interval=20, blit=True)
    
    plt.tight_layout()
    
    if save_path:
        print(" Saving animation (this may take a while)...")
        anim.save(save_path, writer='pillow', fps=30, dpi=150)
        print(f"Saved: {save_path}")
    
    return fig, anim


def main():
    """Run phase portrait animation."""
    fig, anim = create_phase_portrait_animation(save_path='figures/phase_portrait.gif')
    plt.show()


if __name__ == "__main__":
    main()
