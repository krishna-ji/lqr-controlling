"""Runge-Kutta 4th Order numerical integrator for ODEs."""

import numpy as np
from typing import Callable


def rk4_step(f: Callable, x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    """
    Runge-Kutta 4th order integration step.
    
    Args:
        f: State derivative function f(x, u)
        x: Current state [n,]
        u: Control input [m,]
        dt: Time step
        
    Returns:
        x_next: Next state [n,]
    """
    k1 = f(x, u)
    k2 = f(x + 0.5 * dt * k1, u)
    k3 = f(x + 0.5 * dt * k2, u)
    k4 = f(x + dt * k3, u)
    
    x_next = x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    return x_next


def simulate_trajectory(f: Callable, x0: np.ndarray, u_sequence: np.ndarray, dt: float) -> np.ndarray:
    """
    Simulate a trajectory given a sequence of control inputs.
    
    Args:
        f: State derivative function f(x, u)
        x0: Initial state [n,]
        u_sequence: Control sequence [T, m]
        dt: Time step
        
    Returns:
        trajectory: State trajectory [T+1, n]
    """
    trajectory = [x0]
    x = x0.copy()
    
    for u in u_sequence:
        x = rk4_step(f, x, u, dt)
        trajectory.append(x)
    
    return np.array(trajectory)
