"""Nonlinear dynamical systems for motion planning."""

import numpy as np
from typing import Tuple


class DoubleIntegrator:
    """
    2D Double Integrator System.
    
    State: [x, y, vx, vy]
    Control: [ax, ay]
    
    Dynamics:
        ẋ = vx
        ẏ = vy
        v̇x = ax
        v̇y = ay
    """
    
    def __init__(self, dt: float = 0.1):
        self.dt = dt
        self.state_dim = 4
        self.control_dim = 2
        
        # Discrete-time linear system matrices
        self.A = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        
        self.B = np.array([
            [0.5 * dt**2, 0],
            [0, 0.5 * dt**2],
            [dt, 0],
            [0, dt]
        ])
    
    def dynamics(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Continuous-time dynamics ẋ = f(x, u)."""
        return np.array([
            x[2],  # ẋ = vx
            x[3],  # ẏ = vy
            u[0],  # v̇x = ax
            u[1]   # v̇y = ay
        ])
    
    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Discrete-time step."""
        return self.A @ x + self.B @ u


class DubinsVehicle:
    """
    Dubins Vehicle with inertia.
    
    State: [x, y, θ, v]
    Control: [a, ω]  (acceleration, angular velocity)
    
    Dynamics:
        ẋ = v * cos(θ)
        ẏ = v * sin(θ)
        θ̇ = ω
        v̇ = a
    """
    
    def __init__(self, dt: float = 0.1):
        self.dt = dt
        self.state_dim = 4
        self.control_dim = 2
    
    def dynamics(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Continuous-time dynamics ẋ = f(x, u)."""
        theta = x[2]
        v = x[3]
        a = u[0]  # acceleration
        omega = u[1]  # angular velocity
        
        return np.array([
            v * np.cos(theta),  # ẋ
            v * np.sin(theta),  # ẏ
            omega,              # θ̇
            a                   # v̇
        ])
    
    def linearize(self, x_ref: np.ndarray, u_ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Linearize around a reference trajectory point.
        Returns discrete-time A, B matrices.
        """
        theta = x_ref[2]
        v = x_ref[3]
        
        # Continuous-time Jacobians
        A_cont = np.array([
            [0, 0, -v * np.sin(theta), np.cos(theta)],
            [0, 0, v * np.cos(theta), np.sin(theta)],
            [0, 0, 0, 0],
            [0, 0, 0, 0]
        ])
        
        B_cont = np.array([
            [0, 0],
            [0, 0],
            [0, 1],
            [1, 0]
        ])
        
        # First-order discretization
        A = np.eye(4) + A_cont * self.dt
        B = B_cont * self.dt
        
        return A, B
