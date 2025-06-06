"""Linear Quadratic Regulator (LQR) solver using DARE."""

import numpy as np
import scipy.linalg


def solve_dare(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray) -> np.ndarray:
    """
    Solve the Discrete-time Algebraic Riccati Equation (DARE).
    
    A^T P A - P - A^T P B (R + B^T P B)^(-1) B^T P A + Q = 0
    
    Args:
        A: State transition matrix [n, n]
        B: Control matrix [n, m]
        Q: State cost matrix [n, n]
        R: Control cost matrix [m, m]
        
    Returns:
        P: Solution to DARE [n, n]
    """
    P = scipy.linalg.solve_discrete_are(A, B, Q, R)
    return P


def lqr_gain(A: np.ndarray, B: np.ndarray, P: np.ndarray, R: np.ndarray) -> np.ndarray:
    """
    Compute the LQR feedback gain matrix.
    
    K = (R + B^T P B)^(-1) B^T P A
    
    Args:
        A: State transition matrix [n, n]
        B: Control matrix [n, m]
        P: DARE solution [n, n]
        R: Control cost matrix [m, m]
        
    Returns:
        K: Feedback gain matrix [m, n]
    """
    K = np.linalg.inv(R + B.T @ P @ B) @ (B.T @ P @ A)
    return K


def lqr_cost(x1: np.ndarray, x2: np.ndarray, P: np.ndarray) -> float:
    """
    Compute the LQR cost-to-go between two states.
    
    J = (x1 - x2)^T P (x1 - x2)
    
    Args:
        x1: First state [n,]
        x2: Second state [n,]
        P: DARE solution [n, n]
        
    Returns:
        cost: Quadratic cost
    """
    error = x1 - x2
    return float(error.T @ P @ error)
