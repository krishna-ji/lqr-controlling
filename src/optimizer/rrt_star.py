"""LQR-RRT* path planning algorithm."""

import numpy as np
from typing import List, Tuple, Optional, Set
from dataclasses import dataclass, field

from .lqr import solve_dare, lqr_gain, lqr_cost


@dataclass
class Node:
    """Node in the RRT* tree."""
    state: np.ndarray
    parent: Optional['Node'] = None
    cost: float = 0.0
    children: Set['Node'] = field(default_factory=set)
    
    def __hash__(self):
        return id(self)
    
    def __eq__(self, other):
        if not isinstance(other, Node):
            return False
        return id(self) == id(other)


class LQR_RRT_Star:
    """
    RRT* with LQR-based distance metric.
    
    The cost metric is defined by the solution to the Discrete Algebraic 
    Riccati Equation (DARE), which represents the optimal cost-to-go.
    """
    
    def __init__(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        A: np.ndarray,
        B: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray,
        state_bounds: Tuple[np.ndarray, np.ndarray],
        obstacles: List[Tuple[np.ndarray, float]] = None,
        step_size: float = 0.5,
        rewire_radius: float = 2.0,
        goal_sample_rate: float = 0.1
    ):
        """
        Initialize LQR-RRT* planner.
        
        Args:
            start: Initial state [n,]
            goal: Goal state [n,]
            A: Discrete-time state matrix [n, n]
            B: Discrete-time control matrix [n, m]
            Q: State cost matrix [n, n]
            R: Control cost matrix [m, m]
            state_bounds: (lower_bound, upper_bound) for state sampling
            obstacles: List of (center, radius) tuples for circular obstacles
            step_size: Maximum step size for steering
            rewire_radius: Radius for rewiring neighbors
            goal_sample_rate: Probability of sampling goal state
        """
        self.start = start.copy()
        self.goal = goal.copy()
        self.A = A
        self.B = B
        self.Q = Q
        self.R = R
        self.state_bounds = state_bounds
        self.obstacles = obstacles or []
        self.step_size = step_size
        self.rewire_radius = rewire_radius
        self.goal_sample_rate = goal_sample_rate
        
        # Solve DARE for LQR cost-to-go
        self.P = solve_dare(A, B, Q, R)
        self.K = lqr_gain(A, B, self.P, R)
        
        # Initialize tree
        self.start_node = Node(state=start, cost=0.0)
        self.nodes = [self.start_node]
        self.goal_node = None
        
        # For efficient nearest neighbor search
        self.state_dim = len(start)
    
    def sample_state(self) -> np.ndarray:
        """Sample a random state from the configuration space."""
        if np.random.random() < self.goal_sample_rate:
            return self.goal.copy()
        
        lower, upper = self.state_bounds
        return np.random.uniform(lower, upper)
    
    def get_nearest(self, x_rand: np.ndarray) -> Node:
        """Find the nearest node using LQR cost metric."""
        min_cost = float('inf')
        nearest_node = None
        
        for node in self.nodes:
            cost = lqr_cost(node.state, x_rand, self.P)
            if cost < min_cost:
                min_cost = cost
                nearest_node = node
        
        return nearest_node
    
    def steer(self, x_from: np.ndarray, x_to: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute optimal control to move from x_from toward x_to.
        
        Returns:
            x_new: New state after applying control
            u: Control input applied
        """
        # LQR control law: u = -K(x - x_target)
        u = -self.K @ (x_from - x_to)
        
        # Apply dynamics
        x_new = self.A @ x_from + self.B @ u
        
        # Limit step size
        direction = x_new - x_from
        distance = np.linalg.norm(direction)
        if distance > self.step_size:
            x_new = x_from + self.step_size * direction / distance
        
        return x_new, u
    
    def is_collision_free(self, x1: np.ndarray, x2: np.ndarray) -> bool:
        """Check if the path between two states is collision-free."""
        if not self.obstacles:
            return True
        
        # Check collision along the line segment (simplified)
        steps = 10
        for i in range(steps + 1):
            alpha = i / steps
            x_check = (1 - alpha) * x1 + alpha * x2
            
            # Check against circular obstacles (using position only)
            pos = x_check[:2]  # Assume first 2 dimensions are x, y
            for obs_center, obs_radius in self.obstacles:
                if np.linalg.norm(pos - obs_center) < obs_radius:
                    return False
        
        return True
    
    def get_nearby_nodes(self, x: np.ndarray, radius: float) -> List[Node]:
        """Find all nodes within a radius using LQR cost."""
        nearby = []
        for node in self.nodes:
            if lqr_cost(node.state, x, self.P) < radius**2:
                nearby.append(node)
        return nearby
    
    def rewire(self, x_new: Node, nearby_nodes: List[Node]):
        """Rewire the tree to minimize costs."""
        for node in nearby_nodes:
            if node == x_new.parent:
                continue
            
            # Cost from x_new to node
            edge_cost = lqr_cost(x_new.state, node.state, self.P)
            new_cost = x_new.cost + edge_cost
            
            if new_cost < node.cost and self.is_collision_free(x_new.state, node.state):
                # Rewire
                if node.parent:
                    node.parent.children.discard(node)
                node.parent = x_new
                node.cost = new_cost
                x_new.children.add(node)
    
    def plan(self, iterations: int = 1000, goal_tolerance: float = 0.5) -> Optional[List[np.ndarray]]:
        """
        Run the LQR-RRT* planning algorithm.
        
        Args:
            iterations: Number of iterations
            goal_tolerance: Distance to goal for success
            
        Returns:
            path: List of states from start to goal, or None if no path found
        """
        for i in range(iterations):
            # Sample
            x_rand = self.sample_state()
            
            # Nearest
            x_nearest_node = self.get_nearest(x_rand)
            
            # Steer
            x_new_state, u = self.steer(x_nearest_node.state, x_rand)
            
            # Check collision
            if not self.is_collision_free(x_nearest_node.state, x_new_state):
                continue
            
            # Find nearby nodes
            nearby_nodes = self.get_nearby_nodes(x_new_state, self.rewire_radius)
            
            # Choose best parent from nearby nodes
            min_cost = x_nearest_node.cost + lqr_cost(x_nearest_node.state, x_new_state, self.P)
            best_parent = x_nearest_node
            
            for node in nearby_nodes:
                edge_cost = lqr_cost(node.state, x_new_state, self.P)
                cost = node.cost + edge_cost
                
                if cost < min_cost and self.is_collision_free(node.state, x_new_state):
                    min_cost = cost
                    best_parent = node
            
            # Add new node
            x_new_node = Node(state=x_new_state, parent=best_parent, cost=min_cost)
            best_parent.children.add(x_new_node)
            self.nodes.append(x_new_node)
            
            # Rewire
            self.rewire(x_new_node, nearby_nodes)
            
            # Check if goal reached
            if np.linalg.norm(x_new_state - self.goal) < goal_tolerance:
                if self.goal_node is None or x_new_node.cost < self.goal_node.cost:
                    self.goal_node = x_new_node
        
        # Extract path
        if self.goal_node is None:
            return None
        
        path = []
        node = self.goal_node
        while node is not None:
            path.append(node.state)
            node = node.parent
        
        return path[::-1]
    
    def get_tree_edges(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Get all edges in the tree for visualization."""
        edges = []
        for node in self.nodes:
            if node.parent is not None:
                edges.append((node.parent.state, node.state))
        return edges
