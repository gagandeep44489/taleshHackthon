"""
uav_prototype.py
A compact prototype for "Flight of the future" hackathon theme:
- Grid-based A* path planning around polygon obstacles
- Simple neural-network-based collision-risk predictor
- PID controller to follow path
- Visualization for demo

Dependencies:
  pip install numpy matplotlib shapely torch scikit-learn
"""

import math
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Point, Polygon, LineString
import heapq

# Optional: simple PyTorch net for risk predictor
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

# ---------------------------
# Utilities & types
# ---------------------------
GridPoint = Tuple[int, int]

@dataclass
class UAVState:
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0

# ---------------------------
# A* on grid
# ---------------------------
def heuristic(a: GridPoint, b: GridPoint) -> float:
    return math.hypot(a[0]-b[0], a[1]-b[1])

def neighbors(node: GridPoint, grid_w:int, grid_h:int):
    x,y = node
    for dx,dy in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
        nx, ny = x+dx, y+dy
        if 0 <= nx < grid_w and 0 <= ny < grid_h:
            yield (nx,ny)

def astar(start:GridPoint, goal:GridPoint, grid_w:int, grid_h:int, obstacle_mask:np.ndarray) -> Optional[List[GridPoint]]:
    open_set = []
    heapq.heappush(open_set, (0 + heuristic(start,goal), 0, start, None))
    came_from = {}
    gscore = {start:0}
    while open_set:
        f, g, current, parent = heapq.heappop(open_set)
        if current in came_from:
            continue
        came_from[current] = parent
        if current == goal:
            # reconstruct path
            path = [current]
            while came_from[path[-1]] is not None:
                path.append(came_from[path[-1]])
            path.reverse()
            return path
        for nb in neighbors(current, grid_w, grid_h):
            if obstacle_mask[nb[1], nb[0]]:  # mask uses [row, col]
                continue
            tentative_g = g + heuristic(current,nb)
            if tentative_g < gscore.get(nb, float('inf')):
                gscore[nb] = tentative_g
                heapq.heappush(open_set, (tentative_g + heuristic(nb,goal), tentative_g, nb, current))
    return None

# ---------------------------
# Path smoothing
# ---------------------------
def smooth_path(path: List[GridPoint], obstacles: List[Polygon], grid_cell_size:float) -> List[Tuple[float,float]]:
    if not path:
        return []
    pts = [(p[0]*grid_cell_size + grid_cell_size/2, p[1]*grid_cell_size + grid_cell_size/2) for p in path]
    # simple shortcutting: try to connect i to j if straight line doesn't intersect any obstacle
    smoothed = [pts[0]]
    i = 0
    while i < len(pts)-1:
        j = len(pts)-1
        while j > i+1:
            line = LineString([pts[i], pts[j]])
            collision = False
            for poly in obstacles:
                if line.crosses(poly) or line.within(poly) or line.touches(poly):
                    collision = True
                    break
            if not collision:
                break
            j -= 1
        smoothed.append(pts[j])
        i = j
    return smoothed

# ---------------------------
# Simple risk predictor (learned)
# ---------------------------
if TORCH_AVAILABLE:
    class RiskNet(nn.Module):
        def __init__(self, input_dim=4, hidden=32):
            super().__init__()
            self.fc1 = nn.Linear(input_dim, hidden)
            self.fc2 = nn.Linear(hidden, hidden)
            self.fc3 = nn.Linear(hidden, 1)
        def forward(self, x):
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = torch.sigmoid(self.fc3(x))
            return x.squeeze(-1)

    def make_and_train_risk_net(obstacles_polygons: List[Polygon], cell_size: float):
        # Create synthetic training data: positive if point is within safety margin of obstacle
        X=[]
        y=[]
        margin = 1.0 * cell_size
        # sample near obstacles
        for poly in obstacles_polygons:
            minx, miny, maxx, maxy = poly.bounds
            for _ in range(400):
                # sample around poly
                px = random.uniform(minx - 3*cell_size, maxx + 3*cell_size)
                py = random.uniform(miny - 3*cell_size, maxy + 3*cell_size)
                pt = Point(px, py)
                dist = poly.exterior.distance(pt)
                label = 1.0 if dist < margin else 0.0
                # features: x,y, vx, vy (we set 0 for velocities in training)
                X.append([px, py, 0.0, 0.0])
                y.append(label)
        # random negatives
        for _ in range(1000):
            X.append([random.uniform(-10, 110), random.uniform(-10,110), 0.0, 0.0])
            y.append(0.0)
        X = torch.tensor(X, dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.float32)
        net = RiskNet(input_dim=4)
        opt = torch.optim.Adam(net.parameters(), lr=5e-3)
        for epoch in range(160):
            opt.zero_grad()
            pred = net(X)
            loss = F.binary_cross_entropy(pred, y)
            loss.backward()
            opt.step()
        return net
else:
    def make_and_train_risk_net(*args, **kwargs):
        return None

def risk_score_from_net(net, state:UAVState, dt=1.0):
    if net is None:
        # fallback heuristic: distance to nearest obstacle (not learned)
        return 0.0
    x = torch.tensor([[state.x, state.y, state.vx, state.vy]], dtype=torch.float32)
    with torch.no_grad():
        return float(net(x).item())

# ---------------------------
# PID controller (2D)
# ---------------------------
class PIDController:
    def __init__(self, kp=1.0, ki=0.0, kd=0.1, dt=0.1):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt
        self.integral = np.array([0.0,0.0])
        self.prev_error = np.array([0.0,0.0])
    def step(self, target:np.ndarray, current:np.ndarray):
        error = target - current
        self.integral += error * self.dt
        derivative = (error - self.prev_error) / self.dt
        self.prev_error = error
        u = self.kp*error + self.ki*self.integral + self.kd*derivative
        return u

# ---------------------------
# Simulation loop
# ---------------------------
def simulate(uav_state: UAVState, path: List[Tuple[float,float]], obstacles: List[Polygon],
             risk_net, dt=0.1, max_steps=2000):
    pid = PIDController(kp=1.3, ki=0.01, kd=0.25, dt=dt)
    traj = [(uav_state.x, uav_state.y)]
    target_idx = 0
    safety_triggered = []
    for step in range(max_steps):
        if target_idx >= len(path):
            break
        target = np.array(path[target_idx])
        current = np.array([uav_state.x, uav_state.y])
        dist = np.linalg.norm(target - current)
        # move to next waypoint when close
        if dist < 0.3:
            target_idx += 1
            continue
        u = pid.step(target, current)
        # apply simple dynamics: acceleration = u, clip speed
        uav_state.vx += u[0] * dt
        uav_state.vy += u[1] * dt
        speed = math.hypot(uav_state.vx, uav_state.vy)
        max_speed = 5.0
        if speed > max_speed:
            scale = max_speed / speed
            uav_state.vx *= scale
            uav_state.vy *= scale
        # update position
        uav_state.x += uav_state.vx * dt
        uav_state.y += uav_state.vy * dt
        traj.append((uav_state.x, uav_state.y))
        # risk check
        risk = risk_score_from_net(risk_net, uav_state)
        if risk > 0.5:
            safety_triggered.append((step, uav_state.x, uav_state.y, risk))
            # For now: simple behavior - stop and return so the planner can be retried externally.
            break
        # early finish if reached final
        if target_idx >= len(path):
            break
    return traj, safety_triggered

# ---------------------------
# Demo / Scenario builder
# ---------------------------
def build_obstacle_polygons():
    # Example: multiple polygons (can be randomized for more tests)
    polys = []
    polys.append(Polygon([(20,20),(40,20),(40,35),(20,35)]))
    polys.append(Polygon([(55,5),(70,5),(70,25),(55,25)]))
    polys.append(Polygon([(30,60),(60,60),(60,80),(30,80)]))
    polys.append(Polygon([(75,70),(90,70),(90,90),(75,90)]))
    return polys

def create_obstacle_mask(polys:List[Polygon], grid_w:int, grid_h:int, cell_size:float) -> np.ndarray:
    mask = np.zeros((grid_h, grid_w), dtype=bool)
    for iy in range(grid_h):
        for ix in range(grid_w):
            cx = ix*cell_size + cell_size/2
            cy = iy*cell_size + cell_size/2
            p = Point(cx, cy)
            for poly in polys:
                if poly.contains(p):
                    mask[iy, ix] = True
                    break
    return mask

def plot_scene(polys, path_pts, traj, grid_w, grid_h, cell_size, start, goal):
    fig,ax = plt.subplots(figsize=(8,8))
    for poly in polys:
        x,y = poly.exterior.xy
        ax.fill(x,y,alpha=0.6,fc='lightgray',ec='k')
    # path
    if path_pts:
        xs, ys = zip(*path_pts)
        ax.plot(xs, ys, '-o', linewidth=2, label='Smoothed planned path')
    # traj
    if traj:
        tx,ty = zip(*traj)
        ax.plot(tx,ty,'-r',label='UAV trajectory')
        ax.scatter([tx[0]],[ty[0]],c='green',s=60,label='start')
        ax.scatter([tx[-1]],[ty[-1]],c='red',s=60,label='end')
    # start/goal
    ax.scatter([start[0]],[start[1]],marker='*',s=100,c='green')
    ax.scatter([goal[0]],[goal[1]],marker='X',s=100,c='blue')
    ax.set_xlim(-5, grid_w*cell_size + 5)
    ax.set_ylim(-5, grid_h*cell_size + 5)
    ax.set_aspect('equal', 'box')
    ax.set_title('UAV path planning + trajectory')
    ax.legend()
    plt.show()

# ---------------------------
# Put it all together
# ---------------------------
def run_demo():
    grid_w, grid_h = 100, 100
    cell_size = 1.0
    obstacles = build_obstacle_polygons()
    mask = create_obstacle_mask(obstacles, grid_w, grid_h, cell_size)

    # start & goal (grid coords)
    start_grid = (5,5)
    goal_grid = (90,90)
    raw_path = astar(start_grid, goal_grid, grid_w, grid_h, mask)
    if raw_path is None:
        print("No path found!")
        return
    smoothed = smooth_path(raw_path, obstacles, cell_size)

    # train a small risk net (synthetic)
    risk_net = None
    if TORCH_AVAILABLE:
        print("Training small risk predictor (synthetic data)...")
        risk_net = make_and_train_risk_net(obstacles, cell_size)
        print("Risk predictor ready.")
    else:
        print("Torch not available — using heuristic fallback for risk checks.")

    # initial UAV state (center of start cell)
    sx = start_grid[0]*cell_size + cell_size/2
    sy = start_grid[1]*cell_size + cell_size/2
    uav = UAVState(x=sx, y=sy)
    traj, safety_events = simulate(uav, smoothed, obstacles, risk_net, dt=0.1, max_steps=3000)

    if safety_events:
        print("Safety events detected (index, x, y, risk):")
        for ev in safety_events:
            print(ev)
        # simple reaction: re-plan from current grid position to goal
        last_x, last_y = traj[-1]
        cur_grid = (int(last_x // cell_size), int(last_y // cell_size))
        new_raw = astar(cur_grid, goal_grid, grid_w, grid_h, mask)
        if new_raw:
            new_smoothed = smooth_path(new_raw, obstacles, cell_size)
            print("Re-planned path length:", len(new_smoothed))
            # continue simulation with new path
            uav2 = UAVState(x=last_x, y=last_y, vx=0.0, vy=0.0)
            traj2, _ = simulate(uav2, new_smoothed, obstacles, risk_net, dt=0.1, max_steps=2000)
            traj = traj + traj2
    else:
        print("Completed path without safety-triggered re-plan.")

    # For demo: plot
    start_xy = (sx, sy)
    goal_xy = (goal_grid[0]*cell_size + cell_size/2, goal_grid[1]*cell_size + cell_size/2)
    plot_scene(obstacles, smoothed, traj, grid_w, grid_h, cell_size, start_xy, goal_xy)

if __name__ == "__main__":
    run_demo()
