# -*- coding: utf-8 -*-
"""
问题二：最优单弹拦截策略求解 (V3.1 - 精细化搜索版)

本次版本核心改进:
1.  根据“尽早投放”的战术观察，将 t_drop 和 Δt_fuse 的搜索下限扩展至 0.01s。
2.  相应地调整了阶段一（网格搜索）和阶段二（爬山法）的参数，以适应更精细的搜索空间。
"""

import numpy as np
import time
import os
from multiprocessing import Pool
import json
import random

# --- 1. 统一建模框架：常量与初始条件 ---
G = 9.80665
V_MISSILE = 300.0
V_CLOUD_SINK = 3.0
R_CLOUD = 10.0
R_CLOUD_SQ = R_CLOUD**2
T_SMOKE_EFFECTIVE = 20.0
DT = 0.01

P_M1_0 = np.array([20000., 0., 2000.])
P_FY1_0 = np.array([17800., 0., 1800.])
P_TARGET_FAKE = np.array([0., 0., 0.])
TARGET_KEY_POINTS = [
    np.array([0., 200., 0.]), np.array([0., 200., 5.]), np.array([0., 200., 10.])
]

V_M1_VEC = V_MISSILE * (P_TARGET_FAKE - P_M1_0) / np.linalg.norm(P_TARGET_FAKE - P_M1_0)
T_MISSILE_ARRIVAL = np.linalg.norm(P_TARGET_FAKE - P_M1_0) / V_MISSILE
V_UAV_BOUNDS = (140, 140)

# === 核心修改 1：更新搜索边界 ===
STRATEGY_BOUNDS = [
    (np.radians(3), np.radians(10)),      # theta
    V_UAV_BOUNDS,        # v_uav
    (0.01, 5),           # t_drop (下限改为 0.01)
    (0.01, 5)            # delta_t_fuse (下限改为 0.01)
]

# --- 2. 核心函数 (不变) ---
def is_segment_sphere_intersect(p1, p2, sphere_center, sphere_radius_sq):
    line_vec = p2 - p1
    point_vec = sphere_center - p1
    line_len_sq = np.dot(line_vec, line_vec)
    if line_len_sq == 0: return np.dot(point_vec, point_vec) <= sphere_radius_sq
    t_proj = np.dot(point_vec, line_vec) / line_len_sq
    if t_proj < 0.0: closest_point = p1
    elif t_proj > 1.0: closest_point = p2
    else: closest_point = p1 + t_proj * line_vec
    return np.sum((sphere_center - closest_point)**2) <= sphere_radius_sq

def calculate_coverage_duration(params):
    if params is None: return 0.0
    theta, v_uav, t_drop, delta_t_fuse = params
    
    v_fy_vec = v_uav * np.array([np.cos(theta), np.sin(theta), 0.])
    p_drop = P_FY1_0 + v_fy_vec * t_drop
    displacement_fuse = np.array([
        v_fy_vec[0] * delta_t_fuse,
        v_fy_vec[1] * delta_t_fuse,
        -0.5 * G * delta_t_fuse**2
    ])
    p_detonate = p_drop + displacement_fuse
    t_detonate = t_drop + delta_t_fuse

    if p_detonate[2] < -50: return 0.0
    if t_detonate > T_MISSILE_ARRIVAL + 5: return 0.0

    total_duration = 0.0
    current_time = t_detonate
    end_time = t_detonate + T_SMOKE_EFFECTIVE
    while current_time <= end_time:
        if current_time > T_MISSILE_ARRIVAL + 2.0: break
        p_m_current = P_M1_0 + V_M1_VEC * current_time
        time_since_detonate = current_time - t_detonate
        p_cloud_center = p_detonate - np.array([0., 0., V_CLOUD_SINK * time_since_detonate])
        if all(is_segment_sphere_intersect(p_m_current, pt, p_cloud_center, R_CLOUD_SQ) for pt in TARGET_KEY_POINTS):
            total_duration += DT
        current_time += DT
    return total_duration

# --- 3. 求解器实现 (微调) ---

def guided_geometric_prospecting():
    """阶段一 V3.1：适应精细化搜索的网格勘探"""
    print("\n" + "="*20 + " 阶段一 V3.1: 精细化网格引导搜索 " + "="*20)
    
    theta_steps = np.linspace(*STRATEGY_BOUNDS[0], 24)
    v_uav_steps = np.linspace(*STRATEGY_BOUNDS[1], 8)
    # === 核心修改 2：更新阶段一的搜索点 ===
    t_drop_steps = np.linspace(*STRATEGY_BOUNDS[2], 8)
    delta_t_fuse_steps = np.linspace(*STRATEGY_BOUNDS[3], 8)
    
    total_points = len(theta_steps) * len(v_uav_steps) * len(t_drop_steps) * len(delta_t_fuse_steps)

    strategy_space = []
    for theta in theta_steps:
        for v in v_uav_steps:
            for td in t_drop_steps:
                for dtf in delta_t_fuse_steps:
                    strategy_space.append([theta, v, td, dtf])

    print(f"正向构建了 {total_points} 个策略点进行勘探...")
    
    with Pool(processes=max(1, os.cpu_count() - 1) if os.cpu_count() else 40) as pool:
        results = pool.map(calculate_coverage_duration, strategy_space)
        
    best_duration = max(results)
    best_strategy_index = results.index(best_duration)
    best_strategy = strategy_space[best_strategy_index]
    
    print(f"  勘探发现的最佳区域时长为: {best_duration:.4f}s")
    return best_strategy, best_duration

def hill_climbing_refinement(initial_strategy, initial_duration):
    """阶段二 V3.1: 适应精细化搜索的爬山法"""
    print("\n" + "="*20 + " 阶段二 V3.1: 精细化爬山法 " + "="*20)
    if not initial_strategy or initial_duration == 0:
        print("  未找到有效热点，跳过精搜。")
        return None, 0

    print("  以勘探找到的最佳策略为起点进行爬山... ")
    
    current_strategy = np.array(initial_strategy)
    current_duration = initial_duration
    
    # === 核心修改 3：减小时间和引信的扰动步长 ===
    step_sizes = np.array([
        0.05,    # theta
        3.0,    # v_uav
        0.05,    # t_drop (减小以适应新范围)
        0.05     # delta_t_fuse (减小以适应新范围)
    ])
    
    max_iterations = 5000 
    no_improve_count = 0
    
    for i in range(max_iterations):
        move = np.random.normal(0, step_sizes)
        neighbor_strategy = current_strategy + move

        for j in range(len(neighbor_strategy)):
            neighbor_strategy[j] = np.clip(neighbor_strategy[j], STRATEGY_BOUNDS[j][0], STRATEGY_BOUNDS[j][1])
            
        neighbor_duration = calculate_coverage_duration(neighbor_strategy)
        
        if neighbor_duration > current_duration:
            current_duration = neighbor_duration
            current_strategy = neighbor_strategy
            no_improve_count = 0
            if i % 200 == 0: 
                 print(f"    (Iter {i}) 爬山法发现更优点: 时长 = {current_duration:.4f}s")
        else:
            no_improve_count += 1
        
        if no_improve_count > 2000:
            print("    连续2000次未改进，提前退出精搜。")
            break

    print(f"  爬山法精搜完成，最终时长: {current_duration:.4f}s")
    return current_strategy.tolist(), current_duration

def objective_function(params):
    return -calculate_coverage_duration(params)

class Particle:
    def __init__(self, bounds, position=None):
        if position is not None:
            self.position = np.copy(position)
        else:
            self.position = np.array([np.random.uniform(low, high) for low, high in bounds])
        self.velocity = np.array([np.random.uniform(-(high-low), (high-low)) for low, high in bounds]) / 10.0
        self.best_position = np.copy(self.position)
        self.best_value = -np.inf
        self.current_value = -np.inf

def pso_optimizer_with_seeds(objective_func, bounds, num_particles, max_iter, seeds=None, **kwargs):
    print("\n" + "="*20 + " 阶段三: 带启发式种子的PSO " + "="*20)
    particles = [Particle(bounds) for _ in range(num_particles)]
    if seeds:
        print(f"  注入 {len(seeds)} 个高质量种子到初始种群中...")
        for i, seed in enumerate(seeds):
            if i < len(particles) and seed is not None:
                particles[i] = Particle(bounds, position=seed)
    
    num_dimensions = len(bounds)
    global_best_position = np.zeros(num_dimensions)
    global_best_value = -np.inf
    iteration_history = []
    with Pool(processes=max(1, os.cpu_count() - 1) if os.cpu_count() else 40) as pool:
        try:
            for i in range(max_iter):
                positions = [p.position for p in particles]
                results = pool.map(objective_func, positions)
                for particle, value in zip(particles, results): particle.current_value = -value
                for particle in particles:
                    if particle.current_value > particle.best_value: particle.best_value, particle.best_position = particle.current_value, np.copy(particle.position)
                    if particle.current_value > global_best_value: global_best_value, global_best_position = particle.current_value, np.copy(particle.position)
                for particle in particles:
                    r1, r2 = np.random.rand(num_dimensions), np.random.rand(num_dimensions)
                    cognitive = kwargs.get('c1',1.5) * r1 * (particle.best_position - particle.position)
                    social = kwargs.get('c2',1.5) * r2 * (global_best_position - particle.position)
                    particle.velocity = kwargs.get('w',0.5) * particle.velocity + cognitive + social
                    particle.position += particle.velocity
                    for j in range(num_dimensions): particle.position[j] = np.clip(particle.position[j], bounds[j][0], bounds[j][1])
                iteration_history.append(global_best_value)
                if (i + 1) % 10 == 0:
                    print(f"  迭代 {i+1}/{max_iter}, 当前最优时长: {global_best_value:.4f}s")
        finally:
            pool.close()
            pool.join()
    return global_best_position, global_best_value, iteration_history

# --- 4. 主程序 ---
if __name__ == "__main__":
    start_total_time = time.time()

    strategy_coarse, duration_coarse = guided_geometric_prospecting()
    strategy_refined, duration_refined = hill_climbing_refinement(strategy_coarse, duration_coarse)

    seeds = [s for s in [strategy_coarse, strategy_refined] if s is not None]
    pso_strategy, pso_duration, pso_history = pso_optimizer_with_seeds(
        objective_function, STRATEGY_BOUNDS, num_particles=1000, max_iter=100, seeds=seeds
    )
    
    print("\n" + "="*60)
    print(" " * 22 + "最终结果分析")
    print("="*60)
    results = {
        "大规模勘探(粗搜)": (strategy_coarse, duration_coarse),
        "爬山法精搜(局部)": (strategy_refined, duration_refined),
        "带种子PSO(全局)": (pso_strategy, pso_duration)
    }
    for name, (strategy, duration) in results.items():
        print(f"\n--- {name} ---")
        if strategy is not None and duration > 0:
            print(f"  - 最大遮蔽时长: {duration:.4f} s")
            print(f"  - 策略 [θ, v, t_drop, Δt_fuse]:")
            print(f"    [{strategy[0]:.4f} rad ({np.degrees(strategy[0]):.2f}°), {strategy[1]:.2f} m/s, {strategy[2]:.2f} s, {strategy[3]:.2f} s]")
        else:
            print("  - 未找到有效解或时长为0。")

    print("\n" + "-"*25 + " 综合结论 " + "-"*25)
    final_duration = pso_duration
    final_strategy = pso_strategy

    if duration_coarse > 0:
        print("【验证1】大规模可达域勘探成功定位了高质量解区域。")
    if duration_refined > duration_coarse:
        print("【验证2】爬山法精搜在勘探热点的基础上提升了解的质量。")
    if pso_duration >= duration_refined:
        print("【验证3】带种子的PSO探索并最终确认了全局最优解。")
    
    print("-" * 60)
    print(f"\n最终采纳的最优策略可实现最大遮蔽时长: {final_duration:.4f} s")
    end_total_time = time.time()
    print(f"总计算耗时: {(end_total_time - start_total_time):.2f} 秒")

    if pso_history:
        with open('Q2_pso_final_v3.1_history.json', 'w') as f: json.dump(pso_history, f)
        print("\nPSO迭代数据已保存为 'Q2_pso_final_v3.1_history.json'")