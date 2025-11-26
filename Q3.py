# -*- coding: utf-8 -*-
"""
问题三：最优三弹协同策略求解 (最终版 - 7维优化 - 固定t_drop1)

本代码为根据用户最终指示优化的版本，核心改动：
1.  固定第一枚弹的投放时间 t_drop1 = 0.01s，不再进行优化。
2.  问题降维至7维，集中算力优化剩余7个关键参数。
3.  采用三阶段求解流程：勘探 -> 爬山 -> PSO。
4.  聚焦于用户指定的热点搜索空间（速度85-95m/s，角度3-10°）。
5.  新增功能：记录详细的迭代优化曲线，并保存为JSON文件。
6.  新增功能：按照用户指定的格式，计算详细坐标并输出到result.xlsx。
7.  最终修正：在result.xlsx中，为每一枚烟幕弹单独计算并列出其独立的有效干扰时长。
"""

import numpy as np
import time
import os
from multiprocessing import Pool, cpu_count
import pandas as pd
import json

# --- 1. 统一建模框架：常量与初始条件 ---
G = 9.80665
V_MISSILE = 300.0
V_CLOUD_SINK = 3.0
R_CLOUD = 10.0
R_CLOUD_SQ = R_CLOUD**2
T_SMOKE_EFFECTIVE = 20.0
DT = 0.01
T_DROP1_FIXED = 0.01

P_M1_0 = np.array([20000., 0., 2000.])
P_FY1_0 = np.array([17800., 0., 1800.])
P_TARGET_FAKE = np.array([0., 0., 0.])
TARGET_KEY_POINTS = [
    np.array([0., 200., 0.]),
    np.array([0., 200., 5.]),
    np.array([0., 200., 10.])
]

V_M1_VEC = V_MISSILE * (P_TARGET_FAKE - P_M1_0) / np.linalg.norm(P_TARGET_FAKE - P_M1_0)
T_MISSILE_ARRIVAL = np.linalg.norm(P_TARGET_FAKE - P_M1_0) / V_MISSILE

print("正在预计算导弹轨迹...")
_time_points = np.arange(0, T_MISSILE_ARRIVAL + 5.01, DT)
MISSILE_TRAJECTORY = {round(t, 2): P_M1_0 + V_M1_VEC * t for t in _time_points}
print("轨迹预计算完成。")


# --- 2. 核心函数 (适配7维) ---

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

def get_coverage_time_points_single_bomb(uav_params, bomb_params):
    theta, v_uav = uav_params
    t_drop, delta_t_fuse = bomb_params

    v_fy_vec = v_uav * np.array([np.cos(theta), np.sin(theta), 0.])
    p_drop = P_FY1_0 + v_fy_vec * t_drop
    displacement_fuse = np.array([
        v_fy_vec[0] * delta_t_fuse,
        v_fy_vec[1] * delta_t_fuse,
        -0.5 * G * delta_t_fuse**2
    ])
    p_detonate = p_drop + displacement_fuse
    t_detonate = t_drop + delta_t_fuse

    if p_detonate[2] < -50 or t_detonate > T_MISSILE_ARRIVAL + 5:
        return set()

    covered_time_points = set()
    current_time = round(t_detonate, 2)
    end_time = round(t_detonate + T_SMOKE_EFFECTIVE, 2)

    while current_time <= end_time:
        if current_time > T_MISSILE_ARRIVAL + 2.0: break

        p_m_current = MISSILE_TRAJECTORY.get(current_time)
        if p_m_current is None:
            current_time = round(current_time + DT, 2)
            continue

        time_since_detonate = current_time - t_detonate
        p_cloud_center = p_detonate - np.array([0., 0., V_CLOUD_SINK * time_since_detonate])

        if all(is_segment_sphere_intersect(p_m_current, pt, p_cloud_center, R_CLOUD_SQ) for pt in TARGET_KEY_POINTS):
            covered_time_points.add(current_time)

        current_time = round(current_time + DT, 2)

    return covered_time_points

def check_feasibility_q3(params_7d):
    # 7D params: [theta, v, d1, t2, d2, t3, d3]
    t_drop2 = params_7d[3]
    t_drop3 = params_7d[5]
    if t_drop2 < T_DROP1_FIXED + 1.0 or t_drop3 < t_drop2 + 1.0: return False
    # Check if any delta_t or t_drop is too small (d1, t2, d2, t3, d3)
    if any(p < 0.01 for p in params_7d[2:]): return False
    return True

def calculate_total_coverage_q3(params_7d):
    if params_7d is None or not check_feasibility_q3(params_7d): return 0.0

    # Unpack 7D params and inject the fixed t_drop1
    theta, v_uav, delta_t_fuse1, t_drop2, delta_t_fuse2, t_drop3, delta_t_fuse3 = params_7d
    uav_params = [theta, v_uav]
    bombs = [
        [T_DROP1_FIXED, delta_t_fuse1], # Use fixed t_drop1
        [t_drop2, delta_t_fuse2],
        [t_drop3, delta_t_fuse3]
    ]

    all_covered_time_points = set()
    for bomb_param in bombs:
        points = get_coverage_time_points_single_bomb(uav_params, bomb_param)
        all_covered_time_points.update(points)

    return len(all_covered_time_points) * DT

def objective_function_q3(params_7d):
    return -calculate_total_coverage_q3(params_7d)

# --- 3. 7维求解器实现 ---
# Bounds for the 7 optimizable variables: [theta, v, d1, t2, d2, t3, d3]
STRATEGY_BOUNDS_Q3_7D_FOCUSED = [
    (np.radians(3), np.radians(10)), # theta: 3 to 10 degrees
    (95.0, 105.0),                    # v_uav: 85 to 95 m/s
    (0.01, 6.0),                      # delta_t_fuse1
    (T_DROP1_FIXED + 1.0, 5.0),     # t_drop2 (must be > 1.01)
    (0.01, 6.0),                      # delta_t_fuse2
    (T_DROP1_FIXED + 2.0, 7.0),     # t_drop3 (must be > 2.01)
    (0.01, 6.0)                       # delta_t_fuse3
]

def stage1_random_prospecting_q3(n_points=50000):
    print("\n" + "="*20 + " 阶段一: 7维空间聚焦勘探 (t1固定) " + "="*20)
    strategies = []
    print(f"在指定的热点区域内生成 {n_points} 个7维策略点...")
    for _ in range(n_points):
        params = [np.random.uniform(low, high) for low, high in STRATEGY_BOUNDS_Q3_7D_FOCUSED]
        # Enforce time separation constraint during generation
        params[3] = T_DROP1_FIXED + np.random.uniform(1.0, 2.0) # t_drop2
        params[5] = params[3] + np.random.uniform(1.0, 2.0)     # t_drop3
        strategies.append(params)

    print("开始并行评估策略点...")
    with Pool(processes=max(1, cpu_count())) as pool:
        results = pool.map(calculate_total_coverage_q3, strategies)

    best_duration = max(results) if results else 0.0
    best_strategy = strategies[results.index(best_duration)] if best_duration > 0 else None

    print(f"  勘探发现的最佳时长为: {best_duration:.4f}s")
    return best_strategy, best_duration

def stage2_hill_climbing_q3(initial_strategy, initial_duration):
    print("\n" + "="*20 + " 阶段二: 7维爬山算法精搜 (t1固定) " + "="*20)
    history = []
    if not initial_strategy:
        print("  勘探阶段未找到有效解，跳过爬山算法。")
        return initial_strategy, initial_duration, history

    current_strategy = np.array(initial_strategy)
    current_duration = initial_duration

    # Step sizes for 7 dimensions: [theta, v, d1, t2, d2, t3, d3]
    step_sizes = np.array([np.radians(0.05), 0.5, 0.05, 0.02, 0.05, 0.02, 0.05])

    no_improve_count = 0
    max_iterations = 50000

    print(f"  从 {current_duration:.4f}s 开始进行局部精搜...")
    for i in range(1, max_iterations + 1):
        move = np.random.normal(0, step_sizes)
        neighbor_strategy = current_strategy + move

        # Clipping and constraint handling for 7D vector
        for j in range(len(neighbor_strategy)):
            neighbor_strategy[j] = np.clip(neighbor_strategy[j], STRATEGY_BOUNDS_Q3_7D_FOCUSED[j][0], STRATEGY_BOUNDS_Q3_7D_FOCUSED[j][1])
        neighbor_strategy[3] = max(neighbor_strategy[3], T_DROP1_FIXED + 1.0)
        neighbor_strategy[5] = max(neighbor_strategy[5], neighbor_strategy[3] + 1.0)

        neighbor_duration = calculate_total_coverage_q3(neighbor_strategy)

        if neighbor_duration > current_duration:
            current_duration = neighbor_duration
            current_strategy = neighbor_strategy
            no_improve_count = 0
            print(f"    (Iter {i}) 爬山法发现更优点: 时长 = {current_duration:.4f}s")
        else:
            no_improve_count += 1

        if i % 50 == 0:
            history.append(current_duration)

        if no_improve_count >= 2000:
            print(f"    在第 {i} 次迭代时，已连续 {no_improve_count} 次无改进，提前停止。")
            break

    print(f"  爬山法精搜完成，最终时长: {current_duration:.4f}s")
    return current_strategy.tolist(), current_duration, history

def pso_optimizer_q3(objective_func, bounds, num_particles, max_iter, seed=None):
    print("\n" + "="*20 + " 阶段三: 7维PSO全局优化 (t1固定) " + "="*20)
    history = []
    w, c1, c2, num_dimensions = 0.5, 1.5, 1.5, 7

    particles_pos = np.array([np.random.uniform(low, high) for low, high in bounds] * num_particles).reshape(num_particles, num_dimensions)
    particles_vel = np.zeros_like(particles_pos)

    if seed:
        print("  注入爬山阶段找到的种子...")
        particles_pos[0] = np.array(seed)

    with Pool(processes=max(1, cpu_count())) as pool:
        pbest_val = np.array(pool.map(objective_func, [p for p in particles_pos]))
    pbest_pos = particles_pos.copy()
    gbest_val = np.min(pbest_val) if pbest_val.size > 0 else 0
    gbest_pos = pbest_pos[np.argmin(pbest_val)].copy() if gbest_val < 0 else None

    initial_best_duration = -gbest_val if gbest_pos is not None else 0.0
    print(f"  初始最优时长: {initial_best_duration:.4f}s")
    history.append(initial_best_duration)

    for i in range(max_iter):
        with Pool(processes=max(1, cpu_count())) as pool:
            current_vals = np.array(pool.map(objective_func, [p for p in particles_pos]))

        update_mask = current_vals < pbest_val
        pbest_pos[update_mask] = particles_pos[update_mask]
        pbest_val[update_mask] = current_vals[update_mask]

        if np.min(pbest_val) < gbest_val:
            gbest_val = np.min(pbest_val)
            gbest_pos = pbest_pos[np.argmin(pbest_val)].copy()

        history.append(-gbest_val)

        r1, r2 = np.random.rand(num_particles, num_dimensions), np.random.rand(num_particles, num_dimensions)
        particles_vel = w * particles_vel + c1 * r1 * (pbest_pos - particles_pos) + c2 * r2 * (gbest_pos - particles_pos)
        particles_pos += particles_vel

        for p_idx in range(num_particles):
            for dim in range(num_dimensions):
                particles_pos[p_idx, dim] = np.clip(particles_pos[p_idx, dim], bounds[dim][0], bounds[dim][1])
            particles_pos[p_idx, 3] = max(particles_pos[p_idx, 3], T_DROP1_FIXED + 1.0)
            particles_pos[p_idx, 5] = max(particles_pos[p_idx, 5], particles_pos[p_idx, 3] + 1.0)

        if (i + 1) % 5 == 0:
            print(f"  迭代 {i+1}/{max_iter}, 当前最优时长: {-gbest_val:.4f}s")

    return gbest_pos, -gbest_val, history

# --- 4. 辅助函数，用于计算坐标 ---
def calculate_bomb_kinematics(theta, v_uav, t_drop, delta_t_fuse):
    """根据策略参数计算投放点和起爆点坐标"""
    v_fy_vec = v_uav * np.array([np.cos(theta), np.sin(theta), 0.])
    p_drop = P_FY1_0 + v_fy_vec * t_drop
    displacement_fuse = np.array([
        v_fy_vec[0] * delta_t_fuse,
        v_fy_vec[1] * delta_t_fuse,
        -0.5 * G * delta_t_fuse**2
    ])
    p_detonate = p_drop + displacement_fuse
    return p_drop, p_detonate

# --- 5. 主程序 ---
if __name__ == "__main__":
    start_time = time.time()
    
    iteration_curve = []

    strategy_s1, duration_s1 = stage1_random_prospecting_q3(n_points=50000)
    if duration_s1 > 0:
        iteration_curve.append(duration_s1)

    strategy_s2, duration_s2, history_s2 = stage2_hill_climbing_q3(strategy_s1, duration_s1)
    iteration_curve.extend(history_s2)
    
    strategy_s3, duration_s3, history_s3 = pso_optimizer_q3(
        objective_function_q3,
        STRATEGY_BOUNDS_Q3_7D_FOCUSED,
        num_particles=200,
        max_iter=50,
        seed=strategy_s2
    )
    iteration_curve.extend(history_s3)

    results = {
        "阶段一：随机勘探": (strategy_s1, duration_s1),
        "阶段二：爬山精搜": (strategy_s2, duration_s2),
        "阶段三：PSO全局优化": (strategy_s3, duration_s3)
    }

    print("\n" + "="*60)
    print(" " * 15 + "问题三 最终结果分析 (7维优化 - t1固定)")
    print("="*60)
    
    best_stage_name = ""
    best_duration = -1.0
    best_strategy_7d = None

    for name, (strategy, duration) in results.items():
        print(f"\n--- {name} ---")
        if strategy is not None and duration is not None:
            print(f"  - 遮蔽时长: {duration:.4f} s")
            if duration > best_duration:
                best_duration = duration
                best_strategy_7d = strategy
                best_stage_name = name
        else:
            print("  - 未找到有效解。")

    if best_strategy_7d is None:
        print("\n错误：所有优化阶段均未能找到有效解。请检查搜索范围或物理模型。")
    else:
        print("\n" + "="*20 + " 最佳策略汇总 " + "="*20)
        print(f"最佳结果来源于【{best_stage_name}】阶段")
        print(f"最终采纳的最优策略可实现最大协同遮蔽时长: {best_duration:.4f} s")
        
        theta, v_uav, d1, t2, d2, t3, d3 = best_strategy_7d
        t1 = T_DROP1_FIXED
        
        # <--- 核心修改：为每一枚烟幕弹单独计算其有效干扰时长 --->
        print("\n正在为每一枚烟幕弹计算独立的干扰时长并生成 'result.xlsx'...")
        uav_params_final = [theta, v_uav]
        
        # 计算单弹1
        bomb1_params = [t1, d1]
        covered_points1 = get_coverage_time_points_single_bomb(uav_params_final, bomb1_params)
        duration_bomb1 = len(covered_points1) * DT
        
        # 计算单弹2
        bomb2_params = [t2, d2]
        covered_points2 = get_coverage_time_points_single_bomb(uav_params_final, bomb2_params)
        duration_bomb2 = len(covered_points2) * DT
        
        # 计算单弹3
        bomb3_params = [t3, d3]
        covered_points3 = get_coverage_time_points_single_bomb(uav_params_final, bomb3_params)
        duration_bomb3 = len(covered_points3) * DT

        print(f"  - 单弹1独立时长: {duration_bomb1:.2f}s, 单弹2独立时长: {duration_bomb2:.2f}s, 单弹3独立时长: {duration_bomb3:.2f}s")

        # 计算三枚弹的坐标
        p_drop1, p_detonate1 = calculate_bomb_kinematics(theta, v_uav, t1, d1)
        p_drop2, p_detonate2 = calculate_bomb_kinematics(theta, v_uav, t2, d2)
        p_drop3, p_detonate3 = calculate_bomb_kinematics(theta, v_uav, t3, d3)
        
        # 构建DataFrame
        result_df_detailed = pd.DataFrame({
            '无人机运动方向': [np.degrees(theta)] * 3,
            '无人机运动速度 (m/s)': [v_uav] * 3,
            '烟幕干扰弹编号': [1, 2, 3],
            '烟幕干扰弹投放点的x坐标 (m)': [p_drop1[0], p_drop2[0], p_drop3[0]],
            '烟幕干扰弹投放点的y坐标 (m)': [p_drop1[1], p_drop2[1], p_drop3[1]],
            '烟幕干扰弹投放点的z坐标 (m)': [p_drop1[2], p_drop2[2], p_drop3[2]],
            '烟幕干扰弹起爆点的x坐标 (m)': [p_detonate1[0], p_detonate2[0], p_detonate3[0]],
            '烟幕干扰弹起爆点的y坐标 (m)': [p_detonate1[1], p_detonate2[1], p_detonate3[1]],
            '烟幕干扰弹起爆点的z坐标 (m)': [p_detonate1[2], p_detonate2[2], p_detonate3[2]],
            '有效干扰时长 (s)': [duration_bomb1, duration_bomb2, duration_bomb3] # <--- 使用独立时长
        })
        
        output_filename = 'result.xlsx'
        result_df_detailed.to_excel(output_filename, index=False)
        print(f"结果已成功保存到文件: {output_filename}")
        
        with open('iteration_curve.json', 'w') as f:
            json.dump(iteration_curve, f)
        print("迭代曲线数据已成功保存到 iteration_curve.json")

    print(f"\n总计算耗时: {(time.time() - start_time):.2f} 秒")