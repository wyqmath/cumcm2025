# -*- coding: utf-8 -*-
"""
数学建模问题一：高精度仿真与模型验证 (最终优化版)

优化记录:
1. [代码可读性] 引入 Strategy 数据类来管理决策变量，避免使用"魔术索引" X[0], X[1]...
2. [计算性能] 对核心几何判定逻辑进行向量化(Vectorization)，
   利用NumPy广播机制替代Python for循环，大幅提升高频调用时的计算效率。
   这对于后续问题中将此函数作为优化算法的目标函数至关重要。
"""
import numpy as np
import time
from dataclasses import dataclass

# --- 1. 统一建模框架：常量与配置 ---
# [优化1] 使用数据类封装策略，提高可读性
@dataclass
class Strategy:
    theta: float  # 无人机飞行方向与x轴正向夹角 (rad)
    v: float      # 无人机飞行速度 (m/s)
    t_drop: float # 弹药投放时间 (s)
    delta_t_fuse: float # 引信延时 (s)

# 物理常量
G = 9.80665

# 场景参数
V_MISSILE = 300.0
V_CLOUD_SINK = 3.0
R_CLOUD = 10.0
T_SMOKE_EFFECTIVE = 20.0
R_CLOUD_SQ = R_CLOUD**2 # 预计算半径的平方，避免循环内开方

# 位置与目标
P_M1_0 = np.array([20000., 0., 2000.])
P_FY1_0 = np.array([17800., 0., 1800.])
P_TARGET_FAKE = np.array([0., 0., 0.])
TARGET_KEY_POINTS = np.array([ # 转换为NumPy数组以支持向量化
    [0., 200., 0.],
    [0., 200., 5.],
    [0., 200., 10.]
])

# --- 2. 核心几何判定函数 (向量化版本) ---
def are_segments_sphere_intersecting(p1, p2_array, sphere_center, sphere_radius_sq):
    """
    [优化2] 向量化版本：判断单个点p1到多个点p2_array的线段是否与球体相交。
    
    Args:
        p1 (np.array): 单个线段起点 (shape: (3,))
        p2_array (np.array): 多个线段终点 (shape: (N, 3))
        sphere_center (np.array): 球心位置 (shape: (3,))
        sphere_radius_sq (float): 球体半径的平方
    
    Returns:
        np.array: 布尔数组，表示每条线段是否相交 (shape: (N,))
    """
    line_vecs = p2_array - p1
    point_vecs = sphere_center - p1
    
    line_len_sq = np.sum(line_vecs**2, axis=1)
    
    # 避免除以零
    line_len_sq[line_len_sq == 0] = 1e-9
    
    # 投影计算
    t_proj = np.sum(point_vecs * line_vecs, axis=1) / line_len_sq
    t_proj = np.clip(t_proj, 0.0, 1.0) # 将投影限制在线段内部 [0, 1]
    
    # 找到最近点并计算距离平方
    closest_points = p1 + t_proj[:, np.newaxis] * line_vecs
    distance_sq = np.sum((sphere_center - closest_points)**2, axis=1)
    
    return distance_sq <= sphere_radius_sq

# --- 3. 通用核心仿真函数 ---
def calculate_coverage_duration(strategy: Strategy, p_fy0, p_m0, p_missile_aim, target_points, sim_dt=0.01):
    """
    使用向量化计算单枚烟幕弹在给定策略下的总遮蔽时长。
    """
    # 运动学解析
    v_m_vec = V_MISSILE * (p_missile_aim - p_m0) / np.linalg.norm(p_missile_aim - p_m0)
    v_fy_vec = strategy.v * np.array([np.cos(strategy.theta), np.sin(strategy.theta), 0.])
    
    # 关键事件计算
    p_drop = p_fy0 + v_fy_vec * strategy.t_drop
    displacement_fuse = np.array([
        v_fy_vec[0] * strategy.delta_t_fuse,
        v_fy_vec[1] * strategy.delta_t_fuse,
        -0.5 * G * strategy.delta_t_fuse**2
    ])
    p_detonate = p_drop + displacement_fuse

    # 离散时间仿真
    total_effective_duration = 0.0
    t_detonate = strategy.t_drop + strategy.delta_t_fuse
    t_start_sim = t_detonate
    t_end_sim = t_detonate + T_SMOKE_EFFECTIVE

    t_missile_arrival = np.linalg.norm(p_missile_aim - p_m0) / V_MISSILE
    if t_start_sim > t_missile_arrival: return 0.0
    
    current_time = t_start_sim
    while current_time <= t_end_sim:
        if current_time > t_missile_arrival + 1.0: break

        p_m_current = p_m0 + v_m_vec * current_time
        time_since_detonate = current_time - t_detonate
        p_cloud_center_current = p_detonate - np.array([0., 0., V_CLOUD_SINK * time_since_detonate])
        
        # [优化2] 调用向量化函数，一次性判断所有关键点
        intersections = are_segments_sphere_intersecting(
            p_m_current, target_points, p_cloud_center_current, R_CLOUD_SQ
        )
        
        # 只有所有点都被遮蔽才算成功
        if np.all(intersections):
            total_effective_duration += sim_dt
        
        current_time += sim_dt
            
    return total_effective_duration

# --- 4. 主程序：问题一求解与模型验证 ---
if __name__ == "__main__":
    print("="*60)
    print("问题一：高精度仿真与模型验证 (最终优化版)")
    print("="*60)
    
    # [优化1] 使用Strategy类来定义策略
    direction_to_fake_target = P_TARGET_FAKE - P_FY1_0
    q1_strategy = Strategy(
        theta=np.arctan2(direction_to_fake_target[1], direction_to_fake_target[0]),
        v=120.0,
        t_drop=1.5,
        delta_t_fuse=3.6
    )
    
    print("\n[PART 1] 求解问题一特定场景...\n")
    print(f"问题一给定策略: {q1_strategy}")

    start_time = time.time()
    final_duration = calculate_coverage_duration(q1_strategy, P_FY1_0, P_M1_0, P_TARGET_FAKE, TARGET_KEY_POINTS, sim_dt=0.01)
    end_time = time.time()
    
    print("\n" + "-"*20 + " 最终结果 " + "-"*20)
    print(f"有效遮蔽时长: {final_duration:.4f} s")
    print(f"计算耗时: {end_time - start_time:.4f} s")
    print("-"*52)

    print("\n[PART 2] 模型验证与敏感性分析...\n")
    print("--- 2.1 仿真步长(dt)敏感性分析 ---")
    dts_to_test = [0.1, 0.05, 0.01, 0.005, 0.001]
    for dt_val in dts_to_test:
        duration = calculate_coverage_duration(q1_strategy, P_FY1_0, P_M1_0, P_TARGET_FAKE, TARGET_KEY_POINTS, sim_dt=dt_val)
        print(f"  dt = {dt_val:<7}: 遮蔽时长 = {duration:.4f} s")
    print("  结论: 当 dt <= 0.01s 时，结果趋于稳定。\n")

    print("--- 2.2 真目标几何模型对比分析 (dt=0.01s) ---")
    target_center_point_model = np.array([[0., 200., 5.]])
    duration_center_model = calculate_coverage_duration(q1_strategy, P_FY1_0, P_M1_0, P_TARGET_FAKE, target_center_point_model, sim_dt=0.01)
    print(f"  使用'中心点'模型:   遮蔽时长 = {duration_center_model:.4f} s")
    
    duration_key_points_model = final_duration
    print(f"  使用'三关键点'模型: 遮蔽时长 = {duration_key_points_model:.4f} s")
    
    diff = duration_center_model - duration_key_points_model
    print(f"  结论: '三关键点模型'的遮蔽条件更苛刻，时长减少 {diff:.4f}s。\n")
    
    print("="*60)
    print("分析结束: 模型已优化，准备用于后续问题求解。")
    print("="*60)