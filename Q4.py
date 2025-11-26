# -*- coding: utf-8 -*-
"""
问题四：三机协同最优策略求解 (终极版 - SA + Hybrid PSO)

本代码是自适应进化版的最终形态，集成了两种顶级元启发式算法，
旨在征服极其复杂和陡峭的优化地形。

最终工作流:
1.  **阶段一 - 自适应勘探**: (保持不变) 使用精英引导和Lévy飞行进行
    大规模、高质量的初步搜索，为记忆库提供坚实基础。

2.  **阶段二 - 模拟退火 (Simulated Annealing)**:
    -   用模拟退火代替爬山算法。SA能够以一定概率接受“更差”的解，
      使其具备强大的跳出局部最优的能力，非常适合本题的陡峭地形。
    -   将从记忆库中找到的最优解作为起点，进行深度、智能的局部优化。

3.  **阶段三 - 混合Lévy飞行PSO**:
    -   PSO被增强为混合模型。大部分粒子进行标准PSO更新以精炼解，
      一小部分粒子则执行Lévy飞行，作为“全局侦察兵”，从当前最优解
      出发进行长距离跳跃，探索全新的可能性。
"""

import numpy as np
import time
import os
import json
import math
from multiprocessing import Pool, cpu_count
import pandas as pd
from tqdm import tqdm
from datetime import datetime

# --- 1. 统一建模框架与常量 (省略) ---
G = 9.80665; V_MISSILE = 300.0; V_CLOUD_SINK = 3.0; R_CLOUD = 10.0; R_CLOUD_SQ = R_CLOUD**2; T_SMOKE_EFFECTIVE = 20.0; DT = 0.01
P_UAV_INITIAL_POSITIONS = {1: np.array([17800.,0.,1800.]), 2: np.array([12000.,1400.,1400.]), 3: np.array([6000.,-3000.,700.])}
P_M1_0 = np.array([20000.,0.,2000.]); P_TARGET_FAKE = np.array([0.,0.,0.]); TARGET_KEY_POINTS = [np.array([0.,200.,0.]), np.array([0.,200.,5.]), np.array([0.,200.,10.])]
V_M1_VEC = V_MISSILE * (P_TARGET_FAKE - P_M1_0) / np.linalg.norm(P_TARGET_FAKE - P_M1_0); T_MISSILE_ARRIVAL = np.linalg.norm(P_TARGET_FAKE - P_M1_0) / V_MISSILE
print("正在预计算导弹轨迹..."); _time_points = np.arange(0, T_MISSILE_ARRIVAL + 5.01, DT); MISSILE_TRAJ = {round(t, 2): P_M1_0 + V_M1_VEC * t for t in _time_points}; print(f"轨迹预计算完成。")

# --- 2. 核心函数 (省略) ---
def is_segment_sphere_intersect(p1, p2, sphere_center, sphere_radius_sq):
    line_vec = p2 - p1; point_vec = sphere_center - p1; line_len_sq = np.dot(line_vec, line_vec)
    if line_len_sq < 1e-9: return np.dot(point_vec, point_vec) <= sphere_radius_sq
    t_proj = np.clip(np.dot(point_vec, line_vec) / line_len_sq, 0.0, 1.0)
    return np.sum((sphere_center - (p1 + t_proj * line_vec))**2) <= sphere_radius_sq

def get_coverage_time_points_single_bomb(uav_id, uav_params, bomb_params):
    theta, v_uav = uav_params; t_drop, delta_t_fuse = bomb_params; p_uav_0 = P_UAV_INITIAL_POSITIONS[uav_id]
    v_uav_vec = v_uav * np.array([np.cos(theta), np.sin(theta), 0.]); p_drop = p_uav_0 + v_uav_vec * t_drop
    p_detonate = p_drop + v_uav_vec * delta_t_fuse + np.array([0, 0, -0.5 * G * delta_t_fuse**2]); t_detonate = t_drop + delta_t_fuse
    if p_detonate[2] < -50 or t_detonate > T_MISSILE_ARRIVAL + 5: return set()
    covered_time_points = set()
    for i in range(int(t_detonate / DT), int((t_detonate + T_SMOKE_EFFECTIVE) / DT) + 1):
        current_time = round(i * DT, 2);
        if current_time > T_MISSILE_ARRIVAL + 2.0: break
        p_m_current = MISSILE_TRAJ.get(current_time)
        if p_m_current is None: continue
        p_cloud_center = p_detonate - np.array([0., 0., V_CLOUD_SINK * (current_time - t_detonate)])
        if all(is_segment_sphere_intersect(p_m_current, pt, p_cloud_center, R_CLOUD_SQ) for pt in TARGET_KEY_POINTS): covered_time_points.add(current_time)
    return covered_time_points

def calculate_bomb_kinematics(uav_id, theta, v_uav, t_drop, delta_t_fuse):
    p_uav_0 = P_UAV_INITIAL_POSITIONS[uav_id]; v_uav_vec = v_uav * np.array([np.cos(theta), np.sin(theta), 0.])
    p_drop = p_uav_0 + v_uav_vec * t_drop; p_detonate = p_drop + v_uav_vec * delta_t_fuse + np.array([0, 0, -0.5 * G * delta_t_fuse**2])
    return p_drop, p_detonate

def format_time_intervals(time_points):
    if not time_points: return "无"; sorted_times = sorted(list(time_points)); intervals, start_interval = [], sorted_times[0]
    for i in range(1, len(sorted_times)):
        if abs(sorted_times[i] - sorted_times[i-1] - DT) > 1e-5:
            intervals.append(f"[{start_interval:.2f}s, {sorted_times[i-1]:.2f}s]"); start_interval = sorted_times[i]
    intervals.append(f"[{start_interval:.2f}s, {sorted_times[-1]:.2f}s]"); return ", ".join(intervals)

# --- 3. 记忆库管理 (省略) ---
MEMORY_FILE = 'strategy_memory.json'; MEMORY_CAPACITY = 500
def load_memory():
    if not os.path.exists(MEMORY_FILE): return []
    with open(MEMORY_FILE, 'r') as f:
        try: return json.load(f)
        except json.JSONDecodeError: return []
def save_memory(memory):
    unique_memory = list({tuple(item['strategy']): item for item in sorted(memory, key=lambda x: x['duration'], reverse=True)}.values())
    with open(MEMORY_FILE, 'w') as f: json.dump(unique_memory[:MEMORY_CAPACITY], f, indent=4)
    print(f"\n策略记忆库已更新并保存。当前容量: {len(unique_memory[:MEMORY_CAPACITY])}/{MEMORY_CAPACITY}")

# --- 4. 终极版优化器 ---
class UltimateOptimizer:
    def __init__(self, objective_func, bounds, memory):
        self.objective_func = objective_func
        self.bounds = np.array(bounds); self.num_dimensions = len(self.bounds)
        self.memory = memory; self.scale = self.bounds[:, 1] - self.bounds[:, 0]
    
    # ... (stage1_adaptive_prospecting, _get_levy_flight_step, _calculate_elite_centroid - from previous version, slightly adapted)
    def _get_levy_flight_step(self, beta=1.5):
        sigma_u = (math.gamma(1 + beta) * np.sin(np.pi * beta / 2) / (math.gamma((1 + beta) / 2) * beta * 2**((beta - 1) / 2)))**(1 / beta)
        u = np.random.normal(0, sigma_u, self.num_dimensions); v = np.random.normal(0, 1, self.num_dimensions)
        return u / (np.abs(v)**(1 / beta))
    def _calculate_elite_centroid(self, elite_count=20):
        if not self.memory: return None
        elites = self.memory[:elite_count]; strategies = np.array([e['strategy'] for e in elites]); durations = np.array([e['duration'] for e in elites])
        weights = durations / np.sum(durations) if np.sum(durations) > 0 else np.full(len(elites), 1/len(elites)); return np.dot(weights, strategies)
    def stage1_adaptive_prospecting(self, n_points, elite_guided_ratio=0.5, levy_ratio=0.3):
        print(f"\n--- 阶段一: {self.num_dimensions}维自适应勘探 ---"); n_elite = int(n_points * elite_guided_ratio); n_levy = int(n_points * levy_ratio)
        strategies, centroid = [], self._calculate_elite_centroid()
        if centroid is not None and n_elite > 0:
            print(f"  生成 {n_elite} 个精英引导点...");
            for _ in range(n_elite): strategies.append(np.clip( (self.bounds[:,0] + np.random.rand(self.num_dimensions)*self.scale) + np.random.rand() * (centroid - (self.bounds[:,0] + np.random.rand(self.num_dimensions)*self.scale)) + np.random.normal(0, 0.02*self.scale), self.bounds[:,0], self.bounds[:,1]).tolist())
        if self.memory and n_levy > 0:
            print(f"  生成 {n_levy} 个Lévy飞行点..."); base_strategy = np.array(self.memory[np.random.randint(min(len(self.memory), 10))]['strategy'])
            for _ in range(n_levy): strategies.append(np.clip(base_strategy + 0.01 * self._get_levy_flight_step() * self.scale, self.bounds[:,0], self.bounds[:,1]).tolist())
        print(f"  生成 {n_points - len(strategies)} 个纯随机点...");
        for _ in range(n_points - len(strategies)): strategies.append((self.bounds[:, 0] + np.random.rand(self.num_dimensions) * self.scale).tolist())
        with Pool(processes=max(1, cpu_count())) as pool: results = list(tqdm(pool.imap(self.objective_func, strategies), total=len(strategies), desc="自适应勘探"))
        newly_found = [{"duration": -res, "strategy": strat, "source": "AdaptiveProspecting", "timestamp": datetime.now().isoformat()} for strat, res in zip(strategies, results) if -res > 0.1]; self.memory.extend(newly_found); save_memory(self.memory); print("  勘探完成。")

    def stage2_simulated_annealing(self, initial_temp=1.0, final_temp=1e-3, cooling_rate=0.99, max_iter=20000):
        print(f"\n--- 阶段二: 模拟退火 (Simulated Annealing) 精炼 ---");
        if not self.memory: print("  记忆库为空，跳过SA。"); return self.get_best_from_memory()
        
        current_strategy, best_duration = self.get_best_from_memory(); current_duration = best_duration;
        best_strategy = np.array(current_strategy); current_strategy = np.array(current_strategy)
        
        print(f"  从记忆库最优解 ({best_duration:.4f}s) 开始退火...")
        temp = initial_temp; step_sizes = self.scale * 0.02

        for i in tqdm(range(max_iter), desc="模拟退火进度"):
            neighbor = np.clip(current_strategy + np.random.normal(0, step_sizes), self.bounds[:, 0], self.bounds[:, 1])
            neighbor_duration = -self.objective_func(neighbor.tolist())
            
            if neighbor_duration > best_duration:
                best_duration, best_strategy = neighbor_duration, neighbor.copy(); current_strategy, current_duration = neighbor.copy(), neighbor_duration
                self.memory.append({"duration": best_duration, "strategy": best_strategy.tolist(), "source": "SimulatedAnnealing", "timestamp": datetime.now().isoformat()})
            else:
                delta = neighbor_duration - current_duration
                if np.random.rand() < math.exp(delta / temp):
                    current_strategy, current_duration = neighbor.copy(), neighbor_duration
            
            temp *= cooling_rate
            if temp < final_temp: print(f"\n  温度已冷却至阈值，退火过程结束。"); break
        
        save_memory(self.memory); print(f"  模拟退火完成，最优时长: {best_duration:.4f}s"); return best_strategy.tolist(), best_duration

    def stage3_hybrid_pso_refinement(self, num_particles=200, max_iter=100, levy_prob=0.1):
        print(f"\n--- 阶段三: 混合Lévy飞行PSO最终抛光 ---");
        if not self.memory: print("  记忆库为空，跳过PSO。"); return self.get_best_from_memory()
        
        seed_strategy, gbest_val_duration = self.get_best_from_memory(); gbest_pos = np.array(seed_strategy)
        
        print(f"  以SA找到的最优解 ({gbest_val_duration:.4f}s) 作为精英种子启动PSO...")
        w, c1, c2 = 0.5, 1.5, 1.5
        particles_pos = np.array([np.clip(gbest_pos + np.random.normal(0, self.scale * 0.1), self.bounds[:,0], self.bounds[:,1]) for _ in range(num_particles)])
        particles_pos[0] = gbest_pos; particles_vel = np.zeros_like(particles_pos)
        
        pbest_pos = particles_pos.copy()
        with Pool(processes=max(1, cpu_count())) as pool: pbest_val = np.array(list(pool.map(self.objective_func, [p for p in pbest_pos])))
        
        gbest_val = min(pbest_val)
        
        for i in tqdm(range(max_iter), desc="混合PSO进度"):
            with Pool(processes=max(1, cpu_count())) as pool: current_vals = np.array(list(pool.map(self.objective_func, [p for p in particles_pos])))
            
            update_mask = current_vals < pbest_val
            pbest_pos[update_mask], pbest_val[update_mask] = particles_pos[update_mask], current_vals[update_mask]
            
            if min(pbest_val) < gbest_val:
                gbest_val_idx = np.argmin(pbest_val); gbest_val, gbest_pos = pbest_val[gbest_val_idx], pbest_pos[gbest_val_idx].copy()
                tqdm.write(f"  (PSO Iter {i+1}) 发现新高点: {-gbest_val:.4f}s")
                self.memory.append({"duration": -gbest_val, "strategy": gbest_pos.tolist(), "source": "HybridPSO", "timestamp": datetime.now().isoformat()})

            r1, r2 = np.random.rand(num_particles, self.num_dimensions), np.random.rand(num_particles, self.num_dimensions)
            
            # Hybrid Update Rule
            is_levy = np.random.rand(num_particles) < levy_prob
            # Standard PSO update
            particles_vel[~is_levy] = w * particles_vel[~is_levy] + c1 * r1[~is_levy] * (pbest_pos[~is_levy] - particles_pos[~is_levy]) + c2 * r2[~is_levy] * (gbest_pos - particles_pos[~is_levy])
            particles_pos[~is_levy] += particles_vel[~is_levy]
            # Lévy Flight update
            for p_idx in np.where(is_levy)[0]:
                particles_pos[p_idx] = gbest_pos + 0.01 * self._get_levy_flight_step() * self.scale
                
            particles_pos = np.clip(particles_pos, self.bounds[:,0], self.bounds[:,1])

        save_memory(self.memory); return gbest_pos.tolist(), -gbest_val

    def get_best_from_memory(self): return (self.memory[0]['strategy'], self.memory[0]['duration']) if self.memory else (None, 0.0)

# --- 5. 主程序 ---
STRATEGY_FY1_ORACLE = [np.radians(6.76), 140.00, 0.01, 0.72]
print(f"已加载FY1锚点: {STRATEGY_FY1_ORACLE}"); theta1, v1, t1, d1 = STRATEGY_FY1_ORACLE
covered_points_fy1_fixed = get_coverage_time_points_single_bomb(1, [theta1, v1], [t1, d1])
print(f"FY1锚点独立遮蔽时长: {len(covered_points_fy1_fixed)*DT:.4f}s")
def objective_fy2_fy3_synergy(params_8d):
    theta2, v2, t2, d2, theta3, v3, t3, d3 = params_8d; points2 = get_coverage_time_points_single_bomb(2, [theta2, v2], [t2, d2]); points3 = get_coverage_time_points_single_bomb(3, [theta3, v3], [t3, d3])
    return -len(covered_points_fy1_fixed.union(points2, points3)) * DT
BOUNDS_FY2_FY3_8D_WIDE = [[0, 2*np.pi], [70, 140], [0.01, 60], [0.01, 20], [0, 2*np.pi], [70, 140], [0.01, 65], [0.01, 20]]

if __name__ == "__main__":
    start_time = time.time(); strategy_memory = load_memory()
    print(f"加载策略记忆库，含 {len(strategy_memory)} 条策略。全局最优: {strategy_memory[0]['duration']:.4f}s" if strategy_memory else "记忆库为空。")
    optimizer = UltimateOptimizer(objective_fy2_fy3_synergy, BOUNDS_FY2_FY3_8D_WIDE, strategy_memory)
    optimizer.stage1_adaptive_prospecting(n_points=100000)
    final_strategy, final_duration = optimizer.stage2_simulated_annealing()
    final_strategy, final_duration = optimizer.stage3_hybrid_pso_refinement(num_particles=500, max_iter=100)

    if not final_strategy: print("\n错误：未能找到任何有效的协同策略。"); exit()
    print("\n" + "="*60 + "\n" + " " * 18 + "问题四 最终协同策略分析" + "\n" + "="*60)
    theta2, v2, t2, d2, theta3, v3, t3, d3 = final_strategy
    points2 = get_coverage_time_points_single_bomb(2, [theta2, v2], [t2, d2]); points3 = get_coverage_time_points_single_bomb(3, [theta3, v3], [t3, d3])
    print(f"最终采纳的最优策略可实现最大协同遮蔽时长: {final_duration:.4f} s\n")
    print("--- 各无人机独立贡献与协同效果分析 ---")
    print(f"  FY1 (锚点): 独立时长 = {len(covered_points_fy1_fixed)*DT:.4f}s, 遮蔽区间: {format_time_intervals(covered_points_fy1_fixed)}")
    print(f"  FY2 (支援): 独立时长 = {len(points2)*DT:.4f}s, 遮蔽区间: {format_time_intervals(points2)}")
    print(f"  FY3 (支援): 独立时长 = {len(points3)*DT:.4f}s, 遮蔽区间: {format_time_intervals(points3)}")
    p_drop1, p_det1 = calculate_bomb_kinematics(1, theta1, v1, t1, d1); p_drop2, p_det2 = calculate_bomb_kinematics(2, theta2, v2, t2, d2); p_drop3, p_det3 = calculate_bomb_kinematics(3, theta3, v3, t3, d3)
    result_df = pd.DataFrame({'无人机编号': ['FY1', 'FY2', 'FY3'], '无人机运动方向 (度)': [np.degrees(theta1), np.degrees(theta2), np.degrees(theta3)], '无人机运动速度 (m/s)': [v1, v2, v3], '烟幕干扰弹投放点的x坐标 (m)': [p_drop1[0],p_drop2[0],p_drop3[0]], '烟幕干扰弹投放点的y坐标 (m)': [p_drop1[1],p_drop2[1],p_drop3[1]], '烟幕干扰弹投放点的z坐标 (m)': [p_drop1[2],p_drop2[2],p_drop3[2]], '烟幕干扰弹起爆点的x坐标 (m)': [p_det1[0],p_det2[0],p_det3[0]], '烟幕干扰弹起爆点的y坐标 (m)': [p_det1[1],p_det2[1],p_det3[1]], '烟幕干扰弹起爆点的z坐标 (m)': [p_det1[2],p_det2[2],p_det3[2]], '单弹有效干扰时长 (s)': [len(covered_points_fy1_fixed)*DT, len(points2)*DT, len(points3)*DT]})
    result_df.to_excel('result2.xlsx', index=False, float_format="%.4f"); print(f"\n结果已成功保存到文件: result2.xlsx")
    print(f"\n总计算耗时: {(time.time() - start_time):.2f} 秒")