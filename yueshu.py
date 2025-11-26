import numpy as np

# --- 1. 定义常量和初始位置 ---
UAV_POS = {
    1: np.array([17800.0, 0.0, 1800.0]),
    2: np.array([12000.0, 1400.0, 1400.0]),
    3: np.array([6000.0, -3000.0, 700.0]),
    4: np.array([11000.0, 2000.0, 1800.0]),
    5: np.array([13000.0, -2000.0, 1300.0])
}
MISSILE_POS = {
    1: np.array([20000.0, 0.0, 2000.0]),
    2: np.array([19000.0, 600.0, 2100.0]),
    3: np.array([18000.0, -600.0, 1900.0])
}
FAKE_TARGET_POS = np.array([0.0, 0.0, 0.0])
V_MISSILE = 300.0
MAX_UAV_SPEED = 140.0

# --- 2. 重新计算关键拦截区 (基于威胁时间) ---
CRITICAL_TIMES = {1: 66.0, 2: 63.0, 3: 60.0}
interception_zones = {}

for m_id, p_start in MISSILE_POS.items():
    v_vec = (FAKE_TARGET_POS - p_start) / np.linalg.norm(FAKE_TARGET_POS - p_start) * V_MISSILE
    intercept_pos = p_start + v_vec * CRITICAL_TIMES[m_id]
    interception_zones[m_id] = intercept_pos

print("--- 修正后的关键拦截区坐标 (基于威胁时间) ---")
for m_id, pos in interception_zones.items():
    print(f"M{m_id} @ t={CRITICAL_TIMES[m_id]}s: (x={pos[0]:.1f}, y={pos[1]:.1f}, z={pos[2]:.1f})")

# --- 3. 重新计算每架无人机的最短反应时间 ---
response_times = {}
print("\n--- 各无人机最短反应时间 (秒) ---")
print(f"{'UAV':<5}{'vs M1 Zone':<15}{'vs M2 Zone':<15}{'vs M3 Zone':<15}")
print("-" * 50)
for uav_id, uav_p0 in UAV_POS.items():
    response_times[uav_id] = {}
    print(f"FY{uav_id:<4}", end="")
    for m_id, intercept_p in interception_zones.items():
        dist_2d = np.linalg.norm(uav_p0[:2] - intercept_p[:2])
        time_to_intercept = dist_2d / MAX_UAV_SPEED
        response_times[uav_id][m_id] = time_to_intercept
        print(f"{time_to_intercept:<15.2f}", end="")
    print()
