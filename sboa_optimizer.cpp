// sboa_optimizer.cpp
// ------------------
// 最终战略版: 延长了核心的全局探索阶段，以打破局部最优，冲击更高性能。
// 编译指令:
// g++ -std=c++17 -O3 -fopenmp -o sboa_optimizer sboa_optimizer.cpp

#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <numeric>
#include <map>
#include <set>
#include <iomanip>
#include <fstream>
#include <chrono>
#include <omp.h>

// --- 1. 物理模型与常量定义 (无变化) ---
const double G = 9.80665;
const double V_MISSILE = 300.0;
const double V_CLOUD_SINK = 3.0;
const double R_CLOUD = 10.0;
const double R_CLOUD_SQ = R_CLOUD * R_CLOUD;
const double T_SMOKE_EFFECTIVE = 20.0;
const double DT = 0.01;
const double PI = 3.14159265358979323846;

struct Point3D { double x = 0.0, y = 0.0, z = 0.0; };
const std::map<int, Point3D> P_UAV_INITIAL_POSITIONS = {{1, {17800.0, 0.0, 1800.0}}, {2, {12000.0, 1400.0, 1400.0}}, {3, {6000.0, -3000.0, 700.0}}};
const Point3D P_M1_0 = {20000.0, 0.0, 2000.0};
const Point3D P_TARGET_FAKE = {0.0, 0.0, 0.0};
const std::vector<Point3D> TARGET_KEY_POINTS = {{0.0, 200.0, 0.0}, {0.0, 200.0, 5.0}, {0.0, 200.0, 10.0}};
std::map<double, Point3D> MISSILE_TRAJ;
double T_MISSILE_ARRIVAL;

// --- 2. 核心物理计算函数 (无变化) ---
void precompute_missile_trajectory() {
    std::cout << "正在预计算导弹轨迹..." << std::endl;
    double dx = P_TARGET_FAKE.x - P_M1_0.x, dy = P_TARGET_FAKE.y - P_M1_0.y, dz = P_TARGET_FAKE.z - P_M1_0.z;
    double dist = std::sqrt(dx*dx + dy*dy + dz*dz);
    T_MISSILE_ARRIVAL = dist / V_MISSILE;
    Point3D v_vec = {V_MISSILE * dx / dist, V_MISSILE * dy / dist, V_MISSILE * dz / dist};
    for (double t = 0; t <= T_MISSILE_ARRIVAL + 5.01; t += DT) {
        MISSILE_TRAJ[std::round(t * 100.0) / 100.0] = {P_M1_0.x + v_vec.x * t, P_M1_0.y + v_vec.y * t, P_M1_0.z + v_vec.z * t};
    }
    std::cout << "轨迹预计算完成。" << std::endl;
}

bool is_segment_sphere_intersect(const Point3D& p1, const Point3D& p2, const Point3D& center, double radius_sq) {
    Point3D line_vec = {p2.x - p1.x, p2.y - p1.y, p2.z - p1.z};
    Point3D point_vec = {center.x - p1.x, center.y - p1.y, center.z - p1.z};
    double line_len_sq = line_vec.x * line_vec.x + line_vec.y * line_vec.y + line_vec.z * line_vec.z;
    if (line_len_sq < 1e-9) return (point_vec.x * point_vec.x + point_vec.y * point_vec.y + point_vec.z * point_vec.z) <= radius_sq;
    double t_proj = std::max(0.0, std::min(1.0, (point_vec.x * line_vec.x + point_vec.y * line_vec.y + point_vec.z * line_vec.z) / line_len_sq));
    Point3D closest_point = {p1.x + t_proj * line_vec.x, p1.y + t_proj * line_vec.y, p1.z + t_proj * line_vec.z};
    double dist_sq = std::pow(center.x - closest_point.x, 2) + std::pow(center.y - closest_point.y, 2) + std::pow(center.z - closest_point.z, 2);
    return dist_sq <= radius_sq;
}

std::set<double> get_coverage_time_points_single_bomb(int uav_id, double theta, double v_uav, double t_drop, double delta_t_fuse) {
    const Point3D& p_uav_0 = P_UAV_INITIAL_POSITIONS.at(uav_id);
    Point3D v_uav_vec = {v_uav * std::cos(theta), v_uav * std::sin(theta), 0.0};
    Point3D p_drop = {p_uav_0.x + v_uav_vec.x * t_drop, p_uav_0.y + v_uav_vec.y * t_drop, p_uav_0.z};
    double t_detonate = t_drop + delta_t_fuse;
    Point3D p_detonate = {p_drop.x + v_uav_vec.x * delta_t_fuse, p_drop.y + v_uav_vec.y * delta_t_fuse, p_drop.z - 0.5 * G * delta_t_fuse * delta_t_fuse};

    if (p_detonate.z < -50.0 || t_detonate > T_MISSILE_ARRIVAL + 5.0) return {};
    std::set<double> covered_time_points;
    for (int i = static_cast<int>(t_detonate / DT); i <= static_cast<int>((t_detonate + T_SMOKE_EFFECTIVE) / DT); ++i) {
        double current_time = std::round(i * DT * 100.0) / 100.0;
        if (current_time > T_MISSILE_ARRIVAL + 2.0) break;
        auto it = MISSILE_TRAJ.find(current_time);
        if (it == MISSILE_TRAJ.end()) continue;
        Point3D p_cloud_center = {p_detonate.x, p_detonate.y, p_detonate.z - V_CLOUD_SINK * (current_time - t_detonate)};
        bool all_covered = true;
        for (const auto& pt : TARGET_KEY_POINTS) {
            if (!is_segment_sphere_intersect(it->second, pt, p_cloud_center, R_CLOUD_SQ)) {
                all_covered = false;
                break;
            }
        }
        if (all_covered) covered_time_points.insert(current_time);
    }
    return covered_time_points;
}

const std::vector<double> STRATEGY_FY1_ORACLE = {std::atan(1.0) * 4.0 * 6.76 / 180.0, 140.0, 0.01, 0.72};
std::set<double> covered_points_fy1_fixed;

// --- 3. 目标函数 (无变化) ---
double objective_function(const std::vector<double>& params) {
    auto points2 = get_coverage_time_points_single_bomb(2, params[0], params[1], params[2], params[3]);
    auto points3 = get_coverage_time_points_single_bomb(3, params[4], params[5], params[6], params[7]);
    std::set<double> union_set = covered_points_fy1_fixed;
    union_set.insert(points2.begin(), points2.end());
    union_set.insert(points3.begin(), points3.end());
    return -static_cast<double>(union_set.size()) * DT;
}

// --- 4. 秘书鸟优化算法 (SBOA) 核心实现 ---
class SBOA_Optimizer {
private:
    int N, T, dim;
    std::vector<double> lb, ub, scale;
    std::vector<std::vector<double>> X;
    std::vector<double> fit;
    std::vector<double> Best_pos;
    double Best_score;
    
    std::vector<double> levy(int d, std::mt19937& gen) {
        double beta = 1.5;
        double sigma_u_num = std::tgamma(1.0 + beta) * std::sin(PI * beta / 2.0);
        double sigma_u_den = std::tgamma((1.0 + beta) / 2.0) * beta * std::pow(2.0, (beta - 1.0) / 2.0);
        double sigma_u = std::pow(sigma_u_num / sigma_u_den, 1.0 / beta);
        std::normal_distribution<> normal_dist_u(0.0, sigma_u), normal_dist_v(0.0, 1.0);
        std::vector<double> step(d);
        for (int i = 0; i < d; ++i) step[i] = normal_dist_u(gen) / std::pow(std::abs(normal_dist_v(gen)), 1.0 / beta);
        return step;
    }

public:
    SBOA_Optimizer(int n, int t, const std::vector<double>& lower, const std::vector<double>& upper)
        : N(n), T(t), dim(lower.size()), lb(lower), ub(upper) {
        
        scale.resize(dim);
        for(int i = 0; i < dim; ++i) scale[i] = ub[i] - lb[i];

        X.resize(N, std::vector<double>(dim));
        fit.resize(N);
        Best_pos.resize(dim);
        Best_score = std::numeric_limits<double>::infinity();

        std::mt19937 gen(std::random_device{}());
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < dim; ++j) X[i][j] = std::uniform_real_distribution<>(lb[j], ub[j])(gen);
        }
    }

    void run() {
        #pragma omp parallel for
        for (int i = 0; i < N; ++i) fit[i] = objective_function(X[i]);

        auto it = std::min_element(fit.begin(), fit.end());
        Best_score = *it;
        Best_pos = X[std::distance(fit.begin(), it)];

        for (int t = 1; t <= T; ++t) {
            double CF = std::pow((1.0 - static_cast<double>(t) / T), (2.0 * t / T));

            auto min_it = std::min_element(fit.begin(), fit.end());
            if (*min_it < Best_score) {
                Best_score = *min_it;
                Best_pos = X[std::distance(fit.begin(), min_it)];
            }
            
            // --- 捕食策略 ---
            std::vector<std::vector<double>> X1_candidates(N, std::vector<double>(dim));
            #pragma omp parallel
            {
                std::mt19937 private_gen(std::random_device{}() + omp_get_thread_num());
                #pragma omp for
                for (int i = 0; i < N; ++i) {
                    std::vector<double> X1(dim);
                    std::uniform_int_distribution<> int_dis(0, N - 1);
                    std::uniform_real_distribution<> real_dis(0.0, 1.0);
                    
                    // ####################################################################
                    // ### 核心战略升级：延长探索期，推迟贪婪的逼近期 ###
                    // ####################################################################
                    if (t < 2.0 * T / 3.0) { // 探索期延长到 2/3
                        int r1_idx = int_dis(private_gen), r2_idx = int_dis(private_gen);
                        for (int j = 0; j < dim; ++j) X1[j] = X[i][j] + real_dis(private_gen) * (X[r1_idx][j] - X[r2_idx][j]);
                    } else { // 攻击期（结合了原版的逼近和攻击）
                        auto RL = levy(dim, private_gen);
                        for(int j = 0; j < dim; ++j) {
                            X1[j] = Best_pos[j] + CF * RL[j] * scale[j] * 0.01;
                        }
                    }
                    for (int j = 0; j < dim; ++j) X1[j] = std::max(lb[j], std::min(ub[j], X1[j]));
                    X1_candidates[i] = X1;
                }
            }
            std::vector<double> f_newP1(N);
            #pragma omp parallel for
            for(int i = 0; i < N; ++i) f_newP1[i] = objective_function(X1_candidates[i]);
            for(int i = 0; i < N; ++i) {
                if (f_newP1[i] <= fit[i]) { X[i] = X1_candidates[i]; fit[i] = f_newP1[i]; }
            }

            // --- 逃逸策略 (保持尺度修复版) ---
            std::vector<std::vector<double>> X2_candidates(N, std::vector<double>(dim));
            #pragma omp parallel
            {
                std::mt19937 private_gen(std::random_device{}() + omp_get_thread_num());
                #pragma omp for
                for (int i = 0; i < N; ++i) {
                    std::vector<double> X2(dim);
                    std::uniform_real_distribution<> r_dis(0.0, 1.0);
                    int k_idx = std::uniform_int_distribution<>(0, N-1)(private_gen);
                    const auto& Xrandom = X[k_idx];

                    if (r_dis(private_gen) < 0.5) {
                        double factor = std::pow(1.0 - static_cast<double>(t) / T, 2);
                        for (int j = 0; j < dim; ++j) {
                            X2[j] = Best_pos[j] + factor * (2 * r_dis(private_gen) - 1) * scale[j] * 0.1;
                        }
                    } else {
                        double K = std::round(1.0 + r_dis(private_gen));
                        for (int j = 0; j < dim; ++j) X2[j] = X[i][j] + r_dis(private_gen) * (Xrandom[j] - K * X[i][j]);
                    }
                    for(int j=0; j<dim; ++j) X2[j] = std::max(lb[j], std::min(ub[j], X2[j]));
                    X2_candidates[i] = X2;
                }
            }
            std::vector<double> f_newP2(N);
            #pragma omp parallel for
            for(int i = 0; i < N; ++i) f_newP2[i] = objective_function(X2_candidates[i]);
            for(int i = 0; i < N; ++i) {
                 if (f_newP2[i] <= fit[i]) { X[i] = X2_candidates[i]; fit[i] = f_newP2[i]; }
            }
            
            if (t % 50 == 0 || t == T) {
                 std::cout << "迭代 " << t << "/" << T << ", 最优协同遮蔽时长: " << -Best_score << "s\n";
            }
        }
    }

    std::vector<double> get_best_position() const { return Best_pos; }
    double get_best_score() const { return Best_score; }
};


// --- 5. 主程序 ---
int main() {
    auto start_time = std::chrono::high_resolution_clock::now();
    precompute_missile_trajectory();

    std::cout << "已加载FY1锚点..." << std::endl;
    covered_points_fy1_fixed = get_coverage_time_points_single_bomb(1, STRATEGY_FY1_ORACLE[0], STRATEGY_FY1_ORACLE[1], STRATEGY_FY1_ORACLE[2], STRATEGY_FY1_ORACLE[3]);
    std::cout << "FY1锚点独立遮蔽时长: " << covered_points_fy1_fixed.size() * DT << "s\n" << std::endl;
    
    // 增加计算预算以支持更长的探索
    int N = 1000;
    int T = 30000;
    int dim = 8;
    std::vector<double> lb = {0, 70, 0.01, 0.01, 0, 70, 0.01, 0.01};
    std::vector<double> ub = {2*PI, 140, 60, 20, 2*PI, 140, 65, 20};
    
    SBOA_Optimizer optimizer(N, T, lb, ub);
    optimizer.run();

    auto final_strategy = optimizer.get_best_position();
    double final_duration = -optimizer.get_best_score();
    
    std::cout << "\n============================================================\n";
    std::cout << "                 问题四 最终协同策略分析 (SBOA)\n";
    std::cout << "============================================================\n";

    double theta2 = final_strategy[0], v2 = final_strategy[1], t2 = final_strategy[2], d2 = final_strategy[3];
    double theta3 = final_strategy[4], v3 = final_strategy[5], t3 = final_strategy[6], d3 = final_strategy[7];
    
    auto points2 = get_coverage_time_points_single_bomb(2, theta2, v2, t2, d2);
    auto points3 = get_coverage_time_points_single_bomb(3, theta3, v3, t3, d3);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "最终采纳的最优策略可实现最大协同遮蔽时长: " << final_duration << " s\n\n";
    std::cout << "--- 各无人机独立贡献与协同效果分析 ---\n";
    std::cout << "  FY1 (锚点): 独立时长 = " << covered_points_fy1_fixed.size() * DT << "s\n";
    std::cout << "  FY2 (支援): 独立时长 = " << points2.size() * DT << "s\n";
    std::cout << "  FY3 (支援): 独立时长 = " << points3.size() * DT << "s\n\n";

    std::ofstream result_file("result2.xlsx"); // 根据题目要求，保存为 result2.xlsx
    result_file << "无人机编号,无人机运动方向(度),无人机运动速度(m/s),单弹有效干扰时长(s)\n";
    result_file << std::fixed << std::setprecision(4);
    result_file << "FY1," << STRATEGY_FY1_ORACLE[0] * 180.0 / PI << "," << STRATEGY_FY1_ORACLE[1] << "," << covered_points_fy1_fixed.size() * DT << "\n";
    result_file << "FY2," << theta2 * 180.0 / PI << "," << v2 << "," << points2.size() * DT << "\n";
    result_file << "FY3," << theta3 * 180.0 / PI << "," << v3 << "," << points3.size() * DT << "\n";
    result_file.close();
    std::cout << "结果已成功保存到文件: result2.xlsx\n";
    
    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end_time - start_time;
    std::cout << "\n总计算耗时: " << elapsed.count() << " 秒\n";

    return 0;
}