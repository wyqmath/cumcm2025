// sboa_Q5.cpp
// ------------------
// 最终版: 针对问题五的完整40维统一空间优化器。
// 核心特性:
// 1. 完整的40维决策空间，不进行任何降维。
// 2. 采用参数重构技术处理复杂的时序约束。
// 3. 统一协同目标函数，能捕捉所有跨导弹的协同效应。
// 4. 配置为高性能计算，具有极大的种群和迭代次数。
// 5. 使用了经过战略性增强的SBOA算法。
//
// 编译指令 (为HPC优化):
// g++ -std=c++17 -O3 -fopenmp -o sboa_Q5 sboa_Q5.cpp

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

// --- 1. 物理模型与常量定义 ---
const double G = 9.80665;
const double V_MISSILE = 300.0;
const double V_CLOUD_SINK = 3.0;
const double R_CLOUD = 10.0;
const double R_CLOUD_SQ = R_CLOUD * R_CLOUD;
const double T_SMOKE_EFFECTIVE = 20.0;
const double DT = 0.01;
const double PI = 3.14159265358979323846;

struct Point3D { double x = 0.0, y = 0.0, z = 0.0; };
const std::map<int, Point3D> P_UAV_INITIAL_POSITIONS = {
    {1, {17800.0, 0.0, 1800.0}}, {2, {12000.0, 1400.0, 1400.0}}, {3, {6000.0, -3000.0, 700.0}},
    {4, {11000.0, 2000.0, 1800.0}}, {5, {13000.0, -2000.0, 1300.0}}
};
const std::map<int, Point3D> P_MISSILE_INITIAL_POSITIONS = {
    {1, {20000.0, 0.0, 2000.0}}, {2, {19000.0, 600.0, 2100.0}}, {3, {18000.0, -600.0, 1900.0}}
};
const Point3D P_TARGET_FAKE = {0.0, 0.0, 0.0};
const std::vector<Point3D> TARGET_KEY_POINTS = {{0.0, 200.0, 0.0}, {0.0, 200.0, 5.0}, {0.0, 200.0, 10.0}};

// 存储所有导弹的轨迹
std::map<int, std::map<double, Point3D>> ALL_MISSILE_TRAJS;

// --- 2. 核心物理计算函数 ---
struct BombInfo {
    int uav_id;
    int bomb_id_in_uav;
    double theta, v_uav;
    double t_drop, delta_t_fuse;
    Point3D drop_point, detonate_point;
};

void precompute_all_missile_trajectories() {
    std::cout << "正在预计算所有导弹轨迹..." << std::endl;
    for(const auto& pair : P_MISSILE_INITIAL_POSITIONS) {
        int m_id = pair.first;
        const Point3D& p_m0 = pair.second;
        double dx = P_TARGET_FAKE.x - p_m0.x, dy = P_TARGET_FAKE.y - p_m0.y, dz = P_TARGET_FAKE.z - p_m0.z;
        double dist = std::sqrt(dx*dx + dy*dy + dz*dz);
        double t_arrival = dist / V_MISSILE;
        Point3D v_vec = {V_MISSILE * dx / dist, V_MISSILE * dy / dist, V_MISSILE * dz / dist};
        for (double t = 0; t <= t_arrival + 5.01; t += DT) {
            ALL_MISSILE_TRAJS[m_id][std::round(t * 100.0) / 100.0] = {p_m0.x + v_vec.x * t, p_m0.y + v_vec.y * t, p_m0.z + v_vec.z * t};
        }
    }
    std::cout << "所有导弹轨迹预计算完成。" << std::endl;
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

std::set<double> get_coverage_points(const Point3D& p_detonate, double t_detonate, int missile_id) {
    std::set<double> covered_time_points;
    if (p_detonate.z < -50.0) return {};
    
    const auto& missile_traj = ALL_MISSILE_TRAJS.at(missile_id);
    double t_end_loop = t_detonate + T_SMOKE_EFFECTIVE;

    for (double current_time = t_detonate; current_time <= t_end_loop; current_time += DT) {
        double rounded_time = std::round(current_time * 100.0) / 100.0;
        auto it = missile_traj.find(rounded_time);
        if (it == missile_traj.end()) continue;

        Point3D p_cloud_center = {p_detonate.x, p_detonate.y, p_detonate.z - V_CLOUD_SINK * (rounded_time - t_detonate)};
        bool all_keypoints_covered = true;
        for (const auto& pt : TARGET_KEY_POINTS) {
            if (!is_segment_sphere_intersect(it->second, pt, p_cloud_center, R_CLOUD_SQ)) {
                all_keypoints_covered = false;
                break;
            }
        }
        if (all_keypoints_covered) {
            covered_time_points.insert(rounded_time);
        }
    }
    return covered_time_points;
}

// --- 3. 统一协同目标函数 ---
double objective_function(const std::vector<double>& params) {
    std::set<double> total_union_set;
    
    // 遍历5架无人机
    for (int j = 0; j < 5; ++j) {
        int uav_id = j + 1;
        const Point3D& p_uav_0 = P_UAV_INITIAL_POSITIONS.at(uav_id);

        // 解析无人机j的8个参数
        double theta = params[j * 8 + 0];
        double v_uav = params[j * 8 + 1];
        double t1_abs = params[j * 8 + 2];
        double d1 = params[j * 8 + 3];
        double dt_12 = params[j * 8 + 4];
        double d2 = params[j * 8 + 5];
        double dt_23 = params[j * 8 + 6];
        double d3 = params[j * 8 + 7];

        // 参数重构 -> 得到真实的投放时间
        double t_drops[3] = {t1_abs, t1_abs + dt_12, t1_abs + dt_12 + dt_23};
        double d_fuses[3] = {d1, d2, d3};

        Point3D v_uav_vec = {v_uav * std::cos(theta), v_uav * std::sin(theta), 0.0};
        
        // 遍历无人机j的3枚弹
        for (int k = 0; k < 3; ++k) {
            double t_drop = t_drops[k];
            double d_fuse = d_fuses[k];
            
            // 如果投放时间过晚，可以视为无效弹，跳过以节省计算
            if (t_drop > 70.0) continue; 
            
            // 计算起爆点和起爆时间
            Point3D p_drop = {p_uav_0.x + v_uav_vec.x * t_drop, p_uav_0.y + v_uav_vec.y * t_drop, p_uav_0.z};
            double t_detonate = t_drop + d_fuse;
            Point3D p_detonate = {p_drop.x + v_uav_vec.x * d_fuse, p_drop.y + v_uav_vec.y * d_fuse, p_drop.z - 0.5 * G * d_fuse * d_fuse};
            
            // 计算该弹对所有导弹的遮蔽，并加入总并集
            for (int m_id = 1; m_id <= 3; ++m_id) {
                auto points = get_coverage_points(p_detonate, t_detonate, m_id);
                if (!points.empty()) {
                    total_union_set.insert(points.begin(), points.end());
                }
            }
        }
    }
    
    return -static_cast<double>(total_union_set.size()) * DT;
}

// --- 4. 秘书鸟优化算法 (SBOA) 核心实现 (无变化) ---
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
        #pragma omp parallel for
        for (int i = 0; i < N; ++i) {
             std::mt19937 private_gen(std::random_device{}() + omp_get_thread_num());
            for (int j = 0; j < dim; ++j) {
                X[i][j] = std::uniform_real_distribution<>(lb[j], ub[j])(private_gen);
            }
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
            
            std::vector<std::vector<double>> X1_candidates(N, std::vector<double>(dim));
            #pragma omp parallel
            {
                std::mt19937 private_gen(std::random_device{}() + omp_get_thread_num());
                #pragma omp for
                for (int i = 0; i < N; ++i) {
                    std::vector<double> X1(dim);
                    std::uniform_int_distribution<> int_dis(0, N - 1);
                    std::uniform_real_distribution<> real_dis(0.0, 1.0);
                    if (t < 2.0 * T / 3.0) {
                        int r1_idx = int_dis(private_gen), r2_idx = int_dis(private_gen);
                        for (int j = 0; j < dim; ++j) X1[j] = X[i][j] + real_dis(private_gen) * (X[r1_idx][j] - X[r2_idx][j]);
                    } else {
                        auto RL = levy(dim, private_gen);
                        for(int j = 0; j < dim; ++j) X1[j] = Best_pos[j] + CF * RL[j] * scale[j] * 0.01;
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
                        for (int j = 0; j < dim; ++j) X2[j] = Best_pos[j] + factor * (2 * r_dis(private_gen) - 1) * scale[j] * 0.1;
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
            
            if (t % 100 == 0 || t == 1 || t == T) {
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
    precompute_all_missile_trajectories();

    // 为HPC设置的极限参数
    int N = 10000;    // 巨大的种群规模以探索40维空间
    int T = 50000;   // 极长的迭代次数以保证收敛
    int dim = 40;
    
    std::vector<double> lb(dim), ub(dim);
    for (int j = 0; j < 5; ++j) {
        // [theta, v, t1_abs, d1, dt_12, d2, dt_23, d3]
        int base = j * 8;
        lb[base + 0] = 0;     ub[base + 0] = 2 * PI;   // theta
        lb[base + 1] = 70;    ub[base + 1] = 140;      // v_uav
        lb[base + 2] = 0.01;  ub[base + 2] = 60;       // t1_abs (首枚弹投放时间)
        lb[base + 3] = 0.01;  ub[base + 3] = 20;       // d1
        lb[base + 4] = 1.0;   ub[base + 4] = 10;       // dt_12 (第一投放间隔 >= 1.0)
        lb[base + 5] = 0.01;  ub[base + 5] = 20;       // d2
        lb[base + 6] = 1.0;   ub[base + 6] = 10;       // dt_23 (第二投放间隔 >= 1.0)
        lb[base + 7] = 0.01;  ub[base + 7] = 20;       // d3
    }
    
    std::cout << "\n开始对40维统一空间进行全局优化...\n";
    std::cout << "种群规模: " << N << ", 迭代次数: " << T << std::endl;
    SBOA_Optimizer optimizer(N, T, lb, ub);
    optimizer.run();

    auto final_strategy = optimizer.get_best_position();
    double final_duration = -optimizer.get_best_score();
    
    std::cout << "\n============================================================\n";
    std::cout << "                 问题五 最终协同策略分析\n";
    std::cout << "============================================================\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "最终采纳的最优策略可实现最大总协同遮蔽时长: " << final_duration << " s\n\n";

    // --- 最终结果解析并保存到 result3.csv ---
    std::ofstream result_file("result3.csv");
    result_file << "无人机编号,无人机运动方向(度),无人机运动速度(m/s),烟幕干扰弹编号,烟幕干扰弹投放点的x坐标(m),烟幕干扰弹投放点的y坐标(m),烟幕干扰弹投放点的z坐标(m),烟幕干扰弹起爆点的x坐标(m),烟幕干扰弹起爆点的y坐标(m),烟幕干扰弹起爆点的z坐标(m),单弹总有效干扰时长(s),干扰的导弹编号\n";
    result_file << std::fixed << std::setprecision(4);

    for (int j = 0; j < 5; ++j) {
        int uav_id = j + 1;
        const Point3D& p_uav_0 = P_UAV_INITIAL_POSITIONS.at(uav_id);
        
        double theta = final_strategy[j * 8 + 0];
        double v_uav = final_strategy[j * 8 + 1];
        double t1_abs = final_strategy[j * 8 + 2];
        double d1 = final_strategy[j * 8 + 3];
        double dt_12 = final_strategy[j * 8 + 4];
        double d2 = final_strategy[j * 8 + 5];
        double dt_23 = final_strategy[j * 8 + 6];
        double d3 = final_strategy[j * 8 + 7];

        double t_drops[3] = {t1_abs, t1_abs + dt_12, t1_abs + dt_12 + dt_23};
        double d_fuses[3] = {d1, d2, d3};
        Point3D v_uav_vec = {v_uav * std::cos(theta), v_uav * std::sin(theta), 0.0};
        
        for (int k = 0; k < 3; ++k) {
            int bomb_id = k + 1;
            double t_drop = t_drops[k];
            double d_fuse = d_fuses[k];

            Point3D p_drop = {p_uav_0.x + v_uav_vec.x * t_drop, p_uav_0.y + v_uav_vec.y * t_drop, p_uav_0.z};
            double t_detonate = t_drop + d_fuse;
            Point3D p_detonate = {p_drop.x + v_uav_vec.x * d_fuse, p_drop.y + v_uav_vec.y * d_fuse, p_drop.z - 0.5 * G * d_fuse * d_fuse};
            
            std::set<double> single_bomb_union_set;
            std::string interfered_missiles = "";
            
            for (int m_id = 1; m_id <= 3; ++m_id) {
                auto points = get_coverage_points(p_detonate, t_detonate, m_id);
                if(!points.empty()){
                    single_bomb_union_set.insert(points.begin(), points.end());
                    if (!interfered_missiles.empty()) interfered_missiles += ";";
                    interfered_missiles += "M" + std::to_string(m_id);
                }
            }
            double single_bomb_duration = single_bomb_union_set.size() * DT;

            if (interfered_missiles.empty()) interfered_missiles = "N/A";

            result_file << "FY" << uav_id << ","
                        << theta * 180.0 / PI << "," << v_uav << ","
                        << bomb_id << ","
                        << p_drop.x << "," << p_drop.y << "," << p_drop.z << ","
                        << p_detonate.x << "," << p_detonate.y << "," << p_detonate.z << ","
                        << single_bomb_duration << ","
                        << interfered_missiles << "\n";
        }
    }
    result_file.close();
    std::cout << "结果已成功保存到文件: result3.csv\n";

    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end_time - start_time;
    std::cout << "\n总计算耗时: " << elapsed.count() << " 秒 (" << elapsed.count() / 3600.0 << " 小时)\n";

    return 0;
}