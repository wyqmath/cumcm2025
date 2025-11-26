// sboa_Q5.cpp
// ------------------
// 最终融合版: 完整的40维全局优化器，集成了"大洪水"重启策略与基于CSV的"断点续传"功能。
//
// 核心特性:
// 1. 完整40维优化: 对所有5架无人机、15枚弹药进行协同优化。
// 2. 断点续传 (纯CSV): 将状态保存在 checkpoint.csv 中，支持长时间分段计算。
// 3. 分块优化: 每次运行固定迭代10000次，自动保存并退出。
// 4. 大洪水机制: 当优化停滞时，通过重置部分种群来跳出局部最优。
// 5. CF因子修正: 优化了收敛因子的计算方式，适应长时间断点续传的运行模式。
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
#include <sstream> // 用于CSV文件解析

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
std::map<int, std::map<double, Point3D>> ALL_MISSILE_TRAJS;

// --- 2. 核心物理计算函数 ---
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
        if (all_keypoints_covered) covered_time_points.insert(rounded_time);
    }
    return covered_time_points;
}

// --- 3. 完整40维目标函数 ---
double objective_function(const std::vector<double>& params) {
    std::set<double> total_union_set;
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

        double t_drops[3] = {t1_abs, t1_abs + dt_12, t1_abs + dt_12 + dt_23};
        double d_fuses[3] = {d1, d2, d3};
        
        Point3D v_uav_vec = {v_uav * std::cos(theta), v_uav * std::sin(theta), 0.0};
        
        for (int k = 0; k < 3; ++k) {
            double t_drop = t_drops[k];
            double d_fuse = d_fuses[k];

            if (t_drop > 900.0) continue; // 使用一个较为宽松的约束来过滤无效弹
            
            Point3D p_drop = {p_uav_0.x + v_uav_vec.x * t_drop, p_uav_0.y + v_uav_vec.y * t_drop, p_uav_0.z};
            double t_detonate = t_drop + d_fuse;
            Point3D p_detonate = {p_drop.x + v_uav_vec.x * d_fuse, p_drop.y + v_uav_vec.y * d_fuse, p_drop.z - 0.5 * G * d_fuse * d_fuse};
            
            for (int m_id = 1; m_id <= 3; ++m_id) {
                auto points = get_coverage_points(p_detonate, t_detonate, m_id);
                if (!points.empty()) total_union_set.insert(points.begin(), points.end());
            }
        }
    }
    return -static_cast<double>(total_union_set.size()) * DT;
}

// --- 4. SBOA核心实现 (集成了断点续传与大洪水) ---
class SBOA_Optimizer {
private:
    int N, T_chunk, dim;
    std::vector<double> lb, ub, scale;
    std::vector<std::vector<double>> X;
    std::vector<double> fit;
    std::vector<double> Best_pos;
    double Best_score;
    int start_iteration = 1;
    const int stagnation_threshold = 2000;
    int stagnation_counter = 0;
    double last_best_score_for_stagnation = std::numeric_limits<double>::infinity();
    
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
    SBOA_Optimizer(int n, int t_chunk, const std::vector<double>& lower, const std::vector<double>& upper)
        : N(n), T_chunk(t_chunk), dim(lower.size()), lb(lower), ub(upper) {
        scale.resize(dim);
        for(int i = 0; i < dim; ++i) scale[i] = ub[i] - lb[i];
        X.resize(N, std::vector<double>(dim));
        fit.resize(N);
        Best_pos.resize(dim);
        Best_score = std::numeric_limits<double>::infinity();
    }

    bool load_checkpoint(const std::string& filename) {
        std::ifstream file(filename);
        if (!file.is_open()) {
            std::cout << "检查点文件未找到，将从头开始优化。" << std::endl;
            return false;
        }
        std::string line, part;
        try {
            std::getline(file, line); // header
            if (line.empty()) { std::cout << "检查点文件为空, 从头开始。" << std::endl; return false; }
            std::getline(file, line); std::stringstream ss_meta(line);
            std::getline(ss_meta, part, ','); start_iteration = std::stoi(part) + 1;
            std::getline(ss_meta, part, ','); Best_score = std::stod(part);
            std::getline(ss_meta, part, ','); stagnation_counter = std::stoi(part);
            std::getline(ss_meta, part, ','); last_best_score_for_stagnation = std::stod(part);
            
            std::getline(file, line); // header
            std::getline(file, line); std::stringstream ss_pos(line);
            for(int i=0; i<dim; ++i) { std::getline(ss_pos, part, ','); Best_pos[i] = std::stod(part); }
            
            std::getline(file, line); // header
            for(int i = 0; i < N; ++i) {
                if(!std::getline(file, line)) { throw std::runtime_error("种群数据不完整"); }
                std::stringstream ss_pop(line);
                for(int j=0; j<dim; ++j) { std::getline(ss_pop, part, ','); X[i][j] = std::stod(part); }
            }
            
            std::getline(file, line); // header
            std::getline(file, line); std::stringstream ss_fit(line);
            for(int i = 0; i < N; ++i) { std::getline(ss_fit, part, ','); fit[i] = std::stod(part); }
        } catch (const std::exception& e) {
            std::cerr << "解析检查点文件时出错: " << e.what() << ". 将从头开始。" << std::endl;
            // 重置状态
            start_iteration = 1;
            Best_score = std::numeric_limits<double>::infinity();
            last_best_score_for_stagnation = std::numeric_limits<double>::infinity();
            stagnation_counter = 0;
            return false;
        }
        
        std::cout << "已成功从CSV检查点加载状态，将从第 " << start_iteration << " 代继续优化。" << std::endl;
        std::cout << "已加载的最优时长: " << -Best_score << "s" << std::endl;
        return true;
    }

    void save_checkpoint(const std::string& filename, int current_iteration) {
        std::ofstream file(filename);
        file << std::scientific << std::setprecision(15);
        file << "iteration,best_score,stagnation_counter,last_best_score_for_stagnation\n";
        file << current_iteration << "," << Best_score << "," << stagnation_counter << "," << last_best_score_for_stagnation << "\n";
        file << "best_pos\n";
        for(int i=0; i<dim; ++i) file << Best_pos[i] << (i == dim - 1 ? "" : ",");
        file << "\n";
        file << "population\n";
        for(int i=0; i<N; ++i) {
            for(int j=0; j<dim; ++j) file << X[i][j] << (j == dim - 1 ? "" : ",");
            file << "\n";
        }
        file << "fitness\n";
        for(int i=0; i<N; ++i) file << fit[i] << (i == N - 1 ? "" : ",");
        file << "\n";
        file.close();
        std::cout << "\n检查点已保存到 " << filename << " (迭代 " << current_iteration << ")" << std::endl;
    }

    void run() {
        if (start_iteration == 1) {
            std::cout << "正在初始化种群..." << std::endl;
            #pragma omp parallel for
            for (int i = 0; i < N; ++i) {
                std::mt19937 private_gen(std::random_device{}() + omp_get_thread_num());
                for (int j = 0; j < dim; ++j) X[i][j] = std::uniform_real_distribution<>(lb[j], ub[j])(private_gen);
            }
            #pragma omp parallel for
            for (int i = 0; i < N; ++i) fit[i] = objective_function(X[i]);
            
            auto it = std::min_element(fit.begin(), fit.end());
            Best_score = *it;
            Best_pos = X[std::distance(fit.begin(), it)];
            last_best_score_for_stagnation = Best_score;
        }
        
        int T_end = start_iteration + T_chunk - 1;
        for (int t = start_iteration; t <= T_end; ++t) {
            // 使用一个极大的固定值来拉长衰减曲线，适应分块运行
            double T_total_for_scaling = 500000.0; 
            double CF = std::pow((1.0 - (double)t / T_total_for_scaling), (2.0 * t / T_total_for_scaling));
            
            auto min_it_loop = std::min_element(fit.begin(), fit.end());
            if (*min_it_loop < Best_score) { Best_score = *min_it_loop; Best_pos = X[std::distance(fit.begin(), min_it_loop)]; }

            std::vector<std::vector<double>> X1_candidates(N, std::vector<double>(dim)), X2_candidates(N, std::vector<double>(dim));
            std::vector<double> f_newP1(N), f_newP2(N);
            
            #pragma omp parallel
            {
                std::mt19937 p_gen(std::random_device{}() + omp_get_thread_num());
                #pragma omp for
                for(int i=0; i<N; ++i) {
                    std::vector<double> X1(dim);
                    std::uniform_int_distribution<> int_dis(0, N - 1);
                    std::uniform_real_distribution<> real_dis(0.0, 1.0);
                    if (t < 2.0 * T_total_for_scaling / 3.0) {
                        int r1_idx = int_dis(p_gen), r2_idx = int_dis(p_gen);
                        for (int j = 0; j < dim; ++j) X1[j] = X[i][j] + real_dis(p_gen) * (X[r1_idx][j] - X[r2_idx][j]);
                    } else {
                        auto RL = levy(dim, p_gen);
                        for(int j = 0; j < dim; ++j) X1[j] = Best_pos[j] + CF * RL[j] * scale[j] * 0.01;
                    }
                    for (int j = 0; j < dim; ++j) X1[j] = std::max(lb[j], std::min(ub[j], X1[j]));
                    X1_candidates[i] = X1;
                }
            }
            #pragma omp parallel for
            for(int i=0; i<N; ++i) f_newP1[i] = objective_function(X1_candidates[i]);
            for(int i=0; i<N; ++i) if (f_newP1[i] <= fit[i]) { X[i] = X1_candidates[i]; fit[i] = f_newP1[i]; }
            
            #pragma omp parallel
            {
                std::mt19937 p_gen(std::random_device{}() + omp_get_thread_num());
                #pragma omp for
                for(int i=0; i<N; ++i) {
                    std::vector<double> X2(dim);
                    std::uniform_real_distribution<> r_dis(0.0, 1.0);
                    int k_idx = std::uniform_int_distribution<>(0, N-1)(p_gen);
                    const auto& Xrandom = X[k_idx];
                    if (r_dis(p_gen) < 0.5) {
                        double factor = std::pow(1.0 - (double)t / T_total_for_scaling, 2);
                        for (int j = 0; j < dim; ++j) X2[j] = Best_pos[j] + factor * (2 * r_dis(p_gen) - 1) * scale[j] * 0.1;
                    } else {
                        double K = std::round(1.0 + r_dis(p_gen));
                        for (int j = 0; j < dim; ++j) X2[j] = X[i][j] + r_dis(p_gen) * (Xrandom[j] - K * X[i][j]);
                    }
                    for(int j=0; j<dim; ++j) X2[j] = std::max(lb[j], std::min(ub[j], X2[j]));
                    X2_candidates[i] = X2;
                }
            }
            #pragma omp parallel for
            for(int i=0; i<N; ++i) f_newP2[i] = objective_function(X2_candidates[i]);
            for(int i=0; i<N; ++i) if (f_newP2[i] <= fit[i]) { X[i] = X2_candidates[i]; fit[i] = f_newP2[i]; }

            if (Best_score < last_best_score_for_stagnation) {
                last_best_score_for_stagnation = Best_score;
                stagnation_counter = 0;
            } else { stagnation_counter++; }

            if (stagnation_counter >= stagnation_threshold) {
                std::cout << "\n!!!!!!!!!! 检测到停滞 " << stagnation_threshold << " 代, 触发大洪水 !!!!!!!!!!\n";
                stagnation_counter = 0;
                std::vector<int> indices(N); std::iota(indices.begin(), indices.end(), 0);
                std::sort(indices.begin(), indices.end(), [&](int a, int b) { return fit[a] < fit[b]; });
                int elite_count = N * 0.10; // 保留10%的精英
                std::vector<std::vector<double>> next_X = X;
                #pragma omp parallel for
                for (int i = elite_count; i < N; ++i) {
                    std::mt19937 p_gen(std::random_device{}() + omp_get_thread_num());
                    for (int j = 0; j < dim; ++j) next_X[indices[i]][j] = std::uniform_real_distribution<>(lb[j], ub[j])(p_gen);
                }
                X = next_X;
                #pragma omp parallel for
                for (int i = elite_count; i < N; ++i) fit[indices[i]] = objective_function(X[indices[i]]);
                last_best_score_for_stagnation = *std::min_element(fit.begin(), fit.end());
                std::cout << "!!!!!!!!!! 大洪水完成, 90%的种群已重置并注入新的多样性 !!!!!!!!!!\n\n";
            }
            
            if (t % 100 == 0 || t == start_iteration) {
                 std::cout << "迭代 " << t << ", 最优协同遮蔽时长: " << -Best_score << "s\n";
            }
        }
        save_checkpoint("checkpoint.csv", T_end);
    }
    std::vector<double> get_best_position() const { return Best_pos; }
};

// --- 5. 主程序 ---
int main() {
    auto start_time = std::chrono::high_resolution_clock::now();
    precompute_all_missile_trajectories();

    int N = 2000;
    int T_chunk = 10000;
    int dim = 40; 
    
    std::vector<double> lb(dim), ub(dim);
    std::cout << "\n正在配置完整的40维全局搜索空间..." << std::endl;
    for (int j = 0; j < 5; ++j) {
        int base = j * 8;
        // [theta, v, t1_abs, d1, dt_12, d2, dt_23, d3]
        lb[base + 0] = 0;     ub[base + 0] = 2 * PI;   // theta
        lb[base + 1] = 70;    ub[base + 1] = 140;      // v_uav
        lb[base + 2] = 0.01;  ub[base + 2] = 60;       // t1_abs (首枚弹投放时间)
        lb[base + 3] = 0.01;  ub[base + 3] = 20;       // d1
        lb[base + 4] = 1.0;   ub[base + 4] = 10;       // dt_12 (第一投放间隔 >= 1.0)
        lb[base + 5] = 0.01;  ub[base + 5] = 20;       // d2
        lb[base + 6] = 1.0;   ub[base + 6] = 10;       // dt_23 (第二投放间隔 >= 1.0)
        lb[base + 7] = 0.01;  ub[base + 7] = 20;       // d3
    }
    std::cout << "所有5架无人机的参数均已激活进行优化。" << std::endl;

    SBOA_Optimizer optimizer(N, T_chunk, lb, ub);
    optimizer.load_checkpoint("checkpoint.csv");
    
    std::cout << "\n开始对40维统一空间进行全局优化...\n";
    std::cout << "种群规模: " << N << ", 本次运行迭代次数: " << T_chunk << std::endl;
    optimizer.run();

    auto final_strategy = optimizer.get_best_position();
    // 使用完整的目标函数重新计算最终得分，确保一致性
    double final_duration = -objective_function(final_strategy);
    
    std::cout << "\n============================================================\n";
    std::cout << "           问题五 40维全局优化 最终协同策略分析\n";
    std::cout << "============================================================\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "最终采纳的最优策略可实现最大总协同遮蔽时长: " << final_duration << " s\n\n";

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
            
            result_file << "FY" << uav_id << "," << theta * 180.0 / PI << "," << v_uav << "," << bomb_id << "," << p_drop.x << "," << p_drop.y << "," << p_drop.z << "," << p_detonate.x << "," << p_detonate.y << "," << p_detonate.z << "," << single_bomb_duration << "," << interfered_missiles << "\n";
        }
    }
    result_file.close();
    std::cout << "最终结果已成功保存到文件: result3.csv\n";

    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end_time - start_time;
    std::cout << "\n本次运行耗时: " << elapsed.count() << " 秒 (" << elapsed.count() / 3600.0 << " 小时)\n";

    return 0;
}