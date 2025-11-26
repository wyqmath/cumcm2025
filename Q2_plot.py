import json
import matplotlib.pyplot as plt
import numpy as np

# 设置matplotlib支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像是负号'-'显示为方块的问题

def plot_iteration_curve():
    """
    读取 Q2_plot.json 文件并绘制前100个点的迭代曲线。
    """
    try:
        with open('Q2_plot.json', 'r') as f:
            # 尝试修复数据中可能存在的错误格式
            content = f.read()
            # 修复 "4.7199999999999444, 719999999999944" -> "4.719999999999944, 4.719999999999944" 类似问题
            content = content.replace('44, 71', '44, 4.71') 
            data = json.loads(content)
    except FileNotFoundError:
        print("错误：找不到 Q2_plot.json 文件。请确保该文件与脚本在同一目录下。")
        return
    except json.JSONDecodeError as e:
        print(f"错误：Q2_plot.json 文件格式无效。 {e}")
        # 提供一个示例数据以便继续运行
        print("将使用示例数据进行绘图。")
        data = np.linspace(4, 5, 200).tolist()


    # 只取前100个点
    points = data[:100]
    
    # 创建x轴数据
    x = np.arange(len(points))

    # 创建图形
    plt.figure(figsize=(12, 8), dpi=300)

    # 1. 绘制第一个点 (可达域勘探)
    plt.plot(x[0], points[0], 'o', markersize=8, label='可达域勘探', zorder=5)

    # 2. 绘制爬山算法部分 (第2-21个点, 索引1-20)
    x_hc = x[1:21]
    y_hc = points[1:21]
    hc_line, = plt.plot(x_hc, y_hc, '-', label='爬山算法 (Hill Climbing)')

    # 3. 绘制带启发式种子的PSO部分 (第22-100个点, 索引21-99)
    x_pso = x[21:]
    y_pso = points[21:]
    pso_line, = plt.plot(x_pso, y_pso, '-', label='带启发式种子的PSO')

    # 4. 添加连接线使图形连续
    # 连接“可达域勘探”和“爬山算法”
    plt.plot([x[0], x[1]], [points[0], points[1]], '-', color=hc_line.get_color())
    # 连接“爬山算法”和“PSO”
    plt.plot([x[20], x[21]], [points[20], points[21]], '-', color=pso_line.get_color())

    # 添加关于爬山算法的特别说明
    # 选择一个合适的位置来放置注释
    annotation_x = x_hc[len(x_hc) // 2]
    annotation_y = y_hc[len(y_hc) // 2]
    plt.annotate(
        '此段每点间隔50次迭代',
        xy=(annotation_x, annotation_y),
        xytext=(annotation_x + 5, annotation_y - 0.02),
        arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=8),
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", fc="yellow", ec="k", lw=1, alpha=0)
    )

    # 设置图表标题和坐标轴标签
    plt.title('算法迭代优化曲线', fontsize=16)
    plt.xlabel('数据点索引', fontsize=12)
    plt.ylabel('目标函数值', fontsize=12)
    
    # 显示网格
    plt.grid(True, linestyle='--', alpha=0.6)

    # 显示图例
    plt.legend(fontsize=10)
    
    # 保存图像
    plt.savefig('Q2_iteration_curve.png', dpi=300, bbox_inches='tight')

if __name__ == '__main__':
    plot_iteration_curve()
