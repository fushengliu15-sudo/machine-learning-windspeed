import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os

# ==========================================
# 1. 配置与路径 (适配五个不同的输出文件夹)
# ==========================================
# 建立模型名称与它们各自输出文件夹的映射
MODEL_INFO = {
    "EnhancedMLP": "results_mlp",
    "LSTM_Enhanced": "results_lstm",
    "Transformer_Enhanced": "results_transformer",
    "ST_GNN": "results_stgnn",
    "TCNModel": "results_tcn"
}

TARGET_COLS = ['SpeedAvg_10m', 'SpeedAvg_50m', 'SpeedAvg_100m']

# 仅用于画折线图展示的主目标列和步长
PLOT_MAIN_TARGET = 'SpeedAvg_10m'
PLOT_STEPS = 150  # 取前150个步长画图，避免线条糊在一起
FINAL_OUTPUT_DIR = "results_comparison"  # 综合对比结果统一放这里
os.makedirs(FINAL_OUTPUT_DIR, exist_ok=True)


def calculate_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return mse, rmse, mae, r2


def main():
    print("=" * 65)
    print("📊 正在生成【Grid Search 调参优化后】5模型综合对比报告...")
    print("=" * 65)

    model_results = {}
    plot_data = {'True': None}

    # ==========================================
    # 2. 跨文件夹读取预测数据并计算指标
    # ==========================================
    for model_name, folder_dir in MODEL_INFO.items():
        csv_path = os.path.join(folder_dir, f"{model_name}_full_predictions.csv")

        if not os.path.exists(csv_path):
            print(f"⚠️ 警告: 找不到 {model_name} 的预测数据 ({csv_path})")
            print("   -> 请确保已在训练脚本末尾添加了 CSV 导出代码，并重新运行了该模型的训练！")
            continue

        df = pd.read_csv(csv_path)

        # 提取真实值和预测值 (取多目标的三列全量数据)
        true_cols = [f'True_{col}' for col in TARGET_COLS]
        pred_cols = [f'Pred_{col}' for col in TARGET_COLS]

        y_true = df[true_cols].values
        y_pred = df[pred_cols].values

        # 计算综合平均指标
        mse, rmse, mae, r2 = calculate_metrics(y_true, y_pred)
        model_results[model_name] = {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R2': r2}

        # 保存画图数据 (只需要保存一次真实值即可)
        if plot_data['True'] is None:
            plot_data['True'] = df[f'True_{PLOT_MAIN_TARGET}'].values
        plot_data[model_name] = df[f'Pred_{PLOT_MAIN_TARGET}'].values

    if not model_results:
        print("❌ 错误：没有找到任何模型的运行结果，退出对比。")
        return

    # ==========================================
    # 3. 打印漂亮的 Markdown 对比表格 (供报告复制使用)
    # ==========================================
    print("\n✅ 【优化后模型性能综合对比表】 (请直接复制到实验报告中):")
    print("-" * 75)
    print(f"| {'Optimized Model':<22} | {'MSE':<10} | {'RMSE':<10} | {'MAE':<10} | {'R² Score':<10} |")
    print("|" + "-" * 24 + "|" + "-" * 12 + "|" + "-" * 12 + "|" + "-" * 12 + "|" + "-" * 12 + "|")

    for model_name, metrics in model_results.items():
        print(
            f"| {model_name:<22} | {metrics['MSE']:<10.4f} | {metrics['RMSE']:<10.4f} | {metrics['MAE']:<10.4f} | {metrics['R2']:<10.4f} |")
    print("-" * 75 + "\n")

    # ==========================================
    # 4. 绘制终极对比大图
    # ==========================================
    plt.figure(figsize=(18, 14))
    sns.set_theme(style="whitegrid")

    models_avail = list(model_results.keys())

    # 子图 1: MSE 柱状图对比 (越低越好)
    plt.subplot(2, 2, 1)
    mses = [model_results[m]['MSE'] for m in models_avail]
    sns.barplot(x=models_avail, y=mses, hue=models_avail, palette="magma", legend=False)
    plt.title('Comparison of MSE (Lower is Better)', fontsize=14, fontweight='bold')
    plt.ylabel('Mean Squared Error')
    plt.xticks(rotation=15)
    for i, v in enumerate(mses):
        plt.text(i, v + (max(mses) * 0.02), f"{v:.4f}", ha='center', va='bottom', fontweight='bold')

    # 子图 2: R2 柱状图对比 (越高越好)
    plt.subplot(2, 2, 2)
    r2s = [model_results[m]['R2'] for m in models_avail]
    sns.barplot(x=models_avail, y=r2s, hue=models_avail, palette="viridis", legend=False)
    plt.title('Comparison of R² Score (Higher is Better)', fontsize=14, fontweight='bold')
    plt.ylabel('R-squared')
    plt.xticks(rotation=15)
    plt.ylim(0, max(r2s) * 1.2 if max(r2s) > 0 else 1)
    for i, v in enumerate(r2s):
        plt.text(i, v + 0.01, f"{v:.4f}", ha='center', va='bottom', fontweight='bold')

    # 子图 3: 风速预测折线图同框对比 (取前 PLOT_STEPS 步)
    plt.subplot(2, 1, 2)
    plt.plot(plot_data['True'][:PLOT_STEPS], label='True Wind Speed', color='black', linewidth=4, zorder=10)

    # 给不同模型分配不同的颜色，新增了紫色和青色
    colors = {
        'EnhancedMLP': '#ff7f0e',        # 橙色
        'LSTM_Enhanced': '#d62728',      # 红色
        'Transformer_Enhanced': '#2ca02c',# 绿色
        'ST_GNN': '#9467bd',             # 紫色
        'TCNModel': '#17becf'            # 青色
    }

    for model_name in models_avail:
        plt.plot(plot_data[model_name][:PLOT_STEPS], label=f'{model_name} Pred',
                 color=colors.get(model_name, 'blue'), alpha=0.8, linestyle='--', linewidth=2)

    plt.title(f'Trajectory Comparison on Target ({PLOT_MAIN_TARGET}) - First {PLOT_STEPS} Steps',
              fontsize=14, fontweight='bold')
    plt.xlabel('Time Steps')
    plt.ylabel('Wind Speed')
    plt.legend(loc='upper right', fontsize=12)

    # 保存图表
    plt.tight_layout()
    save_path = os.path.join(FINAL_OUTPUT_DIR, "Optimized_Comprehensive_Comparison_Report_5Models.pdf")
    plt.savefig(save_path, format='pdf', dpi=300)
    plt.close()

    print(f"📁 报告级【5模型调参优化】综合对比图表已生成至: {save_path}")
    print("✨ 项目代码已全部准备完毕，祝你报告写作顺利！")


if __name__ == '__main__':
    main()