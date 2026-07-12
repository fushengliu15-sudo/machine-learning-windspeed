import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ==================== 1. 解决服务器无图形界面问题 ====================[cite: 1]
import matplotlib


def _is_headless():
    if sys.platform == 'win32': return False
    if not os.environ.get('DISPLAY'): return True
    if os.environ.get('SSH_CONNECTION') and not os.environ.get('DISPLAY'): return True
    if os.environ.get('QT_QPA_PLATFORM') == 'offscreen': return True
    return False


if _is_headless():
    matplotlib.use('Agg')
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
else:
    try:
        matplotlib.use('Agg')
    except:
        pass

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.font_manager import FontProperties, fontManager
import warnings

warnings.filterwarnings('ignore')


# ==================== 2. 字体配置与样式 ====================[cite: 1]
def setup_chinese_font():
    chinese_fonts = []
    if sys.platform == 'win32':
        font_candidates = ['Microsoft YaHei', 'SimHei', 'SimSun', 'KaiTi']
    else:
        font_candidates = ['WenQuanYi Micro Hei', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC']

    available_fonts = set([f.name for f in fontManager.ttflist])
    for font in font_candidates:
        if font in available_fonts:
            chinese_fonts.append(font)

    if chinese_fonts:
        plt.rcParams['font.sans-serif'] = chinese_fonts + ['DejaVu Sans']
    else:
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False


setup_chinese_font()
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300  # 高清报告画质

# ==================== 3. 业务逻辑与路径配置 ====================
# 根据五个模型脚本定义的输出目录
MODEL_INFO = {
    "EnhancedMLP": "results_mlp",
    "LSTM_Enhanced": "results_lstm",
    "Transformer_Enhanced": "results_transformer",
    "ST_GNN": "results_stgnn",
    "TCNModel": "results_tcn"
}
TARGET_COLS = ['SpeedAvg_10m', 'SpeedAvg_50m', 'SpeedAvg_100m']
FINAL_OUTPUT_DIR = "results_final_report"
os.makedirs(FINAL_OUTPUT_DIR, exist_ok=True)

# 统一分配颜色，保持所有图表色彩一致
COLORS = {
    'EnhancedMLP': '#ff7f0e',  # 橙色
    'LSTM_Enhanced': '#d62728',  # 红色
    'Transformer_Enhanced': '#2ca02c',  # 绿色
    'ST_GNN': '#9467bd',  # 紫色
    'TCNModel': '#17becf'  # 青色
}


def calculate_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return mse, rmse, mae, r2


# ==================== 4. 绘图函数区 ====================

def plot_metrics_bar(results_df, metric_name, ascending=True):
    """绘制各项指标柱状图"""
    plt.figure(figsize=(10, 6))
    # 排序
    df_sorted = results_df.sort_values(by=metric_name, ascending=ascending)

    bars = sns.barplot(x='Model', y=metric_name, data=df_sorted,
                       palette=[COLORS[m] for m in df_sorted['Model']])

    plt.title(f'Model Comparison - {metric_name}', fontsize=16, fontweight='bold', pad=15)
    plt.ylabel(metric_name, fontsize=12)
    plt.xlabel('')
    plt.xticks(rotation=15, fontsize=11)

    # 顶部添加数值标签
    for p in bars.patches:
        bars.annotate(f'{p.get_height():.4f}',
                      (p.get_x() + p.get_width() / 2., p.get_height()),
                      ha='center', va='bottom',
                      fontsize=10, color='black', xytext=(0, 5),
                      textcoords='offset points', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(FINAL_OUTPUT_DIR, f"Comparison_{metric_name}.pdf"))
    plt.close()


def plot_trajectory_comparison(plot_data, target_col='SpeedAvg_10m', steps=150):
    """绘制风速轨迹同框对比图 (前150步)[cite: 7]"""
    plt.figure(figsize=(16, 6))

    # 画真实值
    plt.plot(plot_data['True'][:steps], label='Ground Truth', color='black', linewidth=3, zorder=10)

    # 画各个模型预测值
    for model_name in MODEL_INFO.keys():
        if model_name in plot_data:
            plt.plot(plot_data[model_name][:steps], label=f'{model_name}',
                     color=COLORS[model_name], linewidth=2, alpha=0.8, linestyle='--')

    plt.title(f'Wind Speed Trajectory Prediction ({target_col}) - First {steps} Steps',
              fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Time Steps (10 mins/step)', fontsize=12)
    plt.ylabel('Wind Speed (m/s)', fontsize=12)
    plt.legend(loc='upper right', ncol=3)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FINAL_OUTPUT_DIR, f"Trajectory_Comparison.pdf"))
    plt.close()


def plot_error_distribution_kde(error_data):
    """绘制所有模型的误差分布密度图 (KDE)"""
    plt.figure(figsize=(12, 6))

    for model_name, errors in error_data.items():
        sns.kdeplot(errors, label=model_name, color=COLORS[model_name], fill=True, alpha=0.15, linewidth=2)

    plt.axvline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    plt.title('Prediction Error Distribution Density (10m Height)', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Error (Predicted - True) [m/s]', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.legend()
    plt.xlim(-5, 5)  # 限制X轴范围让图更好看

    plt.tight_layout()
    plt.savefig(os.path.join(FINAL_OUTPUT_DIR, f"Error_Distribution_KDE.pdf"))
    plt.close()


# ==================== 5. 主执行逻辑 ====================
def main():
    print("=" * 60)
    print("🚀 开始读取所有模型的预测结果并生成报告图表...")
    print("=" * 60)

    model_metrics = []
    plot_data = {'True': None}
    error_data = {}

    # 读取数据并计算指标
    for model_name, folder_dir in MODEL_INFO.items():
        csv_path = os.path.join(folder_dir, f"{model_name}_full_predictions.csv")

        if not os.path.exists(csv_path):
            print(f"⚠️ 跳过: 找不到 {csv_path}")
            continue

        df = pd.read_csv(csv_path)

        true_cols = [f'True_{col}' for col in TARGET_COLS]
        pred_cols = [f'Pred_{col}' for col in TARGET_COLS]

        y_true = df[true_cols].values
        y_pred = df[pred_cols].values

        # 记录指标
        mse, rmse, mae, r2 = calculate_metrics(y_true, y_pred)
        model_metrics.append({
            'Model': model_name, 'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R2': r2
        })

        # 记录绘图用的时序数据 (以 10m 高度为例)
        if plot_data['True'] is None:
            plot_data['True'] = df['True_SpeedAvg_10m'].values
        plot_data[model_name] = df['Pred_SpeedAvg_10m'].values

        # 记录计算误差分布的数据
        error_data[model_name] = df['Pred_SpeedAvg_10m'].values - df['True_SpeedAvg_10m'].values
        print(f"✅ 成功加载数据: {model_name}")

    if not model_metrics:
        print("❌ 未找到任何数据文件，请先运行5个模型代码生成 CSV。")
        return

    results_df = pd.DataFrame(model_metrics)

    # 1. 绘制各指标柱状图
    print("\n🎨 正在绘制指标柱状图...")
    plot_metrics_bar(results_df, 'MSE', ascending=True)
    plot_metrics_bar(results_df, 'R2', ascending=False)

    # 2. 绘制时序对比轨迹图
    print("🎨 正在绘制预测轨迹对比图...")
    plot_trajectory_comparison(plot_data, steps=150)

    # 3. 绘制残差密度分布图
    print("🎨 正在绘制误差分布 KDE 图...")
    plot_error_distribution_kde(error_data)

    # 4. 生成Markdown表格打印
    print("\n" + "=" * 60)
    print("📋 【实验结果汇总表格】")
    print("=" * 60)
    print(results_df.to_markdown(index=False, floatfmt=".4f"))

    print(f"\n🎉 完美！所有图表已超清导出至文件夹: ./{FINAL_OUTPUT_DIR}/")
    print("您可以直接将这些 PDF 矢量图插入您的 LaTeX 报告中了！")


if __name__ == '__main__':
    main()