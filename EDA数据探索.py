import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
import os

# 创建保存 EDA 图表的专属文件夹
OUTPUT_DIR = "EDA_Visualizations"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =====================================================================
# 1. 完全保留原有的数据加载与特征工程方法，不做任何删减
# =====================================================================
def load_and_merge_split(split_name):
    print(f"    正在下载/加载 {split_name} 集...")
    dataset_10m = load_dataset("Antajitters/WindSpeed_10m", split=split_name).to_pandas()
    dataset_50m = load_dataset("Antajitters/WindSpeed_50m", split=split_name).to_pandas()
    dataset_100m = load_dataset("Antajitters/WindSpeed_100m", split=split_name).to_pandas()

    time_col = 'Date & Time Stamp'
    dataset_10m.rename(columns={c: f"{c}_10m" for c in dataset_10m.columns if c != time_col}, inplace=True)
    dataset_50m.rename(columns={c: f"{c}_50m" for c in dataset_50m.columns if c != time_col}, inplace=True)
    dataset_100m.rename(columns={c: f"{c}_100m" for c in dataset_100m.columns if c != time_col}, inplace=True)

    df = pd.merge(dataset_10m, dataset_50m, on=time_col, how='inner')
    df = pd.merge(df, dataset_100m, on=time_col, how='inner')
    df[time_col] = pd.to_datetime(df[time_col])
    return df


def preprocess_features(df):
    time_col = 'Date & Time Stamp'
    # 线性插值修复缺失值
    df = df.interpolate(method='linear', limit_direction='both')

    # 周期性时间编码
    df['hour'], df['month'] = df[time_col].dt.hour, df[time_col].dt.month
    df['hour_sin'], df['hour_cos'] = np.sin(2 * np.pi * df['hour'] / 24), np.cos(2 * np.pi * df['hour'] / 24)
    df['month_sin'], df['month_cos'] = np.sin(2 * np.pi * df['month'] / 12), np.cos(2 * np.pi * df['month'] / 12)

    return df.drop(columns=[time_col])


# =====================================================================
# 2. 核心图表生成逻辑
# =====================================================================
def generate_eda_plots():
    print("=" * 60)
    print("🚀 开始进行探索性数据分析 (EDA)...")
    print("=" * 60)

    # 学术规范要求：EDA 和特征分布探索通常只在训练集（Train Split）上进行，以防止验证集/测试集信息泄露
    train_df = load_and_merge_split("train")
    train_df = preprocess_features(train_df)

    # 将处理结束的数据导出csv
    csv_path = os.path.join(OUTPUT_DIR, "processed_train_data.csv")
    train_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"✅ 预处理完成的数据已成功导出至: {csv_path}")

    target_cols = ['SpeedAvg_10m', 'SpeedAvg_50m', 'SpeedAvg_100m']

    # ---------------------------------------------------------
    # 图 1：绘制目标风速概率密度分布图
    # ---------------------------------------------------------
    print("\n📊 正在绘制多高度目标风速分布图...")
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    for i, col in enumerate(target_cols):
        # 绘制核密度估计图(KDE)，展示风速的真实偏态分布
        sns.kdeplot(data=train_df, x=col, fill=True, label=col, color=colors[i], alpha=0.4, linewidth=2)

    plt.title("Probability Density Distribution of Wind Speeds at Different Heights", fontsize=14, fontweight='bold')
    plt.xlabel("Wind Speed (m/s)", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.legend(title="Target Heights")
    plt.tight_layout()

    dist_path = os.path.join(OUTPUT_DIR, "Target_Distribution.png")
    plt.savefig(dist_path, dpi=300)
    plt.close()
    print(f"✅ 分布图已保存至: {dist_path}")

    # ---------------------------------------------------------
    # 图 2：绘制特征相关性热力图 (Correlation Heatmap)
    # ---------------------------------------------------------
    print("\n🔥 正在绘制核心特征相关性热力图...")
    plt.figure(figsize=(14, 12))

    # 计算皮尔逊相关系数矩阵
    corr_matrix = train_df.corr()

    # 提取对角线下半部分，使热力图更美观（可选）
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    sns.heatmap(corr_matrix,
                mask=mask,
                annot=False,  # 特征较多，关闭数值显示避免杂乱
                cmap='coolwarm',
                center=0,
                square=True,
                linewidths=0.5,
                cbar_kws={"shrink": .8})

    plt.title("Correlation Heatmap of Multi-Height Meteorological Features", fontsize=16, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    heatmap_path = os.path.join(OUTPUT_DIR, "Correlation_Heatmap.png")
    plt.savefig(heatmap_path, dpi=300)
    plt.close()
    print(f"✅ 热力图已保存至: {heatmap_path}")
    print("=" * 60)
    print("🎉 EDA 图表生成完毕")


if __name__ == "__main__":
    generate_eda_plots()