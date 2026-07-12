import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from datasets import load_dataset
import os
import math

OUTPUT_DIR = "results_transformer"
os.makedirs(OUTPUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

STEPS_PER_HOUR = 6
HISTORY_HOURS = 8
PREDICT_HOURS = 16

SEQ_LEN = HISTORY_HOURS * STEPS_PER_HOUR
PRED_LEN = int(PREDICT_HOURS * STEPS_PER_HOUR)
BATCH_SIZE = 128
EPOCHS = 100
LR_CANDIDATES = [0.01, 0.005, 0.001, 0.0005, 0.0001]


# ----------------- 数据严谨加载与处理 -----------------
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
    df = df.interpolate(method='linear', limit_direction='both')
    df['hour'], df['month'] = df[time_col].dt.hour, df[time_col].dt.month
    df['hour_sin'], df['hour_cos'] = np.sin(2 * np.pi * df['hour'] / 24), np.cos(2 * np.pi * df['hour'] / 24)
    df['month_sin'], df['month_cos'] = np.sin(2 * np.pi * df['month'] / 12), np.cos(2 * np.pi * df['month'] / 12)
    return df.drop(columns=[time_col])


def load_and_preprocess_all():
    print("\n>>> 开始数据加载与严谨预处理 (使用官方 Splits)...")
    train_df = load_and_merge_split("train")
    val_df = load_and_merge_split("val")
    test_df = load_and_merge_split("test")
    train_df = preprocess_features(train_df)
    val_df = preprocess_features(val_df)
    test_df = preprocess_features(test_df)

    speed_cols = [c for c in train_df.columns if 'Speed' in c]
    target_cols = ['SpeedAvg_10m', 'SpeedAvg_50m', 'SpeedAvg_100m']
    target_idxs = [list(train_df.columns).index(col) for col in target_cols]

    # 计算 IQR 边界
    iqr_bounds = {}
    for col in speed_cols:
        Q1, Q3 = train_df[col].quantile(0.25), train_df[col].quantile(0.75)
        IQR = Q3 - Q1
        iqr_bounds[col] = (Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)

    # 边界裁剪
    for col in speed_cols:
        lower, upper = iqr_bounds[col]
        train_df[col] = train_df[col].clip(lower=lower, upper=upper)
        val_df[col] = val_df[col].clip(lower=lower, upper=upper)
        test_df[col] = test_df[col].clip(lower=lower, upper=upper)

    # 标准化
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_df.values)
    val_scaled = scaler.transform(val_df.values)
    test_scaled = scaler.transform(test_df.values)

    print(f"预处理完成。特征数量: {train_scaled.shape[1]}")
    print(f"数据量分布 -> Train: {len(train_scaled)} | Val: {len(val_scaled)} | Test: {len(test_scaled)}")

    return train_scaled, val_scaled, test_scaled, target_idxs, target_cols, scaler


class WindSpeedDataset(Dataset):
    def __init__(self, data, target_idxs, seq_len, pred_len):
        self.data, self.target_idxs, self.seq_len, self.pred_len = data, target_idxs, seq_len, pred_len

    def __len__(self): return len(self.data) - self.seq_len - self.pred_len + 1

    def __getitem__(self, index):
        x = self.data[index: index + self.seq_len, :]
        y = self.data[index + self.seq_len: index + self.seq_len + self.pred_len, self.target_idxs]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


# ----------------- 增强型 Transformer 模型与功能 -----------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x): return x + self.pe[:, :x.size(1)]


class EnhancedTransformerModel(nn.Module):
    def __init__(self, input_size, seq_len, pred_len, num_targets, d_model=64, nhead=4, num_layers=2, dropout=0.2):
        super().__init__()
        self.embedding = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=seq_len)
        self.dropout = nn.Dropout(p=dropout)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
                                                   dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Sequential(
            nn.Linear(d_model * seq_len, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, pred_len * num_targets)
        )
        self.pred_len, self.num_targets = pred_len, num_targets

    def forward(self, x):
        x = self.dropout(self.pos_encoder(self.embedding(x)))
        out = self.transformer_encoder(x).reshape(x.size(0), -1)
        return self.fc(out).view(out.size(0), self.pred_len, self.num_targets)


def train_model(model, train_loader, val_loader, criterion, optimizer, epochs, model_name, current_lr, patience=7):
    model.to(DEVICE)
    best_val_loss, epochs_no_improve = float('inf'), 0
    model_save_path = os.path.join(OUTPUT_DIR, f"best_{model_name}_lr_{current_lr}.pth")
    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for x_batch, y_batch in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x_batch.to(DEVICE)), y_batch.to(DEVICE))
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = sum(criterion(model(x.to(DEVICE)), y.to(DEVICE)).item() for x, y in val_loader)

        avg_train, avg_val = train_loss / len(train_loader), val_loss / len(val_loader)
        history['train_loss'].append(avg_train);
        history['val_loss'].append(avg_val)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), model_save_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if (epoch + 1) % 5 == 0 or epochs_no_improve == patience:
            print(f"    [Epoch {epoch + 1:03d}/{epochs}] Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")
        if epochs_no_improve >= patience:
            print(f"    ⚠️ 触发早停机制，提前结束。")
            break
    return best_val_loss, model_save_path, history


def evaluate_model(model, loader, scaler, target_idxs):
    model.eval()
    predictions, actuals = [], []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            predictions.append(model(x_batch.to(DEVICE)).cpu().numpy())
            actuals.append(y_batch.numpy())
    pred_flat = np.concatenate(predictions, axis=0).reshape(-1, len(target_idxs))
    act_flat = np.concatenate(actuals, axis=0).reshape(-1, len(target_idxs))
    dp, da = np.zeros((len(pred_flat), scaler.n_features_in_)), np.zeros((len(act_flat), scaler.n_features_in_))
    for i, idx in enumerate(target_idxs):
        dp[:, idx], da[:, idx] = pred_flat[:, i], act_flat[:, i]
    pr, ar = scaler.inverse_transform(dp)[:, target_idxs], scaler.inverse_transform(da)[:, target_idxs]
    return mean_squared_error(ar, pr), np.sqrt(mean_squared_error(ar, pr)), mean_absolute_error(ar, pr), r2_score(ar,
                                                                                                                  pr), ar, pr


def plot_loss_curve(history, model_name):
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_loss'], label='Train Loss', color='blue')
    plt.plot(history['val_loss'], label='Val Loss', color='red')
    plt.title(f'{model_name} - Learning Curve')
    plt.legend();
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, f'{model_name}_loss_curve.pdf'), format='pdf', dpi=300);
    plt.close()


def plot_results(actuals, predictions, model_name, target_cols):
    plt.figure(figsize=(15, 12))
    for i, col in enumerate(target_cols):
        plt.subplot(3, 1, i + 1)
        plot_len = min(2000, len(actuals))
        plt.plot(actuals[:plot_len, i], label=f'True {col}', color='blue', alpha=0.7)
        plt.plot(predictions[:plot_len, i], label=f'{model_name} Pred', color='red', alpha=0.7)
        plt.title(f'{model_name} - {col} (First 2000 Steps)')
        plt.legend();
        plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f'{model_name}_predictions_plot.pdf'), format='pdf', dpi=300);
    plt.close()


if __name__ == '__main__':
    print("=" * 50 + "\n[Enhanced Transformer Model] 初始化...\n" + "=" * 50)
    train_scaled, val_scaled, test_scaled, target_idxs, target_cols, scaler = load_and_preprocess_all()

    train_loader = DataLoader(WindSpeedDataset(train_scaled, target_idxs, SEQ_LEN, PRED_LEN), batch_size=BATCH_SIZE,
                              shuffle=True)
    val_loader = DataLoader(WindSpeedDataset(val_scaled, target_idxs, SEQ_LEN, PRED_LEN), batch_size=BATCH_SIZE,
                            shuffle=False)
    test_loader = DataLoader(WindSpeedDataset(test_scaled, target_idxs, SEQ_LEN, PRED_LEN), batch_size=BATCH_SIZE,
                             shuffle=False)

    model_name = "Transformer_Enhanced"
    criterion = nn.HuberLoss()
    best_overall_val_loss, best_lr, best_path, best_history = float('inf'), None, "", None

    print(f"\n🚀 开始自动化调参 (Grid Search) - 候选集: {LR_CANDIDATES}")
    for lr in LR_CANDIDATES:
        print(f"\n---> 测试 Learning Rate: {lr}")
        model = EnhancedTransformerModel(train_scaled.shape[1], SEQ_LEN, PRED_LEN, len(target_idxs))
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        val_loss, path, history = train_model(model, train_loader, val_loader, criterion, optimizer, EPOCHS, model_name,
                                              lr)
        print(f"    ⭐ 本轮最佳验证集 Loss: {val_loss:.4f}")
        if val_loss < best_overall_val_loss:
            best_overall_val_loss, best_lr, best_path, best_history = val_loss, lr, path, history

    print("=" * 50)
    print(f"🎯 调参完成！最佳 Learning Rate: {best_lr} (最低验证集 Loss: {best_overall_val_loss:.4f})")

    plot_loss_curve(best_history, model_name)
    best_model = EnhancedTransformerModel(train_scaled.shape[1], SEQ_LEN, PRED_LEN, len(target_idxs)).to(DEVICE)
    best_model.load_state_dict(torch.load(best_path, weights_only=True))

    v_mse, v_rmse, v_mae, v_r2, _, _ = evaluate_model(best_model, val_loader, scaler, target_idxs)
    print(f"\n📊 【验证集指标 (Val)】 MSE: {v_mse:.4f} | R2: {v_r2:.4f}")
    t_mse, t_rmse, t_mae, t_r2, act, pred = evaluate_model(best_model, test_loader, scaler, target_idxs)
    print(f"🏆 【测试集指标 (Test)】 MSE: {t_mse:.4f} | R2: {t_r2:.4f}\n")
    plot_results(act, pred, model_name, target_cols)

    print("💾 正在导出预测数据供综合对比使用...")
    df_export = pd.DataFrame()
    for i, col in enumerate(target_cols):
        df_export[f'True_{col}'] = act[:, i]
        df_export[f'Pred_{col}'] = pred[:, i]

    export_path = os.path.join(OUTPUT_DIR, f"{model_name}_full_predictions.csv")
    df_export.to_csv(export_path, index=False)
    print(f"✅ 数据已导出至: {export_path}")