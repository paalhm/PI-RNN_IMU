#!/usr/bin/env python3
# Physics-informed Deep RNN for Attitude Estimation:
# The model predicts Euler angles from IMU and magnetometer, using GRU or LSTM layers.
# Physics is used both in the input features (sensor-derived angles) and in the loss function,
# which combines geodesic SO(3) rotation matrix error and squared angle error:
#    L = α·mean(θ_SO3) + (1–α)·mean(θ_SO3²),
# where θ_SO3 = acos(0.5·(trace(R_estᵀ·R_true) – 1))
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import numpy as np
import random

# ------------------------------------------------------------------------------------------
# Device selection (Apple GPU via MPS)
# ------------------------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ------------------------------------------------------------------------------------------
# Parameters
# ------------------------------------------------------------------------------------------
layerType = "GRU"
magType = "mag"
delta_g = 0.2
seq_len = 200
stride = 20
T_total = 500
dt = 0.01
learning_rate = 0.005
epochs = 10
weight_decay = 0.0001
hidden_size = 128  
num_layers = 3     
dropout = 0.2
weights = torch.tensor([1.0, 1.0, 1.0], device=device)
alpha = 0.2  # Weight for mean angle vs mean squared angle in loss

# ------------------------------------------------------------------------------------------
# Set seeds
# ------------------------------------------------------------------------------------------
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# ------------------------------------------------------------------------------------------
# IMU Simulator
# ------------------------------------------------------------------------------------------
def integrate_euler_from_omega(w_imu, dt):
    T = w_imu.shape[0]
    euler = torch.zeros(T, 3)
    for i in range(1, T):
        phi, theta = euler[i-1, 0], euler[i-1, 1]
        c, s = torch.cos, torch.sin

        Tmat = torch.tensor([
            [1, s(phi)*s(theta)/c(theta), c(phi)*s(theta)/(c(theta)+1e-10)],
            [0, c(phi), -s(phi)],
            [0, s(phi)/c(theta), c(phi)/(c(theta)+1e-10)]
        ])

        euler[i, :] = euler[i-1, :] + dt * Tmat @ w_imu[i-1, :]
    return euler

def simulate_imu(t, w_imu_true, acc_nav_traj):
    T = w_imu_true.shape[0]
    euler_angles = integrate_euler_from_omega(w_imu_true, dt)
    f_imu = torch.zeros(T, 3)
    m_imu = torch.zeros(T, 3)

    for i in range(T):
        phi, theta, psi = euler_angles[i, 0], euler_angles[i, 1], euler_angles[i, 2]
        c, s = torch.cos, torch.sin

        Rmat = torch.tensor([
            [c(psi)*c(theta), c(psi)*s(theta)*s(phi)-s(psi)*c(phi), c(psi)*s(theta)*c(phi)+s(psi)*s(phi)],
            [s(psi)*c(theta), s(psi)*s(theta)*s(phi)+c(psi)*c(phi), s(psi)*s(theta)*c(phi)-c(psi)*s(phi)],
            [-s(theta),       c(theta)*s(phi),                      c(theta)*c(phi)]
        ])

        f_imu[i, :] = (Rmat.T @ acc_nav_traj[i, :])
        m_nav = torch.tensor([13559.0, 921.0, 50209.0])
        m_imu[i, :] = Rmat.T @ m_nav

    # Sensor drift/noise models    
    noise_std = 0.01
    acc_bias = 0 * torch.tensor([0.1, 0.0, -0.1])
    gyro_bias = 0 * torch.tensor([0.01, -0.01, -0.02])

    f_imu += acc_bias + noise_std * torch.randn_like(f_imu)
    w_imu = w_imu_true + gyro_bias + noise_std * torch.randn_like(w_imu_true)

    return f_imu, w_imu, m_imu, euler_angles

# ------------------------------------------------------------------------------------------
# Slicer
# ------------------------------------------------------------------------------------------
def slice_sequences(data, labels, seq_len, stride=1):
    X, Y = [], []
    for i in range(0, data.shape[0] - seq_len, stride):
        X.append(data[i:i+seq_len])
        Y.append(labels[i+seq_len-1])
    return torch.stack(X), torch.stack(Y)

# ------------------------------------------------------------------------------------------
# Generate synthetic data
# ------------------------------------------------------------------------------------------
t = torch.arange(0, T_total, dt)
T = t.shape[0]

phase = 2 * np.pi * torch.rand(1)
amp = 0.05 + 0.05 * torch.rand(1)
w_imu_true = torch.zeros(T, 3)
w_imu_true[:, 0] = amp * torch.sin(0.5 * t + phase) + 0.2 * amp * torch.cos(0.2 * t)
w_imu_true[:, 1] = amp * torch.cos(0.3 * t - phase) - 0.4 * amp * torch.sin(0.2 * t)
w_imu_true[:, 2] = amp * torch.sin(0.1 * t) + 0.1 * amp * torch.sin(0.1 * t + phase)

acc_nav_true = torch.zeros(T, 3)
acc_nav_true[:, 2] = -9.81 + 0.05 * torch.rand(1)

f_imu, w_imu, m_imu, euler_angles = simulate_imu(t, w_imu_true, acc_nav_true)

# Use static roll and pitch as input when acc_norm is within the range g = 9.81 +- delta_g
def static_roll_pitch_from_acc(f_imu, g=9.81, delta_g=delta_g):
    fx, fy, fz = f_imu[:, 0], f_imu[:, 1], f_imu[:, 2]
    acc_norm = torch.norm(f_imu, dim=1)

    # Trust static values for phi/theta only when g = 9.81 +- delta_g
    is_static = (acc_norm > (g - delta_g)) & (acc_norm < (g + delta_g))

    phi_acc = torch.zeros_like(fx)
    theta_acc = torch.zeros_like(fx)
    phi_acc[is_static] = torch.atan2(fy[is_static], fz[is_static])
    theta_acc[is_static] = torch.atan2(-fx[is_static], torch.sqrt(fy[is_static]**2 + fz[is_static]**2))

    static_flag = is_static.float().unsqueeze(1)  # Vector of true and false entries

    return phi_acc.unsqueeze(1), theta_acc.unsqueeze(1), static_flag

phi_acc, theta_acc, static_flag = static_roll_pitch_from_acc(f_imu)
compass = euler_angles[:, 2].unsqueeze(1)

if magType == "compass":
    print(f"Compass + acc2RP")
    x_long = torch.cat([f_imu, w_imu, compass, phi_acc, theta_acc, static_flag], dim=1)
    dimX = 10  # 6 + 1 (compass) + 2 (phi/theta) + 1 (flag)
elif magType == "mag":
    print(f"Magnetometer + acc2RP")
    x_long = torch.cat([f_imu, w_imu, m_imu, phi_acc, theta_acc, static_flag], dim=1)
    dimX = 12  # 9 + 2 + 1
elif magType == "basic":
    print(f"Magnetometer")
    x_long = torch.cat([f_imu, w_imu, m_imu], dim=1)
    dimX = 9   
else:
    raise ValueError("Unsupported magType.")

y_long = euler_angles

X, Y = slice_sequences(x_long, y_long, seq_len, stride=stride)

# ------------------------------------------------------------------------------------------
# Normalize and move to device
# ------------------------------------------------------------------------------------------
mean = X.mean(dim=(0, 1), keepdim=True)
std = X.std(dim=(0, 1), keepdim=True) + 1e-8
X_norm = (X - mean) / std
X_norm = X_norm.to(device)
Y = Y.to(device)

# ------------------------------------------------------------------------------------------
# Create dataset and loader
# ------------------------------------------------------------------------------------------
dataset = TensorDataset(X_norm, Y)
loader = DataLoader(dataset, batch_size=32, shuffle=True)  # adjust batch size if GPU memory is low


# ------------------------------------------------------------------------------------------
# Pure PyTorch batch Euler-to-matrix for SO(3) loss
# ------------------------------------------------------------------------------------------
def euler_to_matrix_batch_torch(euler_tensor):
    # euler_tensor: [batch, 3] -- roll, pitch, yaw
    roll = euler_tensor[:, 0]
    pitch = euler_tensor[:, 1]
    yaw = euler_tensor[:, 2]
    cr = torch.cos(roll);  sr = torch.sin(roll)
    cp = torch.cos(pitch); sp = torch.sin(pitch)
    cy = torch.cos(yaw);   sy = torch.sin(yaw)
    batch_size = euler_tensor.shape[0]
    R = torch.zeros((batch_size, 3, 3), device=euler_tensor.device, dtype=euler_tensor.dtype)
    R[:, 0, 0] = cy * cp
    R[:, 0, 1] = cy * sp * sr - sy * cr
    R[:, 0, 2] = cy * sp * cr + sy * sr
    R[:, 1, 0] = sy * cp
    R[:, 1, 1] = sy * sp * sr + cy * cr
    R[:, 1, 2] = sy * sp * cr - cy * sr
    R[:, 2, 0] = -sp
    R[:, 2, 1] = cp * sr
    R[:, 2, 2] = cp * cr
    return R

def so3_weighted_loss(y_pred, y_true, alpha=0.5):
    R_pred = euler_to_matrix_batch_torch(y_pred)
    R_true = euler_to_matrix_batch_torch(y_true)
    R_err = torch.matmul(R_pred.transpose(1, 2), R_true)
    trace = R_err[:, 0, 0] + R_err[:, 1, 1] + R_err[:, 2, 2]
    angle = torch.acos(torch.clamp((trace - 1) / 2, -0.99999, 0.99999))
    
    # Weighted sum of mean and mean squared error
    return alpha * torch.mean(angle) + (1 - alpha) * torch.mean(angle ** 2)

# ------------------------------------------------------------------------------------------
# Attitude RNN
# ------------------------------------------------------------------------------------------
class AttitudeRNN(nn.Module):
    def __init__(self, dimX):
        super().__init__()
        if layerType == "GRU":
            self.rnn = nn.GRU(input_size=dimX, hidden_size=hidden_size, num_layers=num_layers,
                              batch_first=True, dropout=dropout)
        elif layerType == "LSTM":
            self.rnn = nn.LSTM(input_size=dimX, hidden_size=hidden_size, num_layers=num_layers,
                               batch_first=True, dropout=dropout)
        else:
            raise ValueError("Unsupported layerType. Use 'LSTM' or 'GRU'.")

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 3)
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])

# ------------------------------------------------------------------------------------------
# Training
# ------------------------------------------------------------------------------------------
model = AttitudeRNN(dimX).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
loss_history = []

for epoch in range(epochs):
    model.train()
    epoch_loss = 0.0
    all_preds = []
    all_labels = []
    for X_batch, Y_batch in loader:
        optimizer.zero_grad()
        y_pred = model(X_batch)
        loss = so3_weighted_loss(y_pred, Y_batch, alpha)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        # collect for epoch-wide metrics
        all_preds.append(y_pred.detach().cpu())
        all_labels.append(Y_batch.detach().cpu())
    if epoch % 1 == 0 or epoch == epochs - 1:
        # For logging, compute mean and RMSE angle in deg
        all_preds = torch.cat(all_preds, dim=0).to(device)
        all_labels = torch.cat(all_labels, dim=0).to(device)

        R_pred = euler_to_matrix_batch_torch(all_preds)
        R_true = euler_to_matrix_batch_torch(all_labels)
        R_err = torch.matmul(R_pred.transpose(1,2), R_true)
        trace = R_err[:,0,0] + R_err[:,1,1] + R_err[:,2,2]
        angle = torch.acos(torch.clamp((trace-1)/2, -1.0, 1.0))
        mean_deg = torch.mean(angle) * 180/np.pi
        rmse_deg = torch.sqrt(torch.mean(angle**2)) * 180/np.pi
        print(f"Epoch {epoch:4d}/{epochs}: Loss = {loss.item():.5f} | Mean = {mean_deg:.2f} deg | RMSE = {rmse_deg:.2f} deg")

# ------------------------------------------------------------------------------------------
# --- Evaluation ---
# ------------------------------------------------------------------------------------------
model.eval()
all_preds = []

with torch.no_grad():
    for X_batch in DataLoader(torch.tensor(X_norm, dtype=torch.float32), batch_size=64):
        X_batch = X_batch.to(device)
        y_batch_pred = model(X_batch)
        all_preds.append(y_batch_pred.cpu())
    y_eval = torch.cat(all_preds, dim=0)
    R_pred = euler_to_matrix_batch_torch(y_eval)
    R_true = euler_to_matrix_batch_torch(Y)
    R_err = torch.matmul(R_pred.transpose(1,2), R_true)
    trace = R_err[:,0,0] + R_err[:,1,1] + R_err[:,2,2]
    angle = torch.acos(torch.clamp((trace-1)/2, -1.0, 1.0))
    mean_deg = torch.mean(angle) * 180/np.pi
    rmse_deg = torch.sqrt(torch.mean(angle**2)) * 180/np.pi
    print(f"Final Mean Angle Error [deg]: {mean_deg:.2f}")
    print(f"Final RMSE Angle Error [deg]: {rmse_deg:.2f}")

# ------------------------------------------------------------------------------------------
# Plot Results (still in Euler angles for interpretability)
# ------------------------------------------------------------------------------------------
y_eval_deg = y_eval.cpu().numpy() * 180 / np.pi
y_true_deg = Y.cpu().numpy() * 180 / np.pi
angle_deg = angle.cpu().numpy()

plt.figure(figsize=(14, 8))
labels = ['Roll', 'Pitch', 'Yaw']
for i in range(3):
    plt.subplot(3, 1, i + 1)
    plt.plot(y_true_deg[:, i], '--', label=f'{labels[i]} True')
    plt.plot(y_eval_deg[:, i], '-', label=f'{labels[i]} Est')
    plt.title(f'{labels[i]} Angle (deg)')
    plt.legend()
    plt.grid(True)

plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(angle_deg)
plt.title("Rotation Matrix Angle Error (deg)")
plt.xlabel("Sample")
plt.ylabel("Angle Error (deg)")
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(loss_history)
plt.title("Training Loss (weighted angle + squared angle)")
plt.xlabel("Epoch")
plt.grid(True)

plt.tight_layout()
plt.show()