# -*- coding: utf-8 -*-
"""
Created on Wed Feb  5 11:10:43 2025

@author: 15142
"""

import numpy as np
import math
import torch
import torch.nn as nn
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def generatetrain(NUM, L, A, C):
    n = 5
    m = 4
    #q = 0

    H_set = np.zeros((n * m, L, NUM))
    S_set = np.zeros((m * m, L, NUM))
    X_set = np.zeros((n, L, NUM))
    Y_set = np.zeros((m, L, NUM))
    P_set = np.zeros((n ** 2, L, NUM))
    Q = []
    R = []

    for ii in range(NUM):
        q = np.random.rand() * 0.001
        r = np.random.rand() * 0.1
        Q1 = np.eye(n) * q
        R1 = np.eye(m) * r
        wk = np.random.multivariate_normal(mean=np.zeros(n), cov=Q1, size=L).T
        vk = np.random.multivariate_normal(mean=np.zeros(m), cov=R1, size=L).T
        Q.append(np.cov(wk))
        R.append(np.cov(vk))
        xk = np.random.randn(n, L)
        yk = np.random.rand(m, L)
        xk[:, 0] = np.array([np.random.randint(-2, 2), np.random.randint(10, 25), np.random.randint(5, 10), np.random.randint(-1, 1), np.random.randint(-5, 5)])
        yk[:, 0] = np.dot(C, xk[:, 0]) + vk[:, 0]

        for jj in range(1, L):
            xk[:, jj:jj + 1] = np.dot(A, xk[:, jj - 1:jj]) + wk[:, jj:jj + 1]
            yk[:, jj:jj + 1] = np.dot(C, xk[:, jj:jj + 1]) + vk[:, jj:jj + 1]

        X_set[:, :, ii] = xk
        Y_set[:, :, ii] = yk

        # KF
        P_k = np.eye(n)
        x_k = xk[:, 0:1]

        for jj in range(1,L):
            P_k1 = np.dot(A, np.dot(P_k, A.T)) + Q1
            P_set[:, jj, ii] = P_k1.flatten()
            H_k = np.dot(np.dot(P_k1, C.T), np.linalg.inv(np.dot(np.dot(C, P_k1), C.T) + R1))
            S_k = np.dot(np.dot(C, P_k1), C.T) + R1
            x_k = np.dot(A, x_k) + np.dot(H_k, (yk[:, jj:jj + 1] - np.dot(C, np.dot(A, x_k))))
            P_k = np.dot((np.eye(n) - np.dot(H_k, C)), P_k1)
            H_set[:, jj, ii] = H_k.flatten()
            S_set[:, jj, ii] = S_k.flatten()
    return X_set, Y_set, H_set, S_set, Q, R, P_set


def generatetst(NUM, L, A1, C1, A2, C2, A3, C3, A4, C4, A5, C5):
    n = 5
    m = 4
    X_set = np.zeros((n, L, NUM))
    Y_set = np.zeros((m, L, NUM))
    Q = []
    R = []
    mu = []

    for ii in range(NUM):
        q = np.random.rand() * 0.001
        r = np.random.rand() * 0.1
        Q1 = np.eye(n) * q
        R1 = np.eye(m) * r
        wk = np.random.multivariate_normal(mean=np.zeros(n), cov=Q1, size=L).T
        vk = np.random.multivariate_normal(mean=np.zeros(m), cov=R1, size=L).T
        xk = np.random.randn(n, L)
        yk = np.random.rand(m, L)
        Q.append(np.cov(wk))
        R.append(np.cov(vk))
        A = A1
        C = C1
        xk[:, 0] = np.array(
            [np.random.randint(-2, 2), np.random.randint(10, 25), np.random.randint(5, 10), np.random.randint(-1, 1),
             np.random.randint(-5, 5)])
        yk[:, 0] = np.dot(C, xk[:, 0]) + vk[:, 0]
        mu1 = np.ones((1, L))

        for jj in range(1, L):
            ind = np.random.choice([1, 2, 3], p=[0.998, 0.001, 0.001])

            mu1[:, jj] = ind
            if ind == 1:
                A = A1
                C = C1
            elif ind == 2:
                A = A2
                C = C2
            elif ind == 3:
                A = A3
                C = C3


            xk[:, jj:jj + 1] = np.dot(A, xk[:, jj - 1:jj]) + wk[:, jj:jj + 1]
            yk[:, jj:jj + 1] = np.dot(C, xk[:, jj:jj + 1]) + vk[:, jj:jj + 1]

        X_set[:, :, ii] = xk
        Y_set[:, :, ii] = yk
        mu.append(mu1)

    return X_set, Y_set, Q, R, mu


class Kalmanfiltertrad:
    def __init__(self,A,C,Q,R,Y,x0,p0):
        self.A = A
        self.C = C
        self.Q = Q
        self.R = R
        self.Y = Y
        self.X_pre = x0
        self.P_0 = p0
        self.ii = 0
        self.P_1 = 0
        self.state_dim = A.shape[0]
        
    def predict(self):
        self.P_1 = np.dot(self.A,np.dot(self.P_0,self.A.T)) + self.Q
        H = np.dot(self.P_1,np.dot(self.C.T,np.linalg.inv(np.dot(self.C,np.dot(self.P_1,self.C.T))+self.R)))
        self.X_pre = np.dot(self.A,self.X_pre) + np.dot(H,(self.Y[:,self.ii,:] - np.dot(self.C,np.dot(self.A,self.X_pre))))
        self.P_0 = np.dot((np.eye(self.state_dim) - np.dot(H,self.C)),self.P_1)
        self.ii += 1
        return self.X_pre
    
    def IMMpre(self,x,p):
        self.P_0 = p
        self.X_pre = x
        self.P_1 = np.dot(self.A,np.dot(self.P_0,self.A.T)) + self.Q
        H = np.dot(self.P_1,np.dot(self.C.T,np.linalg.inv(np.dot(self.C,np.dot(self.P_1,self.C.T))+self.R)))
        self.X_pre = np.dot(self.A,self.X_pre) + np.dot(H,(self.Y[:,self.ii,:] - np.dot(self.C,np.dot(self.A,self.X_pre))))
        self.P_0 = np.dot((np.eye(self.state_dim) - np.dot(H,self.C)),self.P_1)
        self.ii += 1

        return self.X_pre,self.P_0
        
    
# class IMMKalman:
#     def __init__(self,P,filters,u0,x0,p0,Y):
#         self.P = P
#         self.n = len(filters)
#         self.filters = filters
#         self.u =u0
#         self.Y = Y
#         self.kk = 0
#         self.X_pre = []
#         self.state_dim = x0.shape[0]
#         for ii in range(self.n):
#             self.X_pre.append(x0)
#         self.P_pre = []
#         for ii in range(self.n):
#             self.P_pre.append(p0)

#     def predict(self):
        c_mean = np.zeros((self.n,))
        for ii in range(self.n):
            c_mean += self.P[ii,:]*self.u[ii]
        c_mean = c_mean.reshape(self.n,1)
        mu = np.zeros((self.n,self.n))
        for ii in range(self.n):
            mu[ii,:] = self.P[ii,:]*self.u[ii]/c_mean.reshape(self.n)
        mu1 = np.zeros((self.n,self.n))
        for ii in range(self.n):
            mu1[ii,:] = self.P[ii,:]*self.u[ii]
        X0 = []
        P0 = []
        for jj in range(self.n):
            X0.append(np.zeros((self.state_dim,1)))
            P0.append(np.zeros((self.state_dim,self.state_dim)))
            for ii in range(self.n):
                X0[jj] += np.dot(self.X_pre[ii],mu[ii,jj])
            for ii in range(self.n):
                P0[jj] += mu[ii,jj] * (self.P_pre[ii] + np.dot((self.X_pre[ii]-X0[jj]),(self.X_pre[ii]-X0[jj]).T))
        
        for jj in range(self.n):
            self.X_pre[jj],self.P_pre[jj] = self.filters[jj].IMMpre(X0[jj],P0[jj])
        
        v = []
        S = []
        a = np.zeros((self.n,1))
        for jj in range(self.n):
            v.append(self.Y[:,self.kk,:] - np.dot(self.filters[jj].C,np.dot(self.filters[jj].A,X0[jj])))
            S.append(np.dot(self.filters[jj].C,np.dot(self.filters[jj].P_1,self.filters[jj].C.T)) + self.filters[jj].R)
            N = len(S[jj])/2
            a[jj,:] = math.exp(-0.5*np.dot(v[jj].T,np.dot(np.linalg.inv(S[jj]),v[jj])))/(math.pow(2*math.pi,N)*math.pow(abs(np.linalg.det(S[jj])),0.5))
        c = np.sum(a*c_mean)
        self.u = (a*c_mean)/c
        X_out = np.zeros((self.state_dim,1))
        for jj in range(self.n):
            X_out += self.u[jj] * self.X_pre[jj]
        self.kk += 1
        return X_out, self.u, mu1.flatten(), a
class IMMKalman:
    def __init__(self, P, filters, u0, x0, p0, Y):
        self.P = P  # 转移概率矩阵
        self.n = len(filters)  # 模型数量
        self.filters = filters  # 各个模型的卡尔曼滤波器
        self.u = u0  # 模型概率
        self.Y = Y  # 观测数据
        self.kk = 0  # 当前时刻
        self.X_pre = []  # 各模型的预测状态
        self.state_dim = x0.shape[0]  # 状态维度
        
        # 初始化预测状态
        for ii in range(self.n):
            self.X_pre.append(x0.copy())
        
        # 初始化预测协方差
        self.P_pre = []
        for ii in range(self.n):
            self.P_pre.append(p0.copy())
        
        # 添加数值稳定性参数
        self.eps = 1e-10  # 防止除以零的小值
        self.reg = 1e-6   # 矩阵正则化参数

    def predict(self):
        # 计算混合概率c_mean
        c_mean = np.zeros((self.n,))
        for ii in range(self.n):
            c_mean += self.P[ii, :] * self.u[ii]
        c_mean = c_mean.reshape(self.n, 1)
        
        # 确保c_mean数值稳定
        c_mean = np.clip(c_mean, self.eps, 1.0 - self.eps)
        
        # 计算混合权重mu
        mu = np.zeros((self.n, self.n))
        for ii in range(self.n):
            # 避免除以零
            denom = np.clip(c_mean.reshape(self.n), self.eps, None)
            mu[ii, :] = self.P[ii, :] * self.u[ii] / denom
        
        # 计算mu1 (用于输出)
        mu1 = np.zeros((self.n, self.n))
        for ii in range(self.n):
            mu1[ii, :] = self.P[ii, :] * self.u[ii]
        
        # 混合各模型的状态和协方差
        X0 = []
        P0 = []
        for jj in range(self.n):
            X0.append(np.zeros((self.state_dim, 1)))
            P0.append(np.zeros((self.state_dim, self.state_dim)))
            
            # 混合状态
            for ii in range(self.n):
                X0[jj] += np.dot(self.X_pre[ii], mu[ii, jj].reshape(1, 1))
            
            # 混合协方差
            for ii in range(self.n):
                diff = self.X_pre[ii] - X0[jj]
                P0[jj] += mu[ii, jj] * (self.P_pre[ii] + np.dot(diff, diff.T))
        
        # 各模型独立预测
        for jj in range(self.n):
            self.X_pre[jj], self.P_pre[jj] = self.filters[jj].IMMpre(X0[jj], P0[jj])
        
        # 计算似然函数a和归一化常数c
        v = []
        S = []
        a = np.zeros((self.n, 1))
        for jj in range(self.n):
            # 计算innovation (残差)
            pred_meas = np.dot(self.filters[jj].C, np.dot(self.filters[jj].A, X0[jj]))
            v_jj = self.Y[:, self.kk, :] - pred_meas
            v.append(v_jj)
            
            # 计算innovation协方差S，并添加正则化防止奇异
            S_jj = np.dot(self.filters[jj].C, np.dot(self.filters[jj].P_1, self.filters[jj].C.T)) + self.filters[jj].R
            # 添加正则化项确保矩阵正定
            S_jj += self.reg * np.eye(S_jj.shape[0])
            S.append(S_jj)
            
            # 计算似然函数a (高斯分布的概率密度)
            try:
                # 计算行列式，确保数值稳定
                det_S = np.linalg.det(S_jj)
                # 处理接近零的行列式
                if abs(det_S) < self.eps:
                    det_S = self.eps
                    # 警告：矩阵接近奇异
                    # print(f"Warning: Model {jj} has near-singular covariance matrix")
                
                N = S_jj.shape[0]  # 观测维度（原代码中len(S[jj])/2可能有误）
                exponent = -0.5 * np.dot(v_jj.T, np.dot(np.linalg.inv(S_jj), v_jj))
                
                # 防止指数溢出
                if exponent < -700:  # 超过exp能处理的最小值
                    a_jj = self.eps
                else:
                    a_jj = math.exp(exponent) / (math.pow(2 * math.pi, N/2) * math.pow(abs(det_S), 0.5))
                
                a[jj, :] = np.clip(a_jj, self.eps, None)  # 确保似然不为零
                
            except np.linalg.LinAlgError:
                # 处理矩阵求逆失败的情况
                a[jj, :] = self.eps
                print(f"Warning: Singular matrix in model {jj}, using default likelihood")
        
        # 计算归一化常数c，并处理可能为零的情况
        c = np.sum(a * c_mean)
        if c < self.eps:
            # 当c接近零时，使用平均分布避免除以零
            # print("Warning: Normalization constant is near zero, using uniform distribution")
            self.u = np.ones_like(self.u) / self.n
        else:
            # 正常更新模型概率
            self.u = (a * c_mean) / c
            # 确保概率和为1（数值误差修正）
            self.u = self.u / np.sum(self.u)
        
        # 计算混合输出状态
        X_out = np.zeros((self.state_dim, 1))
        for jj in range(self.n):
            X_out += self.u[jj] * self.X_pre[jj]
        
        self.kk += 1
        return X_out, self.u, mu1.flatten(), a

class GRUModelQ(nn.Module):
    def __init__(self, input_size, num_layers, output_size):
        super(GRUModelQ, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.gru = nn.GRU(64, 128, num_layers, batch_first=True)
        self.fc2 = nn.Linear(128, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out, _ = self.gru(out)
        out = self.relu(out)
        out = self.fc2(out[:, -1, :])
        return out


def trainQ(X_set, Q_set, mu, A1, A2, A3, A4, A5, batch_size=64):
    Q_set = Q_set * 10e3
    m = X_set.shape[0]
    L = X_set.shape[1]
    NUM = X_set.shape[2] 
    p = Q_set.shape[0] 

    input_size = m
    num_layers = 1
    output_size = p
    learning_rate = 0.001
    epochs = 5000

    model = GRUModelQ(input_size, num_layers, output_size).cuda()


    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):

        batch_indices = np.random.choice(NUM, batch_size, replace=False)
        batch_loss = 0

        for Ni in batch_indices:
            Li = 2 + np.random.randint(L - 2)
            ind = mu[Ni][0, Li - 2]
            if ind == 1:
                A = A1
            elif ind == 2:
                A = A2
            elif ind == 3:
                A = A3
            elif ind == 4:
                A = A4
            elif ind == 5:
                A = A5
            x = X_set[:, Li - 1, Ni] - np.dot(A, X_set[:, Li - 2, Ni])
            x = x.reshape(1, m)
            x = torch.tensor([x]).float().cuda()
            d = Q_set[:, Ni]
            d = d.reshape(1, p)
            d = torch.tensor([d]).float().cuda()


            output = model(x)
            loss = loss_function(output, d)
            batch_loss += loss.item()


            loss.backward()


        optimizer.step()
        optimizer.zero_grad()
        
        if (epoch + 1) % 100 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {batch_loss / batch_size:.4f}")

    return model

class GRUModelP(nn.Module):
    def __init__(self, input_size, num_layers, output_size):
        super(GRUModelP, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.gru = nn.GRU(64, 128, num_layers, batch_first=True)
        self.fc2 = nn.Linear(128, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out, _ = self.gru(out)
        out = self.relu(out)
        out = self.fc2(out[:, -1, :])
        return out

def trainP(X_set, P_set, Q_set, batch_size=64):
    P_set = P_set * 100
    m = X_set.shape[0]
    n = Q_set.shape[0]
    L = X_set.shape[1]
    NUM = X_set.shape[2]
    p = P_set.shape[0]

    input_size = m + n
    num_layers = 1
    output_size = p
    learning_rate = 0.001
    epochs = 4000

    model = GRUModelQ(input_size, num_layers, output_size).cuda()

    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        batch_indices = np.random.choice(NUM, batch_size, replace=False)
        batch_loss = 0

        for Ni in batch_indices:
            Li = 2 + np.random.randint(L - 2)
            x1 = X_set[:, Li - 1, Ni] - X_set[:, Li - 2, Ni]
            x1 = x1.reshape(1, m)
            x2 = Q_set[:, Ni]
            x2 = x2.reshape(1, n)
            x = np.hstack((x1, x2))
            x = torch.tensor([x]).float().cuda()
            d = P_set[:, Li, Ni]
            d = d.reshape(1, p)
            d = torch.tensor([d]).float().cuda()

            output = model(x)
            loss = loss_function(output, d)
            batch_loss += loss.item()

            loss.backward()

        optimizer.step()
        optimizer.zero_grad()
        
        if (epoch + 1) % 100 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {batch_loss / batch_size:.4f}")

    return model

class GRUModelS(nn.Module):
    def __init__(self, input_size, num_layers, output_size):
        super(GRUModelS, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.gru = nn.GRU(128, 64, num_layers, batch_first=True)
        self.fc2 = nn.Linear(64, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out, _ = self.gru(out)
        out = self.relu(out)
        out = self.fc2(out[:, -1, :])
        return out


def trainS(X_set, Y_set, P_set, S_set, A, C, batch_size=64):
    m = P_set.shape[0]
    n = Y_set.shape[0]
    L = X_set.shape[1]
    NUM = X_set.shape[2]
    p = S_set.shape[0]

    input_size = m + 2 * n
    num_layers = 1
    output_size = p
    learning_rate = 0.001
    epochs = 5000


    model = GRUModelQ(input_size, num_layers, output_size).cuda()

    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        batch_indices = np.random.choice(NUM, batch_size, replace=False)
        batch_loss = 0

        for Ni in batch_indices:
            Li = 2 + np.random.randint(L - 2)
            x1 = P_set[:, Li, Ni]
            x1 = x1.reshape(1, m)
            x2 = Y_set[:, Li, Ni] - np.dot(np.dot(C, A), X_set[:, Li - 1, Ni])
            x2 = x2.reshape(1, n)
            x3 = Y_set[:, Li, Ni] - Y_set[:, Li - 1, Ni]
            x3 = x3.reshape(1, n)
            x = np.hstack((x1, x2, x3))
            x = torch.tensor([x]).float().cuda()
            d = S_set[:, Li, Ni] * 100
            d = d.reshape(1, p)
            d = torch.tensor([d]).float().cuda()


            output = model(x)
            loss = loss_function(output, d)
            batch_loss += loss.item()


            loss.backward()

        optimizer.step()
        optimizer.zero_grad()
        
        if (epoch + 1) % 100 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {batch_loss / batch_size:.4f}")


    return model

class Modelmu(nn.Module):
    def __init__(self, input_size, output_size):
        super(Modelmu, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out[:, -1, :])
        return out


def trainmu(u_set, mu_set, batch_size=64):
    m = u_set.shape[0]
    L = mu_set.shape[1]
    NUM = mu_set.shape[2]
    p = mu_set.shape[0]

    input_size = m
    output_size = p
    learning_rate = 0.001
    epochs = 1000

    model = Modelmu(input_size, output_size).cuda()

    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        batch_indices = np.random.choice(NUM, batch_size, replace=False)
        batch_loss = 0

        for Ni in batch_indices:
            Li = 1 + np.random.randint(L - 1)
            x = u_set[:, Li - 1, Ni]
            x = x.reshape(1, m)
            x = torch.tensor([x]).float().cuda()
            d = mu_set[:, Li, Ni]
            d = d.reshape(1, p) * 10
            d = torch.tensor([d]).float().cuda()

            output = model(x)
            loss = loss_function(output, d)
            batch_loss += loss.item()

            loss.backward()

        optimizer.step()
        optimizer.zero_grad()
        
        if (epoch + 1) % 100 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {batch_loss / batch_size:.4f}")

    return model
   

def tst(x_0, Y_set, modelQ, modelP1, modelP2, modelP3, modelP4, modelP5, modelS1, modelS2, modelS3, modelS4, modelS5, modelmu, u, A1, A2, A3, A4, A5, C1, C2, C3, C4, C5):
    aux = np.zeros(Y_set.shape[1] + 1)
    for ii in range(1, Y_set.shape[1]):
        aux[ii - 1] = Y_set[3, ii] - Y_set[3, ii - 1]
    aux[Y_set.shape[1] - 1] = aux[Y_set.shape[1] - 2]
    aux[Y_set.shape[1]] = aux[Y_set.shape[1] - 2]
    num = 5#修改运动学模型数量
    n = x_0.shape[0]
    L = Y_set.shape[1]
    X_grosspre = np.zeros((n,L))
    X_grosspre[:,0:2] = x_0
    X_pre1 = np.zeros((n,L))
    X_pre1[:,0] = x_0[:,0]
    X_pre1[:,1] = np.dot(A1,x_0[:,0])
    X_pre2 = np.zeros((n,L))
    X_pre2[:,0] = x_0[:,0]
    X_pre2[:,1] = np.dot(A2,x_0[:,0])
    X_pre3 = np.zeros((n,L))
    X_pre3[:,0] = x_0[:,0]
    X_pre3[:,1] = np.dot(A3,x_0[:,0])
    X_pre4 = np.zeros((n, L))
    X_pre4[:, 0] = x_0[:, 0]
    X_pre4[:, 1] = np.dot(A4, x_0[:, 0])
    X_pre5 = np.zeros((n, L))
    X_pre5[:, 0] = x_0[:, 0]
    X_pre5[:, 1] = np.dot(A5, x_0[:, 0])
    X_pre = []
    for ii in range(num):
        X_pre.append(x_0[:,1:2])
    u_pre = np.zeros((num,L))
    u_pre[:,0] = np.array([0.798, 0.001, 0.001, 0.1, 0.1])
    u_pre[:,1] = np.array([0.798, 0.001, 0.001, 0.1, 0.1])
    
    for kk in range(2,L):
        # print(kk)
        xu = u.reshape(1,num)
        x = torch.tensor([xu]).float().cuda()
        m = modelmu(x)
        m = m.detach().cpu().numpy()
        mu = m.reshape(num,num)
        c_mean = np.sum(mu, axis=0)
        mu = mu/mu.sum(axis = 0)


        x = X_grosspre[:, kk - 1] - np.dot(A1, X_grosspre[:, kk - 2]) * u_pre[0, kk - 2] - np.dot(A2, X_grosspre[:, kk - 2]) * u_pre[1, kk - 2] - np.dot(A3, X_grosspre[:, kk - 2]) * u_pre[2, kk - 2] - np.dot(A4, X_grosspre[:, kk - 2]) * u_pre[3, kk - 2] - np.dot(A5, X_grosspre[:, kk - 2]) * u_pre[4, kk - 2]
        x = x.reshape(1,n)
        x = torch.tensor([x]).float().cuda()
        q = modelQ(x)
        q = q.detach().cpu().numpy()
        q = q/10e3


        X0 = []
        X1 = []
        for jj in range(num):
            X0.append(np.zeros((n,1)))
            for ii in range(num):
                X0[jj] += np.dot(X_pre[ii],mu[ii,jj])




        #运动模型1
        x1 = X0[0] - X_pre1[:, kk - 2:kk - 1]
        x1 = x1.reshape(1,5)
        x = np.hstack((x1, q))
        x = torch.tensor([x]).float().cuda()
        p = modelP1(x)
        p = p.detach().cpu().numpy()
        p = p/100

        x2 = Y_set[:, kk:kk+1] - np.dot(np.dot(C1, A1), X0[0])
        x2 = x2.reshape(1,4)
        x3 = Y_set[:, kk] - Y_set[:, kk - 1]
        x3 = x3.reshape(1,4)
        x = np.hstack((p, x2, x3))
        x = torch.tensor([x]).float().cuda()
        s1 = modelS1(x)
        s1 = s1.detach().cpu().numpy()
        s1 = s1/100
        s1 = s1.reshape(4,4)

        h = np.dot(np.dot(p.reshape(5,5), C1.T), np.linalg.inv(s1))
        h = h.reshape(5,4)
        x2 = x2.reshape(4,1)
        a1 = math.exp(-0.5*np.dot(x2.T,np.dot(np.linalg.inv(s1),x2)))/(math.pow(2*math.pi,2.5)*math.pow(abs(np.linalg.det(s1)),0.5))

        X_pre1[:, kk:kk+1] = np.dot(A1, X0[0]) + np.dot(h, x2)
        X_pre1[:, kk][-1] = aux[kk+1] + np.random.normal(0, 0.1, 1)


        #运动模型2
        x1 = X0[1] - X_pre2[:, kk - 2:kk - 1]
        x1 = x1.reshape(1,5)
        x = np.hstack((x1, q))
        x = torch.tensor([x]).float().cuda()
        p = modelP2(x)
        p = p.detach().cpu().numpy()
        p = p/100

        x2 = Y_set[:, kk:kk+1] - np.dot(np.dot(C2, A2), X0[1])
        x2 = x2.reshape(1,4)
        x3 = Y_set[:, kk] - Y_set[:, kk - 1]
        x3 = x3.reshape(1,4)
        x = np.hstack((p, x2, x3))
        x = torch.tensor([x]).float().cuda()
        s2 = modelS2(x)
        s2 = s2.detach().cpu().numpy()
        s2 = s2/100
        s2 = s2.reshape(4,4)

        h = np.dot(np.dot(p.reshape(5,5), C2.T), np.linalg.inv(s2))
        h = h.reshape(5,4)
        x2 = x2.reshape(4,1)
        a2 = math.exp(-0.5*np.dot(x2.T,np.dot(np.linalg.inv(s2),x2)))/(math.pow(2*math.pi,2.5)*math.pow(abs(np.linalg.det(s2)),0.5))

        X_pre2[:, kk:kk+1] = np.dot(A2, X0[1]) + np.dot(h, x2)
        X_pre2[:, kk][-1] = aux[kk+1] + np.random.normal(0, 0.1, 1)

        #运动模型3
        x1 = X0[2] - X_pre3[:, kk - 2:kk - 1]
        x1 = x1.reshape(1,5)
        x = np.hstack((x1, q))
        x = torch.tensor([x]).float().cuda()
        p = modelP3(x)
        p = p.detach().cpu().numpy()
        p = p/100

        x2 = Y_set[:, kk:kk+1] - np.dot(np.dot(C3, A3), X0[2])
        x2 = x2.reshape(1,4)
        x3 = Y_set[:, kk] - Y_set[:, kk - 1]
        x3 = x3.reshape(1,4)
        x = np.hstack((p, x2, x3))
        x = torch.tensor([x]).float().cuda()
        s3 = modelS3(x)
        s3 = s3.detach().cpu().numpy()
        s3 = s3/100
        s3 = s3.reshape(4,4)

        h = np.dot(np.dot(p.reshape(5,5), C3.T), np.linalg.inv(s3))
        h = h.reshape(5,4)
        x2 = x2.reshape(4,1)
        a3 = math.exp(-0.5*np.dot(x2.T,np.dot(np.linalg.inv(s3),x2)))/(math.pow(2*math.pi,2.5)*math.pow(abs(np.linalg.det(s3)),0.5))

        X_pre3[:, kk:kk+1] = np.dot(A3, X0[2]) + np.dot(h, x2)
        X_pre3[:, kk][-1] = aux[kk + 1] + np.random.normal(0, 0.1, 1)

        # 运动模型4
        x1 = X0[3] - X_pre4[:, kk - 2:kk - 1]
        x1 = x1.reshape(1, 5)
        x = np.hstack((x1, q))
        x = torch.tensor([x]).float().cuda()
        p = modelP4(x)
        p = p.detach().cpu().numpy()
        p = p / 100

        x2 = Y_set[:, kk:kk + 1] - np.dot(np.dot(C4, A4), X0[3])
        x2 = x2.reshape(1, 4)
        x3 = Y_set[:, kk] - Y_set[:, kk - 1]
        x3 = x3.reshape(1, 4)
        x = np.hstack((p, x2, x3))
        x = torch.tensor([x]).float().cuda()
        s4 = modelS4(x)
        s4 = s4.detach().cpu().numpy()
        s4 = s4 / 100
        s4 = s4.reshape(4, 4)

        h = np.dot(np.dot(p.reshape(5, 5), C4.T), np.linalg.inv(s4))
        h = h.reshape(5, 4)
        x2 = x2.reshape(4, 1)
        a4 = math.exp(-0.5 * np.dot(x2.T, np.dot(np.linalg.inv(s4), x2))) / (math.pow(2 * math.pi, 2.5) * math.pow(abs(np.linalg.det(s4)), 0.5))

        X_pre4[:, kk:kk + 1] = np.dot(A4, X0[3]) + np.dot(h, x2)
        X_pre4[:, kk][-1] = aux[kk + 1] + np.random.normal(0, 0.1, 1)

        # 运动模型5
        x1 = X0[4] - X_pre5[:, kk - 2:kk - 1]
        x1 = x1.reshape(1, 5)
        x = np.hstack((x1, q))
        x = torch.tensor([x]).float().cuda()
        p = modelP5(x)
        p = p.detach().cpu().numpy()
        p = p / 100

        x2 = Y_set[:, kk:kk + 1] - np.dot(np.dot(C5, A5), X0[4])
        x2 = x2.reshape(1, 4)
        x3 = Y_set[:, kk] - Y_set[:, kk - 1]
        x3 = x3.reshape(1, 4)
        x = np.hstack((p, x2, x3))
        x = torch.tensor([x]).float().cuda()
        s5 = modelS5(x)
        s5 = s5.detach().cpu().numpy()
        s5 = s5 / 100
        s5 = s5.reshape(4, 4)

        h = np.dot(np.dot(p.reshape(5, 5), C5.T), np.linalg.inv(s5))
        h = h.reshape(5, 4)
        x2 = x2.reshape(4, 1)
        a5 = math.exp(-0.5 * np.dot(x2.T, np.dot(np.linalg.inv(s5), x2))) / (math.pow(2 * math.pi, 2.5) * math.pow(abs(np.linalg.det(s5)), 0.5))

        X_pre5[:, kk:kk + 1] = np.dot(A5, X0[4]) + np.dot(h, x2)
        X_pre5[:, kk][-1] = aux[kk + 1] + np.random.normal(0, 0.1, 1)


        c = a1 * c_mean[0] + a2 * c_mean[1] + a3 * c_mean[2] + a4 * c_mean[3] + a5 * c_mean[4]
        if c < 1e-16:
            a = [a1, a2, a3, a4, a5]
            a[a.index(max(a))] = 1
            a1 = a[0]
            a2 = a[1]
            a3 = a[2]
            a4 = a[3]
            a5 = a[4]
            c = a1 * c_mean[0] + a2 * c_mean[1] + a3 * c_mean[2] + a4 * c_mean[3] + a5 * c_mean[4]
        u[0] = a1 * c_mean[0] / c
        u[1] = a2 * c_mean[1] / c
        u[2] = a3 * c_mean[2] / c
        u[3] = a4 * c_mean[3] / c
        u[4] = a5 * c_mean[4] / c


        u_pre[:,kk] = u
        X_grosspre[:,kk] = X_pre1[:, kk] * u[0] + X_pre2[:, kk] * u[1] + X_pre3[:, kk] * u[2] + X_pre4[:, kk] * u[3] + X_pre5[:, kk] * u[4]
        X_pre = [X_pre1[:, kk:kk+1], X_pre2[:, kk:kk+1], X_pre3[:, kk:kk+1], X_pre4[:, kk:kk+1], X_pre5[:, kk:kk+1]]

    return X_grosspre, u_pre

                
