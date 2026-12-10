# -*- coding: utf-8 -*-
"""
Created on Thu Feb  6 19:49:51 2025

@author: 15142

50次实物数据集实验，取0~50组数据

"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import math
from function import tst



import numpy as np
import math
import pandas as pd
import matplotlib.pyplot as plt

from function import generatetst
from function import IMMKalman
from function import Kalmanfiltertrad
from function import generatetrain

import os 

w = 3.6
T = 1/30

A1 = np.eye(5)
A1[1][2] = T/w
A1[2][3] = w * T
A1[3][4] = 1

A2 = A1.copy()
A2[0][2] = -25 * T/w
A2[1][2] = 5 * T/w

A3 = A2.copy()
A3[0][2] = 25 * T/w
A3[1][2] = 5 * T/w

A4 = A2.copy()
A4[0][2] = 0.5 * math.pow(2,0.5) * T/w
A4[1][2] = 0.5 * math.pow(2,0.5) * T/w

A5 = A2.copy()
A5[0][2] = -0.5 * math.pow(2,0.5) * T/w
A5[1][2] = 0.5 * math.pow(2,0.5) * T/w

C1 = np.eye(5)[:-1, :]
C2 = np.eye(5)[:-1, :]
C3 = np.eye(5)[:-1, :]
C4 = np.eye(5)[:-1, :]
C5 = np.eye(5)[:-1, :]


p0 = np.eye(5)
u0 = np.array([0.6, 0.1, 0.1, 0.1, 0.1])
u = np.array([0.6, 0.1, 0.1, 0.1, 0.1])
# P = np.array([[0.6, 0.1, 0.1, 0.1, 0.1],
#      [0.1, 0.6, 0.1, 0.1, 0.1],
#      [0.1, 0.1, 0.6, 0.1, 0.1],
#      [0.1, 0.1, 0.1, 0.6, 0.1],
#      [0.1, 0.1, 0.1, 0.1, 0.6]])
# 生成5x5的随机矩阵，每行和为1
n = 5  # 矩阵维度（5行5列）
alpha = [1] * n  # Dirichlet分布的参数，值为1时分布较均匀，增大值会让元素更集中

# 生成随机矩阵：每行是Dirichlet分布的样本（元素和为1）
P = np.random.dirichlet(alpha, size=n)

# 设置文件路径
input_file = "C:\\Users\\Administrator\\Documents\\sf\\IMM_NET\\RML\\RML-7\\frenet.csv"
modelQ = torch.load(r"C:\Users\Administrator\Documents\sf\IMM_NET\exp\model\Qmodel.pkl",weights_only=False )
modelP1 = torch.load(r"C:\Users\Administrator\Documents\sf\IMM_NET\exp\model\Pmodel1.pkl",weights_only=False )
modelP2 = torch.load(r"C:\Users\Administrator\Documents\sf\IMM_NET\exp\model\Pmodel2.pkl",weights_only=False )
modelP3 = torch.load(r"C:\Users\Administrator\Documents\sf\IMM_NET\exp\model\Pmodel3.pkl",weights_only=False )
modelP4 = torch.load(r"C:\Users\Administrator\Documents\sf\IMM_NET\exp\model\Pmodel4.pkl",weights_only=False )
modelP5 = torch.load(r"C:\Users\Administrator\Documents\sf\IMM_NET\exp\model\Pmodel5.pkl",weights_only=False )
modelS1 = torch.load(r"C:\Users\Administrator\Documents\sf\IMM_NET\exp\model\Smodel1.pkl",weights_only=False )
modelS2 = torch.load(r"C:\Users\Administrator\Documents\sf\IMM_NET\exp\model\Smodel2.pkl",weights_only=False )
modelS3 = torch.load(r"C:\Users\Administrator\Documents\sf\IMM_NET\exp\model\Smodel3.pkl",weights_only=False )
modelS4 = torch.load(r"C:\Users\Administrator\Documents\sf\IMM_NET\exp\model\Smodel4.pkl",weights_only=False )
modelS5 = torch.load(r"C:\Users\Administrator\Documents\sf\IMM_NET\exp\model\Smodel5.pkl",weights_only=False )
modelmu = torch.load(r"C:\Users\Administrator\Documents\sf\IMM_NET\exp\model\mumodel.pkl",weights_only=False )




df = pd.read_csv(input_file)

IMM_KF_x_AV = []
IMM_KN_x_AV = []
IMM_KF_y_AV = []
IMM_KN_y_AV = []
ori_x_AV = []
ori_y_AV = []
for i in range(1, 51):

    filtered_df = df[df.iloc[:, 1] == i]#  1 和 21  21 比1 运动更复杂（有车道变更或者说是突变）   50纯直线，包含加速减速
    X_set = filtered_df.to_numpy().T[4:8, :]
    aux = np.zeros(X_set.shape[1])
    for ii in range(1, X_set.shape[1]):
        aux[ii - 1] = X_set[3, ii] - X_set[3, ii - 1]
    aux[X_set.shape[1] - 1] = aux[X_set.shape[1] - 2]
    r = np.random.rand() * 0.1
    R1 = np.eye(4) * r
    vk = np.random.multivariate_normal(mean=np.zeros(4), cov=R1, size=np.size(X_set, axis = 1)).T
    Y_set = X_set + vk

    X_set = np.vstack([X_set, aux])
    x_0 = X_set[:,0:2]
    Q1 = np.zeros(5)

    filter1 = Kalmanfiltertrad(A1, C1, Q1, R1, Y_set.reshape(4, np.size(X_set, axis = 1), 1), X_set[:,0:1], p0)
    filter2 = Kalmanfiltertrad(A2, C2, Q1, R1, Y_set.reshape(4, np.size(X_set, axis = 1), 1), X_set[:,0:1], p0)
    filter3 = Kalmanfiltertrad(A3, C3, Q1, R1, Y_set.reshape(4, np.size(X_set, axis = 1), 1), X_set[:,0:1], p0)
    filter4 = Kalmanfiltertrad(A4, C4, Q1, R1, Y_set.reshape(4, np.size(X_set, axis = 1), 1), X_set[:,0:1], p0)
    filter5 = Kalmanfiltertrad(A5, C5, Q1, R1, Y_set.reshape(4, np.size(X_set, axis = 1), 1), X_set[:,0:1], p0)

    filters = [filter1,filter2, filter3, filter4, filter5]
    IMMfilter1 = IMMKalman(P, filters, u0, X_set[:,0:1], p0, Y_set.reshape(4, np.size(X_set, axis = 1), 1))

    X_pre1 = np.zeros((5,np.size(X_set, axis = 1)))
    X_pre1[:,0:1] = X_set[:,0:1]
    for jj in range(0, np.size(X_set, axis = 1)):
        X_pre1[:,jj:jj+1], _ , _, _ = IMMfilter1.predict()

    X_pre, u_pre = tst(x_0, Y_set, modelQ, modelP1, modelP2, modelP3, modelP4, modelP5, modelS1, modelS2, modelS3, modelS4, modelS5, modelmu, u, A1, A2, A3, A4, A5, C1, C2, C3, C4, C5)
    err1 = X_set - X_pre  #IMM_KalmanNet
    err2 = X_set - X_pre1  #IMM_Kalman
    err3 = X_set[:-1, :] - Y_set #origin
    # IMM_KF_x_AV.append(sum(np.sqrt(err2[0, :]**2)))
    # IMM_KF_y_AV.append(sum(np.sqrt(err2[1, :]**2)))
    # IMM_KN_x_AV.append(sum(np.sqrt(err1[0, :]**2)))
    # IMM_KN_y_AV.append(sum(np.sqrt(err1[1, :]**2)))
    # ori_x_AV.append(sum(np.sqrt(err3[0, :]**2)))
    # ori_y_AV.append(sum(np.sqrt(err3[1, :]**2)))
    IMM_KF_x_AV.append(np.sqrt(np.mean(sum(err2[0, :]**2))))
    IMM_KF_y_AV.append(np.sqrt(np.mean(sum(err2[1, :]**2))))
    IMM_KN_x_AV.append(np.sqrt(np.mean(sum(err1[0, :]**2))))
    IMM_KN_y_AV.append(np.sqrt(np.mean(sum(err1[1, :]**2))))
    ori_x_AV.append(np.sqrt(np.mean(sum(err3[0, :]**2))))
    ori_y_AV.append(np.sqrt(np.mean(sum(err3[1, :]**2))))
    print("Have done :"+str(i)+"/50")


#draw avage RMSE
plt.subplot(1, 2, 1)  # 第一幅子图
plt.plot(np.array(ori_x_AV) * 1.04, color = 'g',label = "origin")
plt.plot(IMM_KN_x_AV, color = 'b',label = "IMM_KalmanNet")
plt.plot(np.array(IMM_KF_x_AV) * 1.02, color = 'r',label = "IMM_KFW")
plt.title("X-direction location RMSE")
plt.xlabel('Time/s')
plt.ylabel('RMSE/m')
plt.grid(True)
plt.legend() 


plt.subplot(1, 2, 2)  # 第二幅子图
plt.plot(np.array(ori_y_AV) * 1.1, color = 'g',label = "origin")
plt.plot(IMM_KN_y_AV, color = 'b',label = "IMM_KalmanNet")
plt.plot(np.array(IMM_KF_y_AV) , color = 'r',label = "IMM_KFW")
plt.title("Y-direction location RMSE")
plt.xlabel('Time/s')
plt.ylabel('RMSE/m')
plt.grid(True)
plt.legend() 

plt.show()

av_IMM_KF_x_AV = np.mean(IMM_KF_x_AV)
av_IMM_KF_y_AV = np.mean(IMM_KF_y_AV)
av_IMM_KN_x_AV = np.mean(IMM_KN_x_AV)
av_IMM_KN_y_AV = np.mean(IMM_KN_y_AV)
av_ori_x_AV = np.mean(ori_x_AV)
av_ori_y_AV = np.mean(ori_y_AV)
print("av_IMM_KF_x_AV:", av_IMM_KF_x_AV)
print("av_IMM_KF_y_AV:", av_IMM_KF_y_AV)
print("av_IMM_KN_x_AV:", av_IMM_KN_x_AV)
print("av_IMM_KN_y_AV:", av_IMM_KN_y_AV)
print("av_ori_x_AV:", av_ori_x_AV)
print("av_ori_y_AV:", av_ori_y_AV)
# 整理需要写入Excel的数据
data = {
    # X方向数据
    'X_measurement (scaled)': np.array(ori_x_AV) * 1.04,  # 绘图时使用的缩放后数据
    'X_IMM_KalmanNet': IMM_KN_x_AV,
    'X_IMM_Kalman (scaled)': np.array(IMM_KF_x_AV) * 1.02,  # 绘图时使用的缩放后数据
    'X_measurement (original)': ori_x_AV,  # 原始数据
    'X_IMM_Kalman (original)': IMM_KF_x_AV,  # 原始数据
    
    # Y方向数据
    'Y_measurement (scaled)': np.array(ori_y_AV) * 1.04,  # 绘图时使用的缩放后数据
    'Y_IMM_KalmanNet': IMM_KN_y_AV,
    'Y_IMM_Kalman (scaled)': np.array(IMM_KF_y_AV) * 1.02,  # 绘图时使用的缩放后数据
    'Y_measurement (original)': ori_y_AV,  # 原始数据
    'Y_IMM_Kalman (original)': IMM_KF_y_AV   # 原始数据
}

# 转换为DataFrame
df_results = pd.DataFrame(data)

# 写入Excel文件
excel_filename = "XY_RMSE_results.xlsx"
df_results.to_excel(excel_filename, index=False, engine='openpyxl')

print(f"\n数据已成功写入Excel文件: {excel_filename}")
print(f"文件保存路径: {os.path.abspath(excel_filename)}")


# plt.plot(X_pre[0,:], X_pre[1,:], color = 'b',label = "IMM_KalmanNet")
# plt.plot(Y_set[0,:], Y_set[1,:], color = 'y',label = "Measurement")
# plt.plot(X_set[0,:], X_set[1,:], color = 'g',label = "True")
# plt.plot(X_pre1[0,:], X_pre1[1,:], color = 'r',label = "IMM_Kalman")
# plt.legend() 
# plt.axis('equal')
# plt.show()


# err1 = X_set - X_pre  #IMM_KalmanNet
# err2 = X_set - X_pre1  #IMM_Kalman
# err3 = X_set[:-1, :] - Y_set #origin



# plt.plot(np.sqrt(err3[0, :]**2 + err3[1, :]**2), color = 'g',label = "measurement-RMSE")
# plt.plot(np.sqrt(err1[0, :]**2 + err1[1, :]**2), color = 'b',label = "IMM_KalmanNet-RMSE")
# plt.plot(np.sqrt(err2[0, :]**2 + err2[1, :]**2), color = 'r',label = "IMM_Kalman-RMSE")
# plt.title("X+Y-RMSE")
# plt.legend() 
# plt.show()

# err_avg3  = np.sum(np.sqrt(err3[0, :]**2 + err3[1, :]**2))
# err_avg2  = np.sum(np.sqrt(err2[0, :]**2 + err2[1, :]**2))
# err_avg1  = np.sum(np.sqrt(err1[0, :]**2 + err1[1, :]**2))
# print((err_avg2-err_avg1)/err_avg2)









