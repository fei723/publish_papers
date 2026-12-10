# -*- coding: utf-8 -*-
"""
Created on Thu Feb  6 19:49:51 2025

@author: 15142
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import math
from function import tst



from parameters_tst import A1, A2, A3, A4, A5, C1, C2, C3, C4, C5, Y_set, x_0, u,X_set, X_pre1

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


X_pre, u_pre = tst(x_0, Y_set, modelQ, modelP1, modelP2, modelP3, modelP4, modelP5, modelS1, modelS2, modelS3, modelS4, modelS5, modelmu, u, A1, A2, A3, A4, A5, C1, C2, C3, C4, C5)
plt.plot(X_set[0,:], X_set[1,:], color = 'g',label = "True")
plt.plot(Y_set[0,:], Y_set[1,:], color = 'y',label = "Origin")
plt.plot(X_pre1[0,:], X_pre1[1,:], color = 'r',label = "IMM_KFW")
plt.plot(X_pre[0,:], X_pre[1,:], color = 'b',label = "IMM_KalmanNet")
plt.title("Tracking Results")
plt.legend() 
plt.grid(True)
plt.axis('equal')
plt.show()


err1 = X_set - X_pre  #IMM_KalmanNet
err2 = X_set - X_pre1  #IMM_Kalman
err3 = X_set[:-1, :] - Y_set #origin

# plt.plot(np.sqrt(err3[0, :]**2), color = 'g',label = "origin")
# plt.plot(np.sqrt(err1[0, :]**2), color = 'b',label = "IMM_KalmanNet")
# plt.plot(np.sqrt(err2[0, :]**2), color = 'r',label = "IMM_Kalman")
# plt.title("X-RMSE")
# plt.legend() 
# plt.show()


# plt.plot(np.sqrt(err3[1, :]**2), color = 'g',label = "origin")
# plt.plot(np.sqrt(err1[1, :]**2), color = 'b',label = "IMM_KalmanNet")
# plt.plot(np.sqrt(err2[1, :]**2), color = 'r',label = "IMM_Kalman")
# plt.title("Y-RMSE")
# plt.legend() 
# plt.show()

plt.plot(np.sqrt(err3[0, :]**2 + err3[1, :]**2), color = 'g',label = "origin")
plt.plot(np.sqrt(err1[0, :]**2 + err1[1, :]**2), color = 'b',label = "IMM_KalmanNet")
plt.plot(np.sqrt(err2[0, :]**2 + err2[1, :]**2), color = 'r',label = "IMM_KFW")
plt.title("X+Y-direction location RMSE")
plt.grid(True)
plt.legend() 
plt.show()

err_avg3  = np.sum(np.sqrt(err3[0, :]**2 + err3[1, :]**2))
err_avg2  = np.sum(np.sqrt(err2[0, :]**2 + err2[1, :]**2))
err_avg1  = np.sum(np.sqrt(err1[0, :]**2 + err1[1, :]**2))
print((err_avg2-err_avg1)/err_avg2)

# plt.plot(err3[0, :]**2 + err3[1, :]**2, color = 'g',label = "measurement")
# plt.plot(err1[0, :]**2 + err1[1, :]**2, color = 'b',label = "IMM_KalmanNet")
# plt.plot(err2[0, :]**2 + err2[1, :]**2, color = 'r',label = "IMM_Kalman")
# plt.title("X+Y")
# plt.legend() 
# plt.show()

'''
err = X_set - X_pre
errR = X_set - X_pre1
errR1 = X_set - X_pre2
err1 = err[0:1]
err2 = errR[0:1]
err3 = (X_set[0,:] - Y_set[0,:]).reshape(1,2500)
err4 = err[2:3]
err5 = errR[2:3]
err6 = (X_set[2,:] - Y_set[1,:]).reshape(1,2500)
err7 = errR1[0:1]
err8 = errR1[2:3]
err = np.vstack((err1, err2, err7, err3, err4, err5, err8, err6))


err_len = 2501
rmsex_values = []
for i in range(1, err_len):
    rmsex = np.log2(np.sqrt(np.mean(err3[0,:i]**2)))
    rmsex_values.append(rmsex)
plt.plot(range(1, len(rmsex_values) + 1), rmsex_values,'g', label = 'origin')

rmsenx_values = []
for i in range(1, err_len):
    rmsenx = np.log2(np.sqrt(np.mean(err1[0,:i]**2)))
    rmsenx_values.append(rmsenx)
plt.plot(range(1, len(rmsenx_values) + 1), rmsenx_values,'b', label = 'IMM-KalmanNet')

rmserx_values = []
for i in range(1, err_len):
    rmserx = np.log2(np.sqrt(np.mean(err2[0,:i]**2)))
    rmserx_values.append(rmserx)
plt.plot(range(1, len(rmserx_values) + 1), rmserx_values,'r', label = 'IMM-KFR')

rmserx1_values = []
for i in range(1, err_len):
    rmserx1 = np.log2(np.sqrt(np.mean(err7[0,:i]**2)))
    rmserx1_values.append(rmserx1)
plt.plot(range(1, len(rmserx1_values) + 1), rmserx1_values,'k', label = 'IMM-KFW')

plt.grid(True)
plt.title('X-direction location RMSE')
plt.xlabel('Time/s')
plt.ylabel('RMSE/dB')

plt.legend()

plt.show()

rmsey_values = []
for i in range(1, err_len):
    rmsey = np.log2(np.sqrt(np.mean(err6[0,:i]**2)))
    rmsey_values.append(rmsey)
plt.plot(range(1, len(rmsey_values) + 1), rmsey_values,'g', label = 'origin')

rmseny_values = []
for i in range(1, err_len):
    rmseny = np.log2(np.sqrt(np.mean(err4[0,:i]**2)))
    rmseny_values.append(rmseny)
plt.plot(range(1, len(rmseny_values) + 1), rmseny_values,'b', label = 'IMM-KalmanNet')

rmsery_values = []
for i in range(1, err_len):
    rmsery = np.log2(np.sqrt(np.mean(err5[0,:i]**2)))
    rmsery_values.append(rmsery)
plt.plot(range(1, len(rmsery_values) + 1), rmsery_values,'r', label = 'IMM-KFR')

rmsery1_values = []
for i in range(1, err_len):
    rmsery1 = np.log2(np.sqrt(np.mean(err8[0,:i]**2)))
    rmsery1_values.append(rmsery1)
plt.plot(range(1, len(rmsery1_values) + 1), rmsery1_values,'k', label = 'IMMw-KFW')

plt.grid(True)
plt.title('Y-direction location RMSE')
plt.xlabel('Time/s')
plt.ylabel('RMSE/dB')

plt.legend()

plt.show()

# 将数组重塑为长格式
err_long = []
labels = ['prex_err', 'preRx_err', 'preRxf_err', 'obex_err', 'prey_err', 'preRy_err', 'preRyf_err', 'obey_err']
for i in range(len(labels)):
    group_data = err[i]
    for value in group_data:
        err_long.append([labels[i], value])
err = pd.DataFrame(err_long, columns=['Group', 'Value'])

col = {
    'prex_err': "darkred",
    'preRx_err': "red",
    'preRxf_err': "lightcoral",
    'obex_err': "pink",
    'prey_err': "darkblue",
    'preRy_err': "blue",
    'preRyf_err': "lightblue", 
    'obey_err': "cyan"
}
sns.violinplot(x = 'Group', y = 'Value', data = err, palette = col)
plt.show()
sns.boxplot(x = 'Group', y = 'Value', data = err, palette = col)
plt.show()

plt.plot(X_set[0,:],X_set[2,:],'b',label = 'True')
plt.plot(X_pre[0,:],X_pre[2,:],'r', label = 'IMM_KalmanNet')
plt.plot(X_pre1[0,:],X_pre1[2,:],'g', label = 'IMM_KFR')
plt.plot(X_pre2[0,:],X_pre2[2,:],'k', label = 'IMM_KFW')
plt.plot(Y_set[0,:],Y_set[1,:],'y',label = 'Measument')

plt.xlabel('x/(m)')
plt.ylabel('y/(m)')
plt.title('Tracking Results')
plt.grid(True)
plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
plt.tight_layout()
plt.ion()
plt.ioff()
plt.show()

m = 200
plt.plot(X_set[0,0:m],X_set[2,0:m],'b',label = 'True')
plt.plot(X_pre[0,0:m],X_pre[2,0:m],'r', label = 'IMM_KalmanNet')
plt.plot(X_pre1[0,0:m],X_pre1[2,0:m],'g', label = 'IMM_KF')
plt.plot(Y_set[0,0:m],Y_set[1,0:m],'k',label = 'Measument')

plt.xlabel('x/(m)')
plt.ylabel('y/(m)')
plt.title(' Details of Tracking Results')
plt.grid(True)
plt.legend()
plt.ion()
plt.ioff()
plt.show()

plt.plot(err3[0,:]**2 + err6[0,:]**2,'g')
plt.plot(err7[0,:]**2 + err8[0,:]**2,'k')
plt.plot(err1[0,:]**2 + err4[0,:]**2,'b')
plt.plot(err2[0,:]**2 + err5[0,:]**2,'r')
plt.show()

n = np.random.randint(0, 2450)
plt.plot(err3[0,n:n+50]**2 + err6[0,n:n+50]**2,'g')
plt.plot(err1[0,n:n+50]**2 + err4[0,n:n+50]**2,'b')
plt.plot(err2[0,n:n+50]**2 + err5[0,n:n+50]**2,'r')
plt.plot(err7[0,n:n+50]**2 + err8[0,n:n+50]**2,'k')
plt.show()

print(f"x原始误差: {2**rmsex:.4f}")
print(f"y原始误差: {2**rmsey:.4f}\n")
print(f"x网络误差: {2**rmsenx:.4f}")
print(f"y网络误差: {2**rmseny:.4f}\n")
print(f"x传统误差: {2**rmserx:.4f}")
print(f"y传统误差: {2**rmsery:.4f}\n")
print(f"x传统误差1: {2**rmserx1:.4f}")
print(f"y传统误差1: {2**rmsery1:.4f}")
'''