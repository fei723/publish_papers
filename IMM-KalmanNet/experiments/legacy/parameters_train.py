# -*- coding: utf-8 -*-
"""
Created on Wed Feb  5 14:41:11 2025

@author: 15142
"""

import numpy as np
import math
import matplotlib.pyplot as plt

from function import generatetst
from function import IMMKalman
from function import Kalmanfiltertrad
from function import generatetrain


w = 3.6
T = 1/30

A1 = np.eye(5)
A1[1][2] = T/w
A1[2][3] = w * T
A1[3][4] = 1

A2 = A1.copy()
A2[0][2] = -23 * T/w
A2[1][2] = 5 * T/w

A3 = A2.copy()
A3[0][2] = 23 * T/w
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
P = np.array([[0.6, 0.1, 0.1, 0.1, 0.1],
     [0.6, 0.1, 0.1, 0.1, 0.1],
     [0.6, 0.1, 0.1, 0.1, 0.1],
     [0.6, 0.1, 0.1, 0.1, 0.1],
     [0.6, 0.1, 0.1, 0.1, 0.1]])

X_set, Y_set, Q, R, mu = generatetst(500, 250, A1, C1, A2, C2, A3, C3, A4, C4, A5, C5)


'''
'''
X_set1, Y_set1, H_set1, S_set1, Q1, R1, P_set1 = generatetrain(500, 250, A1, C1)
X_set2, Y_set2, H_set2, S_set2, Q2, R2, P_set2 = generatetrain(500, 250, A2, C2)
X_set3, Y_set3, H_set3, S_set3, Q3, R3, P_set3 = generatetrain(500, 250, A3, C3)
X_set4, Y_set4, H_set4, S_set4, Q4, R4, P_set4 = generatetrain(500, 250, A4, C4)
X_set5, Y_set5, H_set5, S_set5, Q5, R5, P_set5 = generatetrain(500, 250, A5, C5)



def cg(Q):
     Q_set = np.zeros((25, len(Q)))
     for ii in range(len(Q)):
          q = Q[ii].flatten()
          Q_set[:, ii] = q
     return Q_set

Q_set = cg(Q)
Q_set1 = cg(Q1)
Q_set2 = cg(Q2)
Q_set3 = cg(Q3)
Q_set4 = cg(Q4)
Q_set5 = cg(Q5)





mu_set = np.zeros((25,250,500))
u_set = np.zeros((5,250,500))
a_set = np.zeros((5,250,500))
for ii in range(500):
    filter1 = Kalmanfiltertrad(A1, C1, Q[ii], R[ii], Y_set[:,:,ii:ii+1], X_set[:,0,ii:ii+1], p0)
    filter2 = Kalmanfiltertrad(A2, C2, Q[ii], R[ii], Y_set[:,:,ii:ii+1], X_set[:,0,ii:ii+1], p0)
    filter3 = Kalmanfiltertrad(A3, C3, Q[ii], R[ii], Y_set[:, :, ii:ii + 1], X_set[:, 0, ii:ii + 1], p0)
    filter4 = Kalmanfiltertrad(A4, C4, Q[ii], R[ii], Y_set[:, :, ii:ii + 1], X_set[:, 0, ii:ii + 1], p0)
    filter5 = Kalmanfiltertrad(A5, C5, Q[ii], R[ii], Y_set[:, :, ii:ii + 1], X_set[:, 0, ii:ii + 1], p0)
    filters = [filter1, filter2, filter3, filter4, filter5]
    IMMfilter1 = IMMKalman(P, filters, u0, X_set[:,0,ii:ii+1], p0, Y_set[:,:,ii:ii+1])
    X_pre = np.zeros((5,250))
    mu1 = np.zeros((25,250))
    u1 = np.zeros((5,250))
    a = np.zeros((5,250))
    for jj in range(0,250):
        X_pre[:,jj:jj+1], u1[:,jj:jj+1], mu1[:,jj], a[:,jj:jj+1] = IMMfilter1.predict()
    mu_set[:,:,ii] = mu1
    u_set[:,:,ii] = u1
    u_set[0, 0, :] = np.ones((1,500))
    a_set[:,:,ii] = a

'''
plt.plot(X_pre[0,:], X_pre[1,:], color = 'g')
plt.plot(X_set[0,:,-1], X_set[1,:,-1], color = 'r')
plt.plot(Y_set[0,:,-1], Y_set[1,:,-1], color = 'b')
plt.show()
plt.plot((X_set[0,:,-1] - Y_set[0,:,-1]) ** 2 + (X_set[1,:,-1] - Y_set[1,:,-1]) ** 2, color = 'b')
plt.plot((X_pre[0,:] - X_set[0,:,-1]) ** 2 + (X_pre[1,:] - X_set[1,:,-1]) ** 2, color = 'g')
plt.show()
'''