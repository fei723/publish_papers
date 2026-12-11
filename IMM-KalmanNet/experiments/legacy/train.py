# -*- coding: utf-8 -*-
"""
Created on Wed Jun 18 00:15:03 2025

@author: 15142
"""

import numpy as np
import torch

from function import trainQ
from function import trainP
from function import trainS
from function import trainmu


from function import GRUModelP
from function import GRUModelQ
from function import GRUModelS


from parameters_train import A1, A2, A3, A4, A5, C1, C2, C3, C4, C5, X_set, Y_set, Q_set, mu, mu_set, u_set, a_set
from parameters_train import X_set1, Y_set1, H_set1, S_set1, Q_set1, P_set1
from parameters_train import X_set2, Y_set2, H_set2, S_set2, Q_set2, P_set2
from parameters_train import X_set3, Y_set3, H_set3, S_set3, Q_set3, P_set3
from parameters_train import X_set4, Y_set4, H_set4, S_set4, Q_set4, P_set4
from parameters_train import X_set5, Y_set5, H_set5, S_set5, Q_set5, P_set5



modelQ = trainQ(X_set, Q_set, mu, A1, A2, A3 ,A4, A5)
torch.save(modelQ,"E:\新生培训\IMM\way2\exp\model\Qmodel.pkl")
print("modelQ finish")#注意这里预测的误差是*10e3的
'''
modelP1 = trainP(X_set1, P_set1, Q_set1)
torch.save(modelP1,"E:\新生培训\IMM\way2\exp\model\Pmodel1.pkl")
print("modelP1 finish")#同上，100

modelP2 = trainP(X_set2, P_set2, Q_set2)
torch.save(modelP2,"E:\新生培训\IMM\way2\exp\model\Pmodel2.pkl")
print("modelP2 finish")

modelP3 = trainP(X_set3, P_set3, Q_set3)
torch.save(modelP3,"E:\新生培训\IMM\way2\exp\model\Pmodel3.pkl")
print("modelP3 finish")
'''
'''
modelP4 = trainP(X_set4, P_set4, Q_set4)
torch.save(modelP4,"E:\新生培训\IMM\way2\exp\model\Pmodel4.pkl")
print("modelP4 finish")

modelP5 = trainP(X_set5, P_set5, Q_set5)
torch.save(modelP5,"E:\新生培训\IMM\way2\exp\model\Pmodel5.pkl")
print("modelP5 finish")


modelS1 = trainS(X_set1, Y_set1, P_set1, S_set1, A1, C1)
torch.save(modelS1,"E:\新生培训\IMM\way2\exp\model\Smodel1.pkl")
print("modelS1 finish")#也是,*100


modelS2 = trainS(X_set2, Y_set2, P_set2, S_set2, A2, C2)
torch.save(modelS2,"E:\新生培训\IMM\way2\exp\model\Smodel2.pkl")
print("modelS2 finish")
'''
modelS3 = trainS(X_set3, Y_set3, P_set3, S_set3, A3, C3)
torch.save(modelS3,"E:\新生培训\IMM\way2\exp\model\Smodel3.pkl")
print("modelS3 finish")
'''
modelS4 = trainS(X_set4, Y_set4, P_set4, S_set4, A4, C4)
torch.save(modelS4,"E:\新生培训\IMM\way2\exp\model\Smodel4.pkl")
print("modelS4 finish")

modelS5 = trainS(X_set5, Y_set5, P_set5, S_set5, A5, C5)
torch.save(modelS5,"E:\新生培训\IMM\way2\exp\model\Smodel5.pkl")
print("modelS5 finish")
'''
modelmu = trainmu(u_set, mu_set)
torch.save(modelmu,"E:\新生培训\IMM\way2\exp\model\mumodel.pkl")
print("modelmu finish")

'''
modelQ = torch.load("E:\新生培训\IMM\way2\exp\model\Qmodel.pkl")
modelP1 = torch.load("E:\新生培训\IMM\way2\exp\model\Pmodel1.pkl")





X = X_set1[:,:,0]
Y = Y_set1[:,:,0]
H1_0 = np.zeros((8,250))
for ii in range(2,250):
    x = X[:, ii - 1] - np.dot(A1,X[:, ii - 2])
    x = x.reshape(1,5)
    x = torch.tensor([x]).float().cuda()
    q = modelQ(x)
    q = q.detach().cpu().numpy()/10e3
    x1 = X[:, ii - 1] - X[:, ii - 2]
    x1 = x1.reshape(1,5)
    x = np.hstack((x1, q))
    x = torch.tensor([x]).float().cuda()
    p = modelP1(x)
    p = p.detach().cpu().numpy()
    print(p)'''