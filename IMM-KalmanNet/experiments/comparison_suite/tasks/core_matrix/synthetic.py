"""NumPy-only CV/CT truth generator, preserving the frozen RNG call order."""
import numpy as np


def generate(matrices, steps, seed):
    rng=np.random.default_rng(seed)
    q=rng.random();r=100.+rng.random()*100.
    w=rng.multivariate_normal(np.zeros(4),np.eye(4)*q,size=steps).T
    # Consuming the original measurement-noise draw is essential for identical truth.
    rng.multivariate_normal(np.zeros(2),np.eye(2)*r,size=steps)
    x=np.zeros((4,steps));mode=np.zeros(steps,dtype=int)
    x[:,0]=[rng.uniform(1000.,3000.),rng.uniform(0.,15.),rng.uniform(1000.,3000.),rng.uniform(0.,15.)]
    current=0
    for t in range(1,steps):
        if rng.random()<.1:
            current=1-current
        mode[t]=current
        x[:,t:t+1]=matrices[current]@x[:,t-1:t]+w[:,t:t+1]
    return x.T,mode
