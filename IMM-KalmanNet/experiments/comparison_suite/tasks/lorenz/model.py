"""Lorenz RK4 dynamics and the full derivative of the discrete integration map."""
from dataclasses import dataclass
import numpy as np


def rhs(x, p):
    a, b, c = np.moveaxis(x, -1, 0)
    return np.stack((p['sigma'] * (b-a), a*(p['rho']-c)-b,
                     a*b-p['beta']*c), axis=-1)


def continuous_jacobian(x, p):
    j = np.zeros((*x.shape[:-1], 3, 3))
    j[..., 0, 0] = -p['sigma']; j[..., 0, 1] = p['sigma']
    j[..., 1, 0] = p['rho']-x[..., 2]; j[..., 1, 1] = -1
    j[..., 1, 2] = -x[..., 0]; j[..., 2, 0] = x[..., 1]
    j[..., 2, 1] = x[..., 0]; j[..., 2, 2] = -p['beta']
    return j


def propagate(x, p, dt=.02, substeps=1, jacobian=False):
    x = np.asarray(x, dtype=float)
    if x.shape[-1] != 3 or substeps < 1 or dt <= 0:
        raise ValueError('Expected (...,3), dt>0 and positive integer substeps')
    h = dt/substeps; eye = np.broadcast_to(np.eye(3), (*x.shape[:-1],3,3))
    total = eye.copy()
    for _ in range(substeps):
        k1 = rhs(x,p); x2 = x+h*k1/2; k2 = rhs(x2,p)
        x3 = x+h*k2/2; k3 = rhs(x3,p); x4 = x+h*k3; k4 = rhs(x4,p)
        if jacobian:
            d1 = continuous_jacobian(x,p)
            d2 = continuous_jacobian(x2,p) @ (eye+h*d1/2)
            d3 = continuous_jacobian(x3,p) @ (eye+h*d2/2)
            d4 = continuous_jacobian(x4,p) @ (eye+h*d3)
            total = (eye+h*(d1+2*d2+2*d3+d4)/6) @ total
        x = x+h*(k1+2*k2+2*k3+k4)/6
    return (x,total) if jacobian else x


@dataclass
class LorenzSpec:
    """Nonlinear candidate contract; no test truth is stored here."""
    config: dict
    q: np.ndarray
    r: np.ndarray
    transition: np.ndarray
    parameters: tuple
    state_dim: int = 3
    observation_dim: int = 3

    def f(self, x, model=0, jacobian=False):
        return propagate(x,self.parameters[model],self.config['dt'],
                         self.config['filter_substeps'],jacobian)

    def h(self, x):
        return np.asarray(x)

    def observation_jacobian(self, x):
        return np.broadcast_to(np.eye(3), (*np.shape(x)[:-1],3,3))


def specification(config, calibration):
    hypotheses = tuple(dict(config['parameters'],rho=r) for r in config['rho_hypotheses'])
    n = len(hypotheses)
    if n < 2: raise ValueError('IMM extension needs >=2 parameter hypotheses')
    stay = config['transition_self_probability']
    transition = np.full((n,n),(1-stay)/(n-1)); np.fill_diagonal(transition,stay)
    return LorenzSpec(config,np.asarray(calibration['q']),np.asarray(calibration['r']),
                      transition,hypotheses)
