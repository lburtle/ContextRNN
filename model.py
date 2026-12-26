## Input: u(t) = [u_c(t) u_m(t) u_cc(t) u_cm(t)]^T
## Synaptic weights: B = [b^c b^m b^cc b^cm] -- sensory evidence for color and motion,
##                                              contextual clues instructing the network to integrate
##                                              either the color or the motion input
## x(t): 100-dim vector containing the activation of each neuron
## r(t): firing rates vector of each neuron
##     = tanh(x)
## Time constant decay: tau = 10ms
## J: recurrent connections matrix of network, initialized from normal dist with zero mean and variance 1/N, N=100
## c^x: vector of offset currents
## rho_x: white noise drawn at each time step with std 3.1623 * sqrt(delta(t)) approx: 0.1

## RNN: tau * x' = -x + Jr + b^c * u_c + b^m * u_m + b^cc * u_cc + b^cm * u_cm + c^x + rho_x

## z(t) = w^T * r + c^z: linear readout (weighted sum of firing rates)
##                       with weights, w, and bias, c^z

## u_m(t) = d_m + rho_m(t)
## u_c(t) = d_c + rho_c(t)

## rho_c, rho_m have zero mean and std 31.623 * sqrt(delta(t)) approx: 1 and are added to the offsets d_c and d_m
## The sign of the offset is either positive or negative corresponding to evidence for choice 1 or choice 2
## Absolute values of the offsets correspond to the motion and color coherence
## Offsets randomly chosen on each trial from [-0.1875, 0.1875]
## 3 coherence values: (0.009, 0.036, 0.15) == (weak, intermediate, strong)

## During training, network dynamics integrated for the duration T of the random-dots (T=750ms) 
## using Euler updates with delta(t)=1ms
## After training, model dynamics integrated for an additional 200ms during which the sensory inputs are turned off

import torch
import random

from torch import nn, optim


class RNN(nn.Module):
    """
    u   : input                 ([u_c(t) u_m(t) u_cc(t) u_cm(t)]^T)
    B   : synaptic weights
    x   : activations
    r   : firing rates (tanh(x))
    tau : time constant decay (10ms)
    J   : connetivity matrix
    cx  : offset currents
    rhox: white noise on hidden units ()
    rhoc: white noise for sensory input u_c
    rhom: white noise for sensory input u_m
    """
    def __init__(self, n_in, n_hid, dt, tau, sigma_x):
        super().__init__()
        self.n_hid = n_hid
        self.dt = dt
        self.tau = tau
        self.sigma_x = sigma_x
        self.W_in = nn.Parameter(torch.randn(n_hid, n_in) * 0.5)            # B
        self.W_rec = nn.Parameter(torch.randn(n_hid, n_hid) / n_hid**0.5)   # J
        self.cx = nn.Parameter(torch.zeros(n_hid))                           # cx
        self.readout = nn.Linear(n_hid, 1)
        nn.init.zeros_(self.readout.weight)                                 # zero init readout

    def forward(self, u):
        """
        x: hidden state
        xs: list of hidden states
        """
        batch, T, _ = u.shape       # u: (batch, T, n_in)
        x = torch.zeros(batch, self.n_hid, device=u.device)
        xs = []

        
        rs = []
        for t in range(T):
            rhox = self.sigma_x * torch.randn_like(x)
            r = torch.tanh(x)
            xs.append(x)

            x = x + (self.dt / self.tau) * (-x + r @ self.W_rec.T + u[:, t] @ self.W_in.T + self.cx + rhox)
            
            rs.append(r)

        xs_stacked = torch.stack(xs, dim=1)   # batch, T, n_hid
        rs_stacked = torch.stack(rs, dim=1)     # batch, T, N
        z = self.readout(rs_stacked)            # batch, T, 1

        return z, xs_stacked, rs_stacked