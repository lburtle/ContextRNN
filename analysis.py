import torch
from torch import nn, optim

from model import RNN

## Take trained weight and optimize the state x to find fixed points

LR = 1e-4
model = RNN(n_in=4, n_hid=100, dt=0.001, tau=0.01, sigma_x=0.1)
optimizer =  optim.AdamW(model.parameters(), lr=LR)

ckpt = torch.load("ckpt/best.pt", weights_only=True)
model.load_state_dict(ckpt["model_state_dict"])
optimizer.load_state_dict(ckpt["optimizer_state_dict"])
step = ckpt["step"]
loss = ckpt["loss"]

## F(x) = (-x + J*tanh(x) + B*u + c^x) / tau
## forward returns z (readout), xs_stacked (hidden states) and rs_stacked (firing rates)

print("Model's state_dict:")
for param_tensor in model.state_dict():
    print(param_tensor, "\t", model.state_dict()[param_tensor].size())

print("Optimizer's state_dict:")
for var_name in optimizer.state_dict():
    print(var_name, "\t", optimizer.state_dict()[var_name])


## Freeze weights
for p in model.parameters():
    p.requires_grad_(False)

J, B, cx = model.W_rec.double(), model.W_in.double(), model.cx.double()

def F(x, u_ctx):
    return -x + torch.tanh(x) @ J.T + u_ctx @ B.T + cx

