import torch
import random


def trial_generator(T, sigma_in, batch, device):
    """
    Sensory input shape: (batch, T, 4)
    Target shape:        (batch,)   
    """
    d_m = torch.empty(batch, device=device).uniform_(-0.1875, 0.1875)
    d_c = torch.empty(batch,device=device).uniform_(-0.1875, 0.1875)

    rho_c = sigma_in * torch.randn(batch, T, device=device)     # (batch, T)
    rho_m = sigma_in * torch.randn(batch, T, device=device)     # (batch, T)

    u_c = d_c.unsqueeze(1) + rho_c      # (batch, 1) + (batch, T) -> (batch, T)
    u_m = d_m.unsqueeze(1) + rho_m      # (batch, 1) + (batch, T) -> (batch, T)

    # Contextual inputs (either 0 or 1)

    is_color = torch.rand(batch, device=device) < 0.5   # bool, shape (batch,)
    u_cc = is_color.float().unsqueeze(1).expand(batch, T)   # (batch, T)
    u_cm = 1.0 - u_cc                                       # (batch, T)

    input = torch.stack([u_c, u_m, u_cc, u_cm], dim=-1)

    target = torch.where(is_color, torch.sign(d_c), torch.sign(d_m))

    return input, target, d_m, d_c, is_color