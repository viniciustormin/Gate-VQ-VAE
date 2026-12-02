"""Termos de perda do VQ (a L_rec, o MSE médio por pixel, fica em train.py).

ste:                mean((sg(z) - e)^2) + beta * mean((z - sg(e))^2)   (codebook + commitment)
ste_ema/moe/moe_cb: beta * mean((z - sg(e))^2)                         (só commitment)
"""

import torch.nn.functional as F


def vq_loss(estimator, z, e, beta=0.25):
    commitment = F.mse_loss(z, e.detach())
    if estimator in ("ste", "moe_enc", "moe_cb_cl"):
        return F.mse_loss(e, z.detach()) + beta * commitment
    return beta * commitment
