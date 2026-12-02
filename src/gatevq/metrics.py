"""Métricas de avaliação (rodam em eval, sem atualizar o EMA)."""

import math

import torch

from gatevq.data import to_float


@torch.no_grad()
def evaluate(model, x_all, batch=1000, image=True) -> dict:
    """mse (por pixel), psnr (média por imagem, só imagens), % de códigos ativos, perplexidade,
    perplexidade/K e erro de quantização medio ||z - e_k*||^2, sobre todos os tokens de x_all."""
    was_training = model.training
    model.eval()
    K = model.quantizer.K
    counts = torch.zeros(K, dtype=torch.long, device=x_all.device)
    se = psnr_sum = qerr = 0.0
    n_elem = n_tok = 0
    for i in range(0, len(x_all), batch):
        x = to_float(x_all[i : i + batch])
        out = model(x)
        err = (out.x_hat - x) ** 2
        se += err.sum().item()
        n_elem += err.numel()
        if image:
            mse_img = err.flatten(1).mean(1).clamp_min(1e-12)
            psnr_sum += (10 * torch.log10(1 / mse_img)).sum().item()
        qerr += ((out.z - out.e) ** 2).sum().item()
        n_tok += out.z.shape[0]
        counts += torch.bincount(out.idx, minlength=K)
    model.train(was_training)
    u = counts.cpu().double() / n_tok
    nz = u[u > 0]
    perp = math.exp(-(nz * nz.log()).sum().item())
    res = {
        "mse": se / n_elem,
        "active_pct": 100.0 * len(nz) / K,
        "perplexity": perp,
        "perplexity_over_K": perp / K,
        "quant_error": qerr / n_tok,
    }
    if image:
        res["psnr"] = psnr_sum / len(x_all)
    return res
