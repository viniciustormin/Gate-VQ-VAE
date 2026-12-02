# Gate-VQ-VAE

Substituir o straight-through estimator (STE) pelo gradiente do router de Mixture of Experts na
quantização de um VQ-VAE aumenta a utilização do codebook sem piorar a reconstrução?

Quatro variantes com forward idêntico (o decoder recebe e_k*), só o backward muda:
`ste`, `ste_ema`, `moe`, `moe_cb`. Código em `src/gatevq/` (em construção).

Instruções de reprodução de cada experimento entram na Fase 7.
