# Gate-VQ-VAE

Substituir o straight-through estimator (STE) pelo gradiente do router de Mixture of Experts na
quantização de um VQ-VAE aumenta a utilização do codebook sem piorar a reconstrução?

Quatro variantes, com forward idêntico (o decoder recebe exatamente `e_k*`); só o backward muda:

| | `estimator` | `z_q` | codebook |
|---|---|---|---|
| A | `ste` | `sg(e_k*) + (z - sg(z))` | Adam, perda de codebook |
| B | `ste_ema` | igual a A | EMA (decay 0,99), fora do otimizador |
| C | `moe` | `(p_k* / sg(p_k*)) e_k*` | Adam, gradiente do router |
| D | `moe_cb` | `z - sg(z) + (ph_k* / sg(ph_k*)) e_k*` | Adam, gradiente do router (caminho do codebook) |

`p = softmax(-d / tau)`, `tau = tau_mult * mediana(min_j d_j)` no 1º batch, congelado. Código em
`src/gatevq/` (`quantizer.py` é o único lugar onde as variantes diferem).

## Resultados (onde estão)
Tudo sai de `runs/` por `scripts/aggregate.py`; nenhum número é digitado à mão.

| Experimento | Execuções | Saídas em `results/` |
|---|---|---|
| 1. toy 2D | 12 (4 variantes × 3 seeds) | `tables/exp1_toy.csv`, `figures/fig2_toy.pdf` |
| 2a. escolha de tau | 30 (C, D × 3 `tau_mult` × 5 seeds) | `tables/tabA1_tau.*` (rodada 1, 1 seed), `tables/tabA1_tau_5seeds.*` (rodada 2) |
| 2. comparação principal (K=1024) | 20 (4 × 5 seeds) | `tables/tab1_main.*`, `tab1_tests.csv`, `tab1_sensitivity.csv`, `figures/fig3_curves.pdf`, `fig4_recon.pdf` |
| 3. tamanho do codebook | 40 (4 × K∈{256, 4096} × 5 seeds) + K=1024 do exp. 2 | `tables/exp3_K.csv`, `exp3_K_pairs.csv`, `figures/fig5_K.pdf` |
| 4. reinicialização de mortos (A, B, D) | 30 (K∈{1024, 4096} × 5 seeds) | `tables/exp4_reset.csv`, `exp4_reset_decisions.csv` |
| 5. fatorial do gradiente (`moe_enc`, `moe_cb_cl`) | 20 (+ A, C, D dos exps 2 e 3) | `tables/exp5_effects.csv`, `exp5_cells.csv` |
| 6. tau por K, grade fina | 36 (C, D × {0,3, 3} × 3 K × 3 seeds) | `tables/exp6_tau.csv`, `exp6_tau_decisions.csv` |
| 7. ruído da GPU (mesma seed × 5) | 15 | `tables/exp7_noise.csv` |
| 8. mais seeds (n = 10) | 40 (seeds 5 a 9) | `tables/exp8_tests.csv`, `exp8_collapse.csv` |
| 9. treino longo (100 mil passos, Mac/MPS) | 12 (A, D × 2 K × 3 seeds) | `tables/exp9_long.csv`, `exp9_long_decisions.csv` |
| 10. `moe_cb_cl` e A, ambos com reinicialização (sauron) | 20 (2 × K∈{1024, 4096} × 5 seeds) | `tables/exp10_reset_cl.csv`, `exp10_reset_cl_decisions.csv` |
| 11. treino longo em CUDA (sauron) | 6 (A, D × K=1024 × 3 seeds) | `tables/exp11_long_cuda.csv`, `exp11_long_cuda_decisions.csv` |

Os critérios e as expectativas de cada experimento estão **escritos antes de rodar** no docstring de
`scripts/fig_toy.py`, `tab_tau.py`, `tab_tau5.py`, `aggregate.py`, `aggregate_extra.py` (exps 4 a 9) e
`aggregate_extra2.py` (exps 10 e 11),
sempre em commits anteriores aos dados.

## Resumo dos achados (03/12/2026; números nas tabelas acima)
- **Contra STE sem reinicialização de códigos mortos** (exps 2, 3 e 8, n até 10): D usa muito mais o
  codebook; em K=1024 reconstrói pior, em K=4096 melhor. C (gate puro) é pior e às vezes colapsa.
- **Com reinicialização (exp 4), a vantagem do D não persiste:** A e B usam 100% dos códigos e
  reconstroem melhor que D, em K=1024 e 4096. É a prática padrão, então este é o resultado que manda.
- **Fatorial (exp 5):** o gate no codebook explica o ganho de utilização; o gate no encoder prejudica
  utilização e MSE. `moe_cb_cl` (D + perda de codebook) é a melhor variante com gate, mas não foi
  testada com reinicialização.
- **tau (exp 6):** `tau_mult` = 1 é o melhor ou fica a menos de 5% dele em todos os K.
- **Ruído (exp 7):** a GPU não é determinística; em D o ruído entre execuções da mesma seed é do tamanho
  do ruído entre seeds.
- **Treino longo (exps 9 e 11):** D colapsa tarde: o melhor ponto é por volta de 30 mil passos e, depois
  de ~60 mil, a utilização despenca e o MSE sobe ~40%. Visto no Mac (MPS, exp 9) e CONFIRMADO em CUDA
  (exp 11, 3 de 3 seeds); A melhora até o fim e não degrada.
- **Gate por cima da reinicialização (exp 10):** `moe_cb_cl` com reinicialização, a melhor variante com
  gate, perde para A com reinicialização no MSE e na perplexidade, nos dois K. A com reinicialização se
  repete entre dispositivos (sauron e H100 dão o mesmo MSE).
- **Conclusão:** com a prática padrão (reinicialização de códigos mortos), o gradiente do router não
  traz vantagem mensurável aqui; sem ela, a vantagem do D é real só em treino curto e K grande.

## Ambiente
```bash
uv sync                                  # Mac: torch 2.15, scipy etc. (grupo `torch` incluído)
uv run pytest -q                         # 26 testes, ~50 s, CPU
uv run ruff check . && uv run ruff format --check .
```
Testes de gradiente (float64, 32 vetores, d=8, K=16), mesma inicialização entre variantes, determinismo
e retomada de checkpoint estão em `tests/`. A igualdade bit a bit entre execuções exige 1 thread na CPU
(`tests/conftest.py`).

## Dados (CIFAR-10)
Divisão fixa (semente 0): 45.000 treino, 5.000 validação, 10.000 teste; pixels em [0,1].
```bash
uv run python scripts/download_data.py                 # torchvision (toronto.edu); só no Mac
```
Na H100 o `toronto.edu` entrega ~11 KB/s e o upload do Mac é ~56 KB/s. Copie do sauron (12 s):
```bash
ssh h100_slurm 'rsync -a user_viniciustormin@10.100.20.85:/home/user_viniciustormin/workspace/Gate-VQ-VAE/data/cifar-10-batches-py /raid/user_viniciustormin/projects/Gate-VQ-VAE/data/'
```
`download_data.py --source hf` (com `uv run --with pyarrow`) baixa do Hugging Face e confere que o
hash dos arrays é igual ao do torchvision (o treino do HF vem embaralhado; a permutação está em
`scripts/cifar10_hf_to_tv_order.npy`).

## Reproduzir cada experimento
Treino de uma execução: `uv run python -m gatevq.train --config <yaml> --override k=v ... [--resume]`
(saída em `runs/<experimento>/<estimator>_K<K>_tau<tau_mult>_s<seed>/`; concluída é pulada).

**Smoke (Mac):** `uv run python -m gatevq.train --override experiment=\"smoke\" estimator=\"moe\" steps=200 eval_every=100`

**Experimento 1 (Mac, ~35 s):**
```bash
uv run python scripts/run_exp.py configs/exp1_toy/*.yaml --seeds 0 1 2 --device cpu
uv run python scripts/fig_toy.py
```

**Experimentos 2a, 2 e 3 (H100/SLURM).** Pré-requisitos no cluster: clone em
`/raid/user_viniciustormin/projects/Gate-VQ-VAE`, `mkdir -p /raid/user_viniciustormin/logs`, CIFAR em
`data/` (acima). Da raiz do projeto no cluster, depois de `git pull origin main`:
```bash
# 2a, rodada 1 (1 seed) e rodada 2 (5 seeds; as execuções já concluídas são puladas)
CONFIGS="configs/exp2a_tau/*.yaml" SEEDS="0" MAX_PAR=6 sbatch jobs/h100_grid.sbatch
CONFIGS="configs/exp2a_tau/*.yaml" SEEDS="0 1 2 3 4" MAX_PAR=5 sbatch jobs/h100_grid.sbatch
# 2 (inclui a medição de tempo por passo isolada, ao fim)
CONFIGS="configs/exp2_main/*.yaml" SEEDS="0 1 2 3 4" MAX_PAR=5 TIMING_EXP=exp2_main sbatch jobs/h100_grid.sbatch
# 3
CONFIGS="configs/exp3_K/*.yaml" SEEDS="0 1 2 3 4" MAX_PAR=5 sbatch --time=03:00:00 jobs/h100_grid.sbatch
```
Trazer para o Mac só os arquivos leves (sem checkpoints), por experimento `<exp>`:
```bash
rsync -a --include='*/' --include='metrics.csv' --include='test_metrics.json' --include='config.yaml' \
  --include='recon_test8.npy' --include='timing_isolated.json' --exclude='*' \
  h100_slurm:/raid/user_viniciustormin/projects/Gate-VQ-VAE/runs/<exp>/ runs/<exp>/
```

**Experimentos 4 a 8 (H100), em cadeia; 9 (Mac):**
```bash
CONFIGS="configs/exp4_reset/*.yaml" SEEDS="0 1 2 3 4" MAX_PAR=5 sbatch jobs/h100_grid.sbatch
CONFIGS="configs/exp5_factorial/*.yaml" SEEDS="0 1 2 3 4" MAX_PAR=5 sbatch jobs/h100_grid.sbatch
CONFIGS="configs/exp6_tau/*.yaml" SEEDS="0 1 2" MAX_PAR=5 sbatch jobs/h100_grid.sbatch
CONFIGS="configs/exp7_noise/*.yaml" SEEDS="0" REPS="0 1 2 3 4" MAX_PAR=5 sbatch jobs/h100_grid.sbatch
CONFIGS="configs/exp8_seeds/*.yaml" SEEDS="5 6 7 8 9" MAX_PAR=5 sbatch --time=03:00:00 jobs/h100_grid.sbatch
# exp 9 no Mac (~8 h no MPS, dois processos):
caffeinate -i uv run python scripts/run_exp.py configs/exp9_long/ste_K1024.yaml configs/exp9_long/moe_cb_K1024.yaml --seeds 0 1 2 --resume
caffeinate -i uv run python scripts/run_exp.py configs/exp9_long/ste_K4096.yaml configs/exp9_long/moe_cb_K4096.yaml --seeds 0 1 2 --resume
uv run python scripts/aggregate_extra.py all --out results
# exps 10 e 11 no sauron (smoke antes: jobs/sauron_smoke.yaml); memory pelo pico do CGROUP
sauron submit -f jobs/sauron_exp10.yaml
sauron submit -f jobs/sauron_exp11.yaml
uv run python scripts/aggregate_extra2.py all --out results
```

**Agregar e conferir:**
```bash
uv run python scripts/aggregate.py all --out results     # refaz tudo a partir de runs/
uv run python scripts/verify.py --regen                  # confere execuções, números e regeneração
```
`verify.py` enumera as 102 execuções esperadas (lista as que faltam ou falharam), recalcula médias,
desvios, p-valores de Welch e escolhas de tau por um caminho separado do `aggregate.py` e compara com
`results/`; com `--regen` refaz as 11 tabelas do zero e compara byte a byte. Sai com código 1 se algo
não bater. Estado em 02/12/2026: **TUDO CONFERE** (102 execuções, 0 faltando, 0 com erro).

## Cluster
Os experimentos rodaram na **H100** (partição `h100n3`, imagem apptainer
`pytorch_2.13.0-cuda13.0-cudnn9-devel.sif`), várias execuções por GPU. Os exps 10 e 11 rodaram no sauron
(B200 MIG); lá, dimensione `memory:` pelo pico do cgroup (com 8g, 7 execuções morreram por OOM e foram
retomadas do checkpoint). `jobs/run_grid.sh` roda dentro do container.
- **uv no job funciona** (uv 0.11.28 vem na imagem): `uv venv --system-site-packages` + `uv sync
  --frozen --no-group torch --python "$(command -v python3)"`. O `--python` é obrigatório: sem ele o
  `.python-version` (3.11) faz o uv recriar o venv e perder o `system-site-packages`. O torch é o da
  imagem (2.13), nunca o do `uv.lock`.
- A GPU satura perto de 300 passos/s no total, então 5 a 6 execuções em paralelo é o ponto útil.
- `sbatch`: `--mem=48G` e `--time=02:00:00` são estimativas (a RAM de pico não foi medida).

## Desvios do plano e decisões (declarados)
- **STE:** A e B usam `sg(e_k*) + (z - sg(z))`, em vez de `z + sg(e_k* - z)`: mesmos gradientes, mas
  o forward fica exatamente `e_k*` (a forma literal não devolve `e_k*` bit a bit).
- **EMA (B):** `cluster_size` começa em 1 e `embed_sum` no codebook inicial (o plano não fixa).
- **Escolha de tau:** rodada 1 com 1 seed (tau_mult = 1 para C e D). Depois da Fase 5 (colapso de uma
  seed de C), rodada 2 com 5 seeds e critério escrito antes: média e mediana escolhem `tau_mult` = 1
  de novo. As duas rodadas ficam nos artefatos. A rodada 2 nasceu de ter visto o teste da Fase 5; a
  escolha usa só validação.
- **Experimento 3:** 5 seeds em vez de 3, e o ponto K=1024 vem das seeds 0 a 4 do experimento 2.
- **Testes de Welch (exp. 2):** 12 testes sem correção de múltiplas comparações, como pedido (6 de 7
  significativos sobrevivem a Bonferroni; só C vs D em códigos ativos cai).
- **Como reportar C (decisão de 02/12/2026):** a Fase 5 é o resultado principal (pré-registrada, rodou
  primeiro). A repetição (`exp2a_tau`, mesma configuração e seeds) e o conjunto das 10 execuções são
  **análise de sensibilidade pós-hoc**, em `tab1_sensitivity.csv`. C colapsou em 1 de 10 execuções com
  `tau_mult` 1, e a significância de C vs A no MSE muda entre as rodadas (p = 0,22 contra 2e-5). D é
  consistente entre as rodadas.
- **Figura do toy:** além dos dados de entrada, mostra a saída do encoder (`z`), porque os códigos
  vivem no espaço latente.
- **Tempo por passo:** medida isolada e sequencial (`scripts/time_isolated.py`), não a das execuções
  paralelas (que sai inflada). Usa pesos iniciais; outros usuários da GPU podem inflar o valor.

- **Exp. 9 (treino longo, 100 mil passos) rodou no Mac (MPS)**, não na H100: em 02/12/2026 a H100
  estava sem GPU livre (início estimado ~35 h depois) e o sauron com ~2,5 h só para o smoke; decisão do
  Vinícius. Ambiente: torch 2.15, numpy 2.4.6, `device=mps`. O critério pré-registrado compara A e D
  DENTRO do exp. 9 (mesmo dispositivo); a comparação com os 30 mil passos (H100, CUDA) mistura
  dispositivos e é só indicativa.

## Limitações e cuidados
- **Não há reprodução bit a bit em GPU:** a mesma configuração e seed dão resultados diferentes entre
  execuções (medido: `moe` seed 4, `tau_mult` 1, colapsou na Fase 5 e não na repetição). Reporte
  variação entre execuções, não só entre seeds.
- **Ambiente:** o `uv.lock` resolve por versão do Python. No Mac (3.11): numpy 2.4.6, scipy 1.17.1;
  no container (3.12): numpy 2.5.4, scipy 1.18.1. Os resultados vieram de 5 commits diferentes
  (hash em cada `test_metrics.json`); as mudanças entre eles não tocam o treino (regressão bit a bit
  provada num `git worktree`).
- **Tau por 1 seed na rodada 1** e seleção por validação: a escolha tem ruído (a rodada 2 confirmou).
- **Jobs que não são experimentos:** `gatevq-smoke-uv` 38596 (`FAILED`: venv sem `system-site-packages`),
  38597 e 38599 (`TIMEOUT`: download lento do CIFAR), todos diagnosticados e corrigidos; 38600 passou.
  O job #5199 do sauron (mesmo smoke, script antigo) nunca rodou: ficou na fila e foi cancelado pelo usuário.

## Estrutura
```
src/gatevq/   quantizer, losses, models, data, metrics, train, toy
configs/      exp1_toy, exp2a_tau, exp2_main, exp3_K (um yaml por variante/tau/K; seeds por --override)
jobs/         run_grid.sh (corpo no container), h100_grid.sbatch, h100_smoke.sbatch, smoke_uv.*
scripts/      aggregate.py, verify.py, tab_tau.py, tab_tau5.py, fig_toy.py, run_exp.py,
              time_isolated.py, download_data.py
tests/        quantizador (gradientes), treino (determinismo, retomada), aggregate
results/      tables/ e figures/ (saídas finais)
runs/ data/   ignorados pelo git (execuções e dados)
```
