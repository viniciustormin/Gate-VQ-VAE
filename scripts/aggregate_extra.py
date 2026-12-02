"""Experimentos 4 a 9 (robustez do trabalho). Análises em results/tables e results/figures.

    uv run python scripts/aggregate_extra.py {exp4,...,exp9,all} [--runs runs] [--out results]

PRÉ-REGISTRO (escrito e commitado ANTES de rodar qualquer execução dos exps 4 a 9; os critérios
abaixo
não mudam depois de ver o dado; as funções de análise são implementadas depois, sem alterá-los).
Motivo: o plano original deixou três ameaças à conclusão do exp. 2 e 3: baselines sem
reinicialização de
códigos mortos, tau escolhido em K = 1024 e reutilizado, e ruído de execução na GPU (a mesma seed
deu
resultados diferentes). Tudo com K = 1024 ou 4096, tau_mult = 1 (salvo exp. 6), 30.000 passos (salvo
exp. 9), seeds indicadas. "Intervalos sem sobreposição" = [mín, máx] das seeds de cada grupo.

EXP 4 (reinicialização de mortos). A, B e D com dead_reset_every = 500: códigos sem nenhum uso nos
últimos 500 passos recebem saídas do encoder do batch atual; o estado do Adam dessas linhas é
zerado; nunca
no último passo. Valor 500 fixado antes (sem varredura). 3 variantes x K em {1024, 4096} x seeds 0
a 4.
- Pergunta: a vantagem de utilização do D (sem reset, exp. 2 e 3) sobrevive a baselines com reset?
- Expectativa: A e B com reset sobem muito a utilização (o smoke de 200 passos mostrou 74% e 86%
  contra
  85% do D) e a vantagem do D em utilização some ou encolhe bastante; o MSE de A e B deve melhorar
ou ficar
  igual. Chance de a vantagem do D em utilização persistir: baixa a moderada (palpite, NÃO medido).
- Critério (por K): a vantagem em utilização do D PERSISTE se a média de códigos ativos do D (sem
  reset)
  superar as de A+reset e B+reset em >= 5 pontos percentuais e os intervalos não se sobrepuserem; a
  vantagem em MSE persiste se o MSE médio do D for menor que o de A+reset e B+reset com intervalos
sem
  sobreposição. Caso contrário "não persiste". Também reporto D+reset vs A+reset e o efeito do
reset em
  cada variante (com vs sem). Se A ou B com reset empatarem ou vencerem o D, o paper reporta isso.

EXP 5 (fatorial do gradiente). Células: encoder STE + codebook por perda (A); encoder gate +
codebook por
perda (moe_enc, novo); encoder STE + codebook por gate (D); encoder gate + codebook por gate (C);
mais
moe_cb_cl (D com a perda de codebook do A). moe_enc e moe_cb_cl x K em {1024, 4096} x seeds 0 a 4;
A, C, D
vêm dos exps 2 e 3.
- Pergunta secundária do plano: o efeito vem do gradiente no encoder ou no codebook?
- Expectativa: o gate no CODEBOOK explica a utilização (D e C acima de A e moe_enc em códigos
  ativos); o
  gate no ENCODER piora o MSE (C e moe_enc piores que A e D). moe_cb_cl: sem expectativa firme
(talvez
  reduza o erro de quantização do D).
- Critério: efeito principal do gate no codebook = média(D, C) - média(A, moe_enc); do gate no
  encoder =
  média(C, moe_enc) - média(A, D); interação = (C - moe_enc) - (D - A); para códigos ativos e MSE,
por K.
  Intervalo de confiança de 95% por bootstrap (10.000 reamostragens das seeds de cada célula,
semente 0).
  Um efeito é "sustentado" só se o IC excluir 0 nos dois K.

EXP 6 (tau por K e grade fina). moe e moe_cb com tau_mult em {0,3, 3} x K em {256, 1024, 4096} x
seeds
0 a 2; juntam-se tau_mult = 1 (seeds 0 a 2 dos exps 2 e 3) e, em K = 1024, {0,1, 10} (exp. 2a).
- Critério: por (variante, K), o melhor tau_mult = menor MÉDIA do MSE de validação no último passo
  (3
  seeds). "Reajustar tau importa" se o melhor for diferente de 1 e o MSE de validação cair >= 5% em
  relação a tau_mult = 1 nas mesmas seeds. Os resultados principais seguem com tau_mult = 1; esta
tabela
  é análise de sensibilidade e não substitui nada sem decisão do Vinícius.
- Expectativa: tau_mult = 1 dentro de 5% do melhor para o D em todos os K; C talvez melhore em K =
  256.

EXP 7 (ruído da GPU). ste, moe e moe_cb, K = 1024, seed 0, repetida 5 vezes (rep 0 a 4).
- Reporta, por variante, o desvio padrão (ddof = 1) entre as repetições de cada métrica e a razão
  desvio-entre-repetições / desvio-entre-seeds (exp2_main, seeds 0 a 4). "Ruído de execução
comparável ao
  de seed" se a razão for >= 0,5; senão "menor". Conta colapsos (< 1% de códigos ativos) de moe.
- Expectativa: razão >= 0,5 para MSE e ativos (a GPU não é determinística); colapsos de moe raros.

EXP 8 (mais seeds). Seeds 5 a 9 das 4 variantes em K = 1024 e 4096; juntas às seeds 0 a 4
(exp2_main e
exp3_K) dão n = 10 por grupo. Pares: C vs A, D vs A, D vs B, C vs D; métricas: MSE de teste, % de
códigos
ativos, perplexidade; K em {1024, 4096}: 24 testes.
- Teste primário: Welch (equal_var = False); secundário: Mann-Whitney U bilateral; IC 95%
  bootstrap da
  diferença de médias (10.000 reamostragens, semente 0). Correção de Holm sobre os 24 testes de cada
  família (Welch; Mann-Whitney), além dos p-valores sem correção. Resultado "significativo" = p
ajustado
  por Holm < 0,05 nos DOIS testes. Taxa de colapso de moe (< 1% ativos) em todas as execuções com
K = 1024
  e tau_mult = 1 (exp2_main seeds 0 a 9 e a repetição do exp2a_tau).
- Expectativa: as conclusões sobre D (mais ativos, MSE pior em K = 1024; melhor em K = 4096) se
  mantêm;
  C pior que A no MSE passa a ser significativo.

EXP 9 (treino longo). ste e moe_cb x K em {1024, 4096} x 100.000 passos x seeds 0 a 2.
- Critério: a diferença de MSE de teste D vs A "fecha" se |média(D) - média(A)| / média(A) < 5% no
  treino longo (nesse K); senão "persiste". Comparo também com os 30.000 passos das mesmas seeds.
- Expectativa: A melhora pouco; D melhora mais; a diferença em K = 1024 encolhe mas não fecha
  (palpite).

Tudo que sair contra a expectativa é reportado como saiu.
"""

import sys

if __name__ == "__main__":
    sys.exit("análises implementadas depois da execução dos experimentos (pré-registro primeiro)")
