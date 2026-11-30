#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Resolução do Problema do Caixeiro Viajante Assimétrico (ATSP - TSPLIB 95)
Estratégia: ILS (Iterated Local Search / Busca Local Iterada) com VND Assimétrico.

Baseado nas especificações da documentação TSPLIB 95 (Gerhard Reinelt):
- Formato de entrada: TYPE: ATSP, EDGE_WEIGHT_TYPE: EXPLICIT, EDGE_WEIGHT_FORMAT: FULL_MATRIX.
- Instâncias oficiais da Tabela 2 (ALL_atsp.tar), incluindo suporte opcional aos
  subproblemas derivados de ftv170 (ftv90 a ftv160, conforme Seção 3.3 da documentação).

Dependências: Apenas biblioteca padrão do Python 3.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
import os
import random
import statistics
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

# ==============================================================================
# Tabela 2 da Documentação TSPLIB 95 (Seção 3.3) - Ótimos conhecidos para ATSP
# ==============================================================================
OTIMOS_TSPLIB: Dict[str, int] = {
    "br17": 39,
    "ft53": 6905,
    "ft70": 38673,
    "ftv33": 1286,
    "ftv35": 1473,
    "ftv38": 1530,
    "ftv44": 1613,
    "ftv47": 1776,
    "ftv55": 1608,
    "ftv64": 1839,
    "ftv70": 1950,
    "ftv90": 1579,
    "ftv100": 1788,
    "ftv110": 1958,
    "ftv120": 2166,
    "ftv130": 2307,
    "ftv140": 2420,
    "ftv150": 2611,
    "ftv160": 2683,
    "ftv170": 2755,
    "kro124": 36230,
    "kro124p": 36230,
    "p43": 5620,
    "rbg323": 1326,
    "rbg358": 1163,
    "rbg403": 2465,
    "rbg443": 2720,
    "ry48p": 14422,
}


@dataclass
class InstanciaATSP:
    """Representa uma instância ATSP carregada no formato TSPLIB 95."""
    nome: str
    dimensao: int
    matriz: List[List[int]]
    otimo_conhecido: Optional[int] = None


# ==============================================================================
# 1. Leitura e Validação de Instâncias TSPLIB (ATSP - FULL_MATRIX)
# ==============================================================================
def carregar_instancia_atsp(caminho: str) -> InstanciaATSP:
    """
    Lê um arquivo .atsp ou .atsp.gz no formato TSPLIB 95 (FULL_MATRIX).
    """
    if caminho.endswith(".gz"):
        with gzip.open(caminho, "rt", encoding="latin-1") as f:
            linhas = f.readlines()
    else:
        with open(caminho, "r", encoding="latin-1") as f:
            linhas = f.readlines()

    nome = os.path.basename(caminho).replace(".atsp.gz", "").replace(".atsp", "")
    dimensao: Optional[int] = None
    lendo_pesos = False
    valores: List[int] = []

    for linha in linhas:
        s = linha.strip()
        if not s:
            continue
        if not lendo_pesos:
            upper = s.upper()
            if upper.startswith("NAME"):
                partes = s.split(":", 1)
                if len(partes) == 2 and partes[1].strip():
                    nome = partes[1].strip()
            elif upper.startswith("DIMENSION"):
                dimensao = int(s.split(":", 1)[1].strip())
            elif upper.startswith("EDGE_WEIGHT_SECTION"):
                lendo_pesos = True
        else:
            if s.upper().startswith("EOF"):
                break
            valores.extend(int(tok) for tok in s.split())

    if dimensao is None:
        raise ValueError(f"Campo DIMENSION não encontrado em {caminho}")

    esperado = dimensao * dimensao
    if len(valores) < esperado:
        raise ValueError(
            f"Matriz incompleta em {caminho}: lidos {len(valores)}, esperados {esperado}"
        )

    matriz = [valores[i * dimensao : (i + 1) * dimensao] for i in range(dimensao)]
    otimo = OTIMOS_TSPLIB.get(nome) or OTIMOS_TSPLIB.get(nome.lower())
    return InstanciaATSP(nome=nome, dimensao=dimensao, matriz=matriz, otimo_conhecido=otimo)


def gerar_subproblemas_ftv(instancia_ftv170: InstanciaATSP) -> List[InstanciaATSP]:
    """
    Gera as instâncias derivadas ftv90..ftv160 a partir de ftv170,
    conforme especificado na Seção 3.3 da documentação TSPLIB 95:
    ftvK usa os primeiros K + 1 nós de ftv170.
    """
    subproblemas: List[InstanciaATSP] = []
    for k in range(90, 170, 10):
        n = k + 1
        nome = f"ftv{k}"
        submatriz = [linha[:n] for linha in instancia_ftv170.matriz[:n]]
        subproblemas.append(
            InstanciaATSP(
                nome=nome,
                dimensao=n,
                matriz=submatriz,
                otimo_conhecido=OTIMOS_TSPLIB.get(nome),
            )
        )
    return subproblemas


def calcular_custo_tour(tour: Sequence[int], matriz: List[List[int]]) -> int:
    """Calcula o custo total de um ciclo hamiltoniano direcionado."""
    n = len(tour)
    custo = 0
    for i in range(n - 1):
        custo += matriz[tour[i]][tour[i + 1]]
    custo += matriz[tour[-1]][tour[0]]
    return custo


def validar_tour(tour: Sequence[int], n: int) -> bool:
    """Verifica se o tour é uma permutação válida de 0..n-1."""
    return len(tour) == n and len(set(tour)) == n and min(tour) == 0 and max(tour) == n - 1


# ==============================================================================
# 2. Estruturas Auxiliares e Heurística Construtiva
# ==============================================================================
def construir_listas_candidatos(
    matriz: List[List[int]], max_cand: int = 25
) -> Tuple[List[List[int]], List[List[int]]]:
    """
    Para cada cidade u, pré-computa:
      - cand_out[u]: os `max_cand` vizinhos de saída v mais próximos (menor matriz[u][v]).
      - cand_in[u]:  os `max_cand` predecessores v mais próximos (menor matriz[v][u]).
    Essas listas aceleram drasticamente Or-opt e 3-opt direcionado em instâncias grandes.
    """
    n = len(matriz)
    k = min(max_cand, n - 1)
    cand_out: List[List[int]] = []
    cand_in: List[List[int]] = []
    for u in range(n):
        linha = matriz[u]
        cand_out.append(sorted((v for v in range(n) if v != u), key=lambda v: linha[v])[:k])
        cand_in.append(sorted((v for v in range(n) if v != u), key=lambda v: matriz[v][u])[:k])
    return cand_out, cand_in


def vizinho_mais_proximo(
    matriz: List[List[int]],
    inicio: int,
    rng: random.Random,
    rcl_size: int = 1,
) -> List[int]:
    """
    Heurística construtiva do Vizinho Mais Próximo (Nearest Neighbor) para ATSP.
    Quando rcl_size > 1, sorteia entre os `rcl_size` melhores candidatos (estilo GRASP),
    garantindo soluções iniciais diversificadas e de boa qualidade.
    """
    n = len(matriz)
    nao_visitados = set(range(n))
    nao_visitados.remove(inicio)
    tour = [inicio]
    atual = inicio

    while nao_visitados:
        linha = matriz[atual]
        if rcl_size <= 1 or len(nao_visitados) == 1:
            prox = min(nao_visitados, key=lambda v: linha[v])
        else:
            ordenados = sorted(nao_visitados, key=lambda v: linha[v])
            limite = min(rcl_size, len(ordenados))
            prox = ordenados[rng.randrange(limite)]
        tour.append(prox)
        nao_visitados.remove(prox)
        atual = prox

    return tour


def gerar_solucao_inicial(matriz: List[List[int]], rng: random.Random) -> Tuple[List[int], int]:
    """
    Gera a melhor solução inicial testando Vizinho Mais Próximo a partir de
    múltiplos nós iniciais (todos se n <= 80, ou 30 nós aleatórios para instâncias maiores).
    """
    n = len(matriz)
    if n <= 80:
        inicios = list(range(n))
    else:
        inicios = rng.sample(range(n), min(30, n))

    melhor_tour: List[int] = []
    melhor_custo = math.inf

    for s in inicios:
        tour = vizinho_mais_proximo(matriz, s, rng, rcl_size=1)
        custo = calcular_custo_tour(tour, matriz)
        if custo < melhor_custo:
            melhor_custo = custo
            melhor_tour = tour

    return melhor_tour, int(melhor_custo)


# ==============================================================================
# 3. Vizinhanças de Busca Local Especializadas para ATSP (Avaliação O(1))
# ==============================================================================
def busca_or_opt(
    tour: List[int],
    custo: int,
    matriz: List[List[int]],
    tamanho_bloco: int,
    cand_out: Optional[List[List[int]]] = None,
    cand_in: Optional[List[List[int]]] = None,
    deadline: Optional[float] = None,
) -> Tuple[List[int], int, bool]:
    """
    Movimento Or-opt(k) para ATSP (k = 1, 2 ou 3):
    Remove um bloco contíguo de k cidades e o reinsere em outra posição do ciclo
    PRESERVANDO a orientação direcional dos arcos internos do bloco.
    Avaliação incremental em O(1). Para instâncias grandes (n > 100), usa listas
    de candidatos (entrada e saída) reduzindo cada varredura de O(n^2) para O(n*L).
    """
    n = len(tour)
    if n <= tamanho_bloco + 2:
        return tour, custo, False

    usar_cand = n > 100 and cand_out is not None and cand_in is not None
    melhorou_alguma = False

    while True:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        melhorou = False

        pos: Optional[List[int]] = None
        if usar_cand:
            pos = [0] * n
            for idx, cidade in enumerate(tour):
                pos[cidade] = idx

        limite_i = n - tamanho_bloco + 1
        for i in range(limite_i):
            if deadline is not None and (i & 31) == 0 and time.perf_counter() >= deadline:
                return tour, custo, melhorou_alguma

            end_i = i + tamanho_bloco - 1
            u_first = tour[i]
            u_last = tour[end_i]
            prev_i = tour[i - 1]
            next_i = tour[(end_i + 1) % n]

            rem_bloco = (
                matriz[prev_i][next_i]
                - matriz[prev_i][u_first]
                - matriz[u_last][next_i]
            )
            row_u_last = matriz[u_last]

            if usar_cand and pos is not None and cand_in is not None and cand_out is not None:
                # Posições promissoras: logo após um predecessor próximo de u_first
                # ou imediatamente antes de um sucessor próximo de u_last
                cand_js = [pos[v] for v in cand_in[u_first]]
                cand_js.extend((pos[w] - 1) % n for w in cand_out[u_last])
                iter_j = cand_js
            else:
                iter_j = range(n)

            for j in iter_j:
                if (i == 0 and j == n - 1) or (i - 1 <= j <= end_i):
                    continue
                v_j = tour[j]
                next_j = tour[(j + 1) % n]

                delta = (
                    rem_bloco
                    + matriz[v_j][u_first]
                    + row_u_last[next_j]
                    - matriz[v_j][next_j]
                )
                if delta < 0:
                    bloco = tour[i : end_i + 1]
                    restante = tour[:i] + tour[end_i + 1 :]
                    pos_ins = (j + 1 - tamanho_bloco) if j > end_i else (j + 1)
                    tour = restante[:pos_ins] + bloco + restante[pos_ins:]
                    custo += delta
                    melhorou = True
                    melhorou_alguma = True
                    break
            if melhorou:
                break
        if not melhorou:
            break

    return tour, custo, melhorou_alguma


def busca_swap(
    tour: List[int],
    custo: int,
    matriz: List[List[int]],
    deadline: Optional[float] = None,
) -> Tuple[List[int], int, bool]:
    """
    Movimento Swap (troca das posições de duas cidades i e j) para ATSP.
    Avaliação exata em O(1), tratando separadamente nós adjacentes e não adjacentes.
    """
    n = len(tour)
    if n < 4:
        return tour, custo, False

    melhorou_alguma = False
    while True:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        melhorou = False
        for i in range(n - 1):
            if deadline is not None and (i & 31) == 0 and time.perf_counter() >= deadline:
                return tour, custo, melhorou_alguma
            a = tour[i]
            prev_a = tour[i - 1]
            next_a = tour[i + 1]

            # Caso 1: adjacentes j = i + 1
            j = i + 1
            b = next_a
            next_b = tour[(j + 1) % n]
            delta_adj = (
                matriz[prev_a][b]
                + matriz[b][a]
                + matriz[a][next_b]
                - matriz[prev_a][a]
                - matriz[a][b]
                - matriz[b][next_b]
            )
            if delta_adj < 0:
                tour[i], tour[j] = b, a
                custo += delta_adj
                melhorou = True
                melhorou_alguma = True
                break

            # Caso 2: não adjacentes (incluindo cuidado com wrap-around i=0, j=n-1)
            row_prev_a = matriz[prev_a]
            row_a = matriz[a]
            custo_a_old = row_prev_a[a] + row_a[next_a]

            for j in range(i + 2, n):
                b = tour[j]
                if i == 0 and j == n - 1:
                    prev_b = tour[j - 1]
                    delta = (
                        matriz[prev_b][a]
                        + matriz[a][b]
                        + matriz[b][next_a]
                        - matriz[prev_b][b]
                        - matriz[b][a]
                        - matriz[a][next_a]
                    )
                else:
                    prev_b = tour[j - 1]
                    next_b = tour[(j + 1) % n]
                    delta = (
                        row_prev_a[b]
                        + matriz[b][next_a]
                        + matriz[prev_b][a]
                        + row_a[next_b]
                        - custo_a_old
                        - matriz[prev_b][b]
                        - matriz[b][next_b]
                    )
                if delta < 0:
                    tour[i], tour[j] = b, a
                    custo += delta
                    melhorou = True
                    melhorou_alguma = True
                    break
            if melhorou:
                break
        if not melhorou:
            break

    return tour, custo, melhorou_alguma


def busca_2opt_assimetrico(
    tour: List[int],
    custo: int,
    matriz: List[List[int]],
    deadline: Optional[float] = None,
) -> Tuple[List[int], int, bool]:
    """
    2-opt adaptado para ATSP com avaliação exata em O(1) via somas de prefixo
    diretas (fwd) e reversas (rev). Captura melhorias em instâncias com subestruturas
    parcialmente simétricas (como ry48p e kro124p).
    """
    n = len(tour)
    if n < 4:
        return tour, custo, False

    melhorou_alguma = False
    while True:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        melhorou = False
        fwd = [0] * n
        rev = [0] * n
        for k in range(n - 1):
            u, v = tour[k], tour[k + 1]
            fwd[k + 1] = fwd[k] + matriz[u][v]
            rev[k + 1] = rev[k] + matriz[v][u]

        for i in range(1, n - 1):
            if deadline is not None and (i & 31) == 0 and time.perf_counter() >= deadline:
                return tour, custo, melhorou_alguma
            prev_i = tour[i - 1]
            ti = tour[i]
            row_prev_i = matriz[prev_i]
            row_ti = matriz[ti]
            custo_in_old = row_prev_i[ti]
            fwd_i = fwd[i]
            rev_i = rev[i]

            for j in range(i + 1, n):
                tj = tour[j]
                next_j = tour[(j + 1) % n]

                custo_antigo = custo_in_old + (fwd[j] - fwd_i) + matriz[tj][next_j]
                custo_novo = row_prev_i[tj] + (rev[j] - rev_i) + row_ti[next_j]
                delta = custo_novo - custo_antigo
                if delta < 0:
                    tour[i : j + 1] = tour[i : j + 1][::-1]
                    custo += delta
                    melhorou = True
                    melhorou_alguma = True
                    break
            if melhorou:
                break
        if not melhorou:
            break

    return tour, custo, melhorou_alguma


def busca_3opt_direcionado_candidatos(
    tour: List[int],
    custo: int,
    matriz: List[List[int]],
    cand_out: List[List[int]],
    deadline: Optional[float] = None,
) -> Tuple[List[int], int, bool]:
    """
    3-opt puramente direcionado (troca de dois segmentos adjacentes sem inversão)
    guiado por listas de candidatos de saída.
    """
    n = len(tour)
    if n < 6:
        return tour, custo, False

    melhorou_alguma = False
    while True:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        melhorou = False
        pos = [0] * n
        for idx, cidade in enumerate(tour):
            pos[cidade] = idx

        for i in range(n - 3):
            if deadline is not None and (i & 31) == 0 and time.perf_counter() >= deadline:
                return tour, custo, melhorou_alguma
            a = tour[i]
            b = tour[i + 1]
            custo_ab = matriz[a][b]

            for d in cand_out[a]:
                pos_d = pos[d]
                j = pos_d - 1
                if j <= i or j >= n - 1:
                    continue
                c = tour[j]
                custo_cd = matriz[c][d]
                custo_ad = matriz[a][d]

                for f in cand_out[c]:
                    pos_f = pos[f]
                    k = pos_f - 1 if pos_f > 0 else n - 1
                    if k <= j or k >= n:
                        continue
                    e = tour[k]
                    delta = (
                        custo_ad
                        + matriz[e][b]
                        + matriz[c][f]
                        - custo_ab
                        - custo_cd
                        - matriz[e][f]
                    )
                    if delta < 0:
                        tour = (
                            tour[: i + 1]
                            + tour[j + 1 : k + 1]
                            + tour[i + 1 : j + 1]
                            + tour[k + 1 :]
                        )
                        custo += delta
                        melhorou = True
                        melhorou_alguma = True
                        break
                if melhorou:
                    break
            if melhorou:
                break
        if not melhorou:
            break

    return tour, custo, melhorou_alguma


def busca_local_vnd(
    tour: List[int],
    custo: int,
    matriz: List[List[int]],
    cand_out: List[List[int]],
    cand_in: List[List[int]],
    deadline: Optional[float] = None,
) -> Tuple[List[int], int]:
    """
    Variable Neighborhood Descent (VND) como componente de Busca Local do ILS.
    Explora sistematicamente 6 vizinhanças assimétricas em ordem crescente de custo
    computacional:
      1. Or-opt(1) (Relocate de 1 nó)
      2. Or-opt(2) (realocação de bloco de 2 nós)
      3. Or-opt(3) (realocação de bloco de 3 nós)
      4. 3-opt Direcionado (troca de segmentos via listas de candidatos)
      5. Swap (troca de 2 nós)
      6. 2-opt Assimétrico (com prefixos diretos/reversos em O(1), aplicado se n <= 200)
    """
    n = len(tour)
    num_viz = 6 if n <= 200 else 5
    k = 0
    while k < num_viz:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        if k == 0:
            tour, custo, melhorou = busca_or_opt(tour, custo, matriz, 1, cand_out, cand_in, deadline)
        elif k == 1:
            tour, custo, melhorou = busca_or_opt(tour, custo, matriz, 2, cand_out, cand_in, deadline)
        elif k == 2:
            tour, custo, melhorou = busca_or_opt(tour, custo, matriz, 3, cand_out, cand_in, deadline)
        elif k == 3:
            tour, custo, melhorou = busca_3opt_direcionado_candidatos(
                tour, custo, matriz, cand_out, deadline
            )
        elif k == 4:
            tour, custo, melhorou = busca_swap(tour, custo, matriz, deadline)
        else:
            tour, custo, melhorou = busca_2opt_assimetrico(tour, custo, matriz, deadline)

        if melhorou:
            k = 0
        else:
            k += 1

    return tour, custo


# ==============================================================================
# 4. Operadores de Perturbação para ATSP (Escape de Ótimos Locais)
# ==============================================================================
def perturbacao_double_bridge(tour: List[int], rng: random.Random) -> List[int]:
    """
    Perturbação clássica Double-Bridge (movimento 4-opt não sequencial) adaptada
    ao ATSP: divide o tour em 4 segmentos (A, B, C, D) e reconecta preservando
    a orientação de TODOS os blocos como A + D + C + B (ou A + C + B + D).
    """
    n = len(tour)
    if n < 8:
        # Fallback para instâncias minúsculas: 2 swaps aleatórios
        novo = tour[:]
        for _ in range(2):
            i, j = rng.sample(range(n), 2)
            novo[i], novo[j] = novo[j], novo[i]
        return novo

    # Escolhe 3 pontos de corte garantindo 4 segmentos não vazios
    cortes = sorted(rng.sample(range(1, n), 3))
    c1, c2, c3 = cortes
    a = tour[:c1]
    b = tour[c1:c2]
    c = tour[c2:c3]
    d = tour[c3:]

    # Ambas as reconexões preservam a direção interna de todos os 4 segmentos
    if rng.random() < 0.5:
        return a + d + c + b
    return a + c + b + d


def perturbar_solucao(
    tour: List[int],
    forca: int,
    rng: random.Random,
) -> List[int]:
    """
    Aplica perturbação adaptativa conforme a intensidade `forca`:
    - forca == 1: 1 movimento Double-Bridge direcionado
    - forca == 2: 2 Double-Bridges ou Double-Bridge + deslocamentos de bloco
    - forca >= 3: perturbação forte (múltiplos Double-Bridges + swaps)
    """
    atual = tour[:]
    n = len(atual)
    for _ in range(min(forca, 3)):
        atual = perturbacao_double_bridge(atual, rng)

    # Em níveis mais altos de estagnação, adiciona deslocamentos aleatórios de blocos
    if forca >= 2 and n >= 10:
        for _ in range(forca - 1):
            tam = rng.randint(1, min(4, n // 4))
            i = rng.randrange(0, n - tam)
            bloco = atual[i : i + tam]
            resto = atual[:i] + atual[i + tam :]
            j = rng.randrange(0, len(resto) + 1)
            atual = resto[:j] + bloco + resto[j:]

    return atual


# ==============================================================================
# 5. Algoritmo Principal: ILS (Iterated Local Search)
# ==============================================================================
@dataclass
class ResultadoILS:
    melhor_tour: List[int]
    melhor_custo: int
    tempo_segundos: float
    iteracoes: int
    tempo_ate_melhor: float


def executar_ils(
    instancia: InstanciaATSP,
    tempo_limite: float = 5.0,
    seed: int = 42,
    max_iteracoes: int = 100_000,
    parar_no_otimo: bool = True,
) -> ResultadoILS:
    """
    Executa a meta-heurística ILS (Iterated Local Search) para uma instância ATSP.

    Fluxo do ILS:
      1. Gera solução inicial via Nearest Neighbor multi-start.
      2. Aplica Busca Local (VND) para atingir um ótimo local s*.
      3. Enquanto houver orçamento de tempo e iterações:
         a) Perturba s* -> s' (Double-Bridge direcionado com intensidade adaptativa).
         b) Aplica Busca Local (VND) em s' -> s*'.
         c) Critério de Aceitação: aceita s*' se melhorar a solução de referência
            ou realiza reinício construtivo (GRASP-NN) após estagnação prolongada.
    """
    rng = random.Random(seed)
    inicio_t = time.perf_counter()
    deadline = inicio_t + tempo_limite

    matriz = instancia.matriz
    n = instancia.dimensao
    cand_out, cand_in = construir_listas_candidatos(matriz, max_cand=min(25, max(10, n - 1)))

    # Passo 1: Solução inicial + Busca Local
    tour_ref, custo_ref = gerar_solucao_inicial(matriz, rng)
    tour_ref, custo_ref = busca_local_vnd(
        tour_ref, custo_ref, matriz, cand_out, cand_in, deadline
    )

    melhor_tour = tour_ref[:]
    melhor_custo = custo_ref
    tempo_ate_melhor = time.perf_counter() - inicio_t

    iteracao = 0
    sem_melhora = 0
    otimo = instancia.otimo_conhecido

    # Passo 2: Loop principal do ILS
    while iteracao < max_iteracoes and time.perf_counter() < deadline:
        if parar_no_otimo and otimo is not None and melhor_custo <= otimo:
            break

        iteracao += 1

        # Intensidade de perturbação adaptativa conforme estagnação
        if sem_melhora < 8:
            forca = 1
        elif sem_melhora < 20:
            forca = 2
        else:
            forca = 3

        # Reinício periódico em caso de estagnação severa (multi-start ILS)
        if sem_melhora >= 35:
            no_ini = rng.randrange(n)
            rcl = rng.choice([2, 3, 4])
            tour_cand = vizinho_mais_proximo(matriz, no_ini, rng, rcl_size=rcl)
            custo_cand = calcular_custo_tour(tour_cand, matriz)
            sem_melhora = 0
        else:
            tour_cand = perturbar_solucao(tour_ref, forca, rng)
            custo_cand = calcular_custo_tour(tour_cand, matriz)

        # Busca local sobre a solução perturbada
        tour_cand, custo_cand = busca_local_vnd(
            tour_cand, custo_cand, matriz, cand_out, cand_in, deadline
        )

        # Critério de aceitação
        if custo_cand < custo_ref:
            tour_ref = tour_cand
            custo_ref = custo_cand
            sem_melhora = 0
        elif custo_cand == custo_ref and rng.random() < 0.35:
            # Aceita empate com probabilidade para navegar em platôs (ex.: br17, p43, rbg*)
            tour_ref = tour_cand
            sem_melhora += 1
        else:
            sem_melhora += 1

        # Atualiza melhor global
        if custo_cand < melhor_custo:
            melhor_custo = custo_cand
            melhor_tour = tour_cand[:]
            tempo_ate_melhor = time.perf_counter() - inicio_t
            tour_ref = melhor_tour[:]
            custo_ref = melhor_custo
            sem_melhora = 0

    # Validação de integridade final
    custo_recalculado = calcular_custo_tour(melhor_tour, matriz)
    assert validar_tour(melhor_tour, n), f"Tour inválido gerado em {instancia.nome}!"
    assert custo_recalculado == melhor_custo, (
        f"Inconsistência de custo em {instancia.nome}: {melhor_custo} vs {custo_recalculado}"
    )

    tempo_total = time.perf_counter() - inicio_t
    return ResultadoILS(
        melhor_tour=melhor_tour,
        melhor_custo=melhor_custo,
        tempo_segundos=tempo_total,
        iteracoes=iteracao,
        tempo_ate_melhor=tempo_ate_melhor,
    )


# ==============================================================================
# 6. Interface de Linha de Comando (CLI) e Execução em Lote
# ==============================================================================
def listar_instancias(
    pasta: str,
    filtro: Optional[List[str]] = None,
    incluir_ftv_derivadas: bool = False,
) -> List[InstanciaATSP]:
    """Carrega todas as instâncias .atsp/.atsp.gz da pasta especificada."""
    arquivos = sorted(
        f for f in os.listdir(pasta) if f.endswith(".atsp") or f.endswith(".atsp.gz")
    )
    instancias: List[InstanciaATSP] = []
    ftv170_inst: Optional[InstanciaATSP] = None

    for arq in arquivos:
        inst = carregar_instancia_atsp(os.path.join(pasta, arq))
        if inst.nome == "ftv170":
            ftv170_inst = inst
        instancias.append(inst)

    if incluir_ftv_derivadas and ftv170_inst is not None:
        instancias.extend(gerar_subproblemas_ftv(ftv170_inst))

    if filtro:
        filtro_lower = {x.lower().replace(".atsp", "") for x in filtro}
        instancias = [i for i in instancias if i.nome.lower() in filtro_lower]

    instancias.sort(key=lambda x: (x.dimensao, x.nome))
    return instancias


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ILS (Iterated Local Search) para instâncias ATSP da TSPLIB 95."
    )
    parser.add_argument(
        "--pasta",
        default="instancias_atsp",
        help="Pasta contendo os arquivos .atsp (padrão: instancias_atsp).",
    )
    parser.add_argument(
        "--instancias",
        nargs="*",
        default=None,
        help="Nomes específicos de instâncias (ex.: br17 ft53 ry48p). Se omitido, roda todas.",
    )
    parser.add_argument(
        "--incluir-ftv-derivadas",
        action="store_true",
        help="Inclui os subproblemas ftv90..ftv160 derivados de ftv170 (Seção 3.3 da TSPLIB).",
    )
    parser.add_argument(
        "--tempo",
        type=float,
        default=3.0,
        help="Tempo limite (segundos) por execução em cada instância (padrão: 3.0s).",
    )
    parser.add_argument(
        "--execucoes",
        type=int,
        default=3,
        help="Número de execuções independentes (sementes diferentes) por instância (padrão: 3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semente base para reprodutibilidade (padrão: 42).",
    )
    parser.add_argument(
        "--salvar-csv",
        default=None,
        help="Caminho opcional para salvar a tabela de resultados em CSV.",
    )
    args = parser.parse_args()

    instancias = listar_instancias(args.pasta, args.instancias, args.incluir_ftv_derivadas)
    if not instancias:
        print(f"Nenhuma instância encontrada em '{args.pasta}'.")
        return

    print("=" * 96)
    print("  ILS (Iterated Local Search) com VND Assimétrico — Benchmark ATSP (TSPLIB 95)")
    print(f"  Instâncias: {len(instancias)} | Execuções/instância: {args.execucoes} | Tempo limite: {args.tempo:.1f}s")
    print("=" * 96)
    cabecalho = (
        f"{'Instância':<12} {'n':>4} {'Ótimo':>8} {'Melhor':>8} {'Média':>10} "
        f"{'Gap Melhor':>11} {'Gap Médio':>10} {'Iter/Exec':>10} {'Tempo(s)':>9}"
    )
    print(cabecalho)
    print("-" * 96)

    linhas_csv = []
    gaps_melhores: List[float] = []
    gaps_medios: List[float] = []
    otimos_atingidos = 0

    for inst in instancias:
        custos = []
        tempos = []
        iters = []
        for r in range(args.execucoes):
            res = executar_ils(
                inst,
                tempo_limite=args.tempo,
                seed=args.seed + r * 1009,
            )
            custos.append(res.melhor_custo)
            tempos.append(res.tempo_segundos)
            iters.append(res.iteracoes)

        melhor = min(custos)
        media = statistics.mean(custos)
        tempo_med = statistics.mean(tempos)
        iter_med = statistics.mean(iters)

        if inst.otimo_conhecido:
            gap_melhor = 100.0 * (melhor - inst.otimo_conhecido) / inst.otimo_conhecido
            gap_medio = 100.0 * (media - inst.otimo_conhecido) / inst.otimo_conhecido
            gaps_melhores.append(gap_melhor)
            gaps_medios.append(gap_medio)
            if melhor <= inst.otimo_conhecido:
                otimos_atingidos += 1
            otimo_str = str(inst.otimo_conhecido)
            gap_m_str = f"{gap_melhor:9.2f}%"
            gap_a_str = f"{gap_medio:9.2f}%"
        else:
            gap_melhor = None
            gap_medio = None
            otimo_str = "-"
            gap_m_str = "-"
            gap_a_str = "-"

        print(
            f"{inst.nome:<12} {inst.dimensao:>4} {otimo_str:>8} {melhor:>8} {media:>10.2f} "
            f"{gap_m_str:>11} {gap_a_str:>10} {iter_med:>10.1f} {tempo_med:>9.2f}"
        )

        linhas_csv.append({
            "algoritmo": "ILS",
            "instancia": inst.nome,
            "dimensao": inst.dimensao,
            "otimo_tsplib": inst.otimo_conhecido,
            "melhor_custo": melhor,
            "custo_medio": round(media, 2),
            "desvio_padrao": round(statistics.stdev(custos), 2) if len(custos) > 1 else 0.0,
            "gap_melhor_pct": round(gap_melhor, 4) if gap_melhor is not None else "",
            "gap_medio_pct": round(gap_medio, 4) if gap_medio is not None else "",
            "iteracoes_medias": round(iter_med, 1),
            "tempo_medio_s": round(tempo_med, 3),
        })

    print("-" * 96)
    if gaps_melhores:
        print(
            f"Resumo ILS: {otimos_atingidos}/{len(gaps_melhores)} ótimos exatos atingidos | "
            f"Gap médio (melhor): {statistics.mean(gaps_melhores):.2f}% | "
            f"Gap médio (execuções): {statistics.mean(gaps_medios):.2f}%"
        )
    print("=" * 96)

    if args.salvar_csv:
        with open(args.salvar_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(linhas_csv[0].keys()))
            writer.writeheader()
            writer.writerows(linhas_csv)
        print(f"Resultados salvos em: {args.salvar_csv}")


if __name__ == "__main__":
    main()
