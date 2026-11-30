#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Resolução do Problema do Caixeiro Viajante Assimétrico (ATSP - TSPLIB 95)
Estratégia: GA (Algoritmo Genético / Memético) especializado para ATSP.

Baseado nas especificações da documentação TSPLIB 95 (Gerhard Reinelt):
- Formato de entrada: TYPE: ATSP, EDGE_WEIGHT_TYPE: EXPLICIT, EDGE_WEIGHT_FORMAT: FULL_MATRIX.
- Instâncias oficiais da Tabela 2 (ALL_atsp.tar), incluindo suporte opcional aos
  subproblemas derivados de ftv170 (ftv90 a ftv160, conforme Seção 3.3 da documentação).

Componentes principais do GA:
- Representação por permutação direcionada das cidades.
- População inicial híbrida (Vizinho Mais Próximo randomizado + permutações aleatórias).
- Seleção por Torneio (k = 3).
- Cruzamento especializado para ATSP: combinação de SCX (Sequential Constructive Crossover)
  e OX (Order Crossover), ambos preservando a natureza direcionada dos arcos.
- Mutação direcionada: Insertion/Or-opt, Swap e Double-Bridge.
- Elitismo com prevenção de clones + reintrodução de diversidade (imigrantes) em estagnação.
- Busca local leve (modo memético padrão; pode ser desativada com --puro para GA estritamente puro).

Dependências: Apenas biblioteca padrão do Python 3.
"""

from __future__ import annotations

import argparse
import csv
import gzip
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
    """Lê um arquivo .atsp ou .atsp.gz no formato TSPLIB 95 (FULL_MATRIX)."""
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
    conforme especificado na Seção 3.3 da documentação TSPLIB 95.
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
    """Verifica se o cromossomo é uma permutação válida de 0..n-1."""
    return len(tour) == n and len(set(tour)) == n and min(tour) == 0 and max(tour) == n - 1


def construir_listas_candidatos(
    matriz: List[List[int]], max_cand: int = 20
) -> Tuple[List[List[int]], List[List[int]]]:
    """
    Pré-computa os `max_cand` vizinhos de saída (cand_out) e de entrada (cand_in)
    mais próximos de cada cidade, acelerando o SCX e o refinamento local.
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


# ==============================================================================
# 2. Geração da População Inicial
# ==============================================================================
def vizinho_mais_proximo_randomizado(
    matriz: List[List[int]],
    inicio: int,
    rng: random.Random,
    rcl_size: int = 3,
) -> List[int]:
    """Constrói um cromossomo via Vizinho Mais Próximo com lista restrita (RCL)."""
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
            prox = ordenados[rng.randrange(min(rcl_size, len(ordenados)))]
        tour.append(prox)
        nao_visitados.remove(prox)
        atual = prox

    return tour


def gerar_populacao_inicial(
    matriz: List[List[int]],
    tam_pop: int,
    rng: random.Random,
) -> List[Tuple[int, List[int]]]:
    """
    Inicializa a população combinando:
    - 40% de indivíduos construtivos (Vizinho Mais Próximo guloso/randomizado)
    - 60% de permutações aleatórias (alta diversidade inicial)
    """
    n = len(matriz)
    populacao: List[Tuple[int, List[int]]] = []
    n_construtivos = max(2, int(tam_pop * 0.4))

    for i in range(n_construtivos):
        inicio = i % n if i < n else rng.randrange(n)
        rcl = 1 if i < min(5, n_construtivos // 2) else rng.choice([2, 3, 4])
        ind = vizinho_mais_proximo_randomizado(matriz, inicio, rng, rcl_size=rcl)
        populacao.append((calcular_custo_tour(ind, matriz), ind))

    base = list(range(n))
    for _ in range(tam_pop - n_construtivos):
        ind = base[:]
        rng.shuffle(ind)
        populacao.append((calcular_custo_tour(ind, matriz), ind))

    populacao.sort(key=lambda x: x[0])
    return populacao


# ==============================================================================
# 3. Operadores Genéticos Especializados para ATSP
# ==============================================================================
def selecao_torneio(
    populacao: List[Tuple[int, List[int]]],
    rng: random.Random,
    k: int = 3,
) -> List[int]:
    """Seleção por Torneio de tamanho k (minimização de custo)."""
    tam = len(populacao)
    melhor_idx = rng.randrange(tam)
    melhor_custo = populacao[melhor_idx][0]
    for _ in range(k - 1):
        idx = rng.randrange(tam)
        if populacao[idx][0] < melhor_custo:
            melhor_custo = populacao[idx][0]
            melhor_idx = idx
    return populacao[melhor_idx][1]


def crossover_ox(pai1: List[int], pai2: List[int], rng: random.Random) -> List[int]:
    """
    Order Crossover (OX):
    Preserva integralmente um subsegmento contíguo do pai1 (mantendo sua direção!)
    e preenche as posições restantes na ordem relativa exata do pai2.
    """
    n = len(pai1)
    a = rng.randrange(n)
    b = rng.randrange(n)
    if a > b:
        a, b = b, a
    if a == 0 and b == n - 1:
        b -= 1

    filho = [-1] * n
    presente = [False] * n
    for i in range(a, b + 1):
        gene = pai1[i]
        filho[i] = gene
        presente[gene] = True

    pos = (b + 1) % n
    for idx in range(n):
        gene = pai2[(b + 1 + idx) % n]
        if not presente[gene]:
            filho[pos] = gene
            pos = (pos + 1) % n

    return filho


def crossover_scx(
    pai1: List[int],
    pai2: List[int],
    matriz: List[List[int]],
    candidatos: List[List[int]],
    rng: random.Random,
) -> List[int]:
    """
    Sequential Constructive Crossover (SCX - Ahmed, 2010) otimizado para ATSP:
    A partir de um nó inicial p, examina o sucessor direcionado de p no pai1 e no pai2.
    Se algum sucessor já foi visitado, busca o primeiro nó não visitado na lista de
    candidatos mais próximos de p (ou próximo livre sequencial), e escolhe o arco
    direcionado de menor custo entre as duas alternativas.
    """
    n = len(pai1)
    # Mapa de sucessores diretos em O(n)
    next1 = [0] * n
    next2 = [0] * n
    for i in range(n - 1):
        next1[pai1[i]] = pai1[i + 1]
        next2[pai2[i]] = pai2[i + 1]
    next1[pai1[-1]] = pai1[0]
    next2[pai2[-1]] = pai2[0]

    visitado = [False] * n
    inicio = pai1[0] if rng.random() < 0.5 else pai2[0]
    filho = [inicio]
    visitado[inicio] = True
    atual = inicio

    # Ponteiro sequencial para garantir complexidade O(n) no pior caso
    ptr_livre = 0

    for _ in range(n - 1):
        c1 = next1[atual]
        if visitado[c1]:
            c1 = -1
        c2 = next2[atual]
        if visitado[c2]:
            c2 = -1

        if c1 != -1 and c2 != -1:
            escolhido = c1 if matriz[atual][c1] <= matriz[atual][c2] else c2
        elif c1 != -1:
            # Compara c1 com melhor candidato ainda livre
            cand_alt = -1
            for v in candidatos[atual]:
                if not visitado[v]:
                    cand_alt = v
                    break
            if cand_alt != -1 and matriz[atual][cand_alt] < matriz[atual][c1]:
                escolhido = cand_alt
            else:
                escolhido = c1
        elif c2 != -1:
            cand_alt = -1
            for v in candidatos[atual]:
                if not visitado[v]:
                    cand_alt = v
                    break
            if cand_alt != -1 and matriz[atual][cand_alt] < matriz[atual][c2]:
                escolhido = cand_alt
            else:
                escolhido = c2
        else:
            # Ambos sucessores já visitados: usa lista de candidatos ou próximo livre
            escolhido = -1
            for v in candidatos[atual]:
                if not visitado[v]:
                    escolhido = v
                    break
            if escolhido == -1:
                while visitado[ptr_livre]:
                    ptr_livre += 1
                escolhido = ptr_livre

        filho.append(escolhido)
        visitado[escolhido] = True
        atual = escolhido

    return filho


def mutar_cromossomo(tour: List[int], rng: random.Random, forte: bool = False) -> List[int]:
    """
    Mutação orientada para ATSP (evita inversões aleatórias que destroem arcos direcionados):
    - Insertion / Or-opt (move bloco de 1..3 cidades preservando direção)
    - Swap (troca duas cidades)
    - Double-Bridge direcionado (reconecta 4 segmentos sem inverter blocos)
    """
    n = len(tour)
    novo = tour[:]
    if n < 4:
        return novo

    repeticoes = 2 if forte else 1
    for _ in range(repeticoes):
        op = rng.random()
        if op < 0.45:
            # Insertion / Or-opt preservando orientação
            tam = rng.randint(1, min(3, n - 2))
            i = rng.randrange(0, n - tam + 1)
            bloco = novo[i : i + tam]
            resto = novo[:i] + novo[i + tam :]
            j = rng.randrange(0, len(resto) + 1)
            novo = resto[:j] + bloco + resto[j:]
        elif op < 0.75:
            # Swap de duas cidades
            i, j = rng.sample(range(n), 2)
            novo[i], novo[j] = novo[j], novo[i]
        else:
            # Double-Bridge direcionado (se n >= 8) ou deslocamento simples
            if n >= 8:
                c1, c2, c3 = sorted(rng.sample(range(1, n), 3))
                novo = novo[:c1] + novo[c3:] + novo[c2:c3] + novo[c1:c2]
            else:
                i, j = rng.sample(range(n), 2)
                novo[i], novo[j] = novo[j], novo[i]
    return novo


# ==============================================================================
# 4. Refinamento Local Leve (Componente Memético Opcional do GA)
# ==============================================================================
def refinamento_local_rapido(
    tour: List[int],
    custo: int,
    matriz: List[List[int]],
    cand_out: List[List[int]],
    cand_in: List[List[int]],
    max_movimentos: int = 80,
    deadline: Optional[float] = None,
) -> Tuple[List[int], int]:
    """
    Refinamento local rápido guiado por listas de candidatos para ATSP:
    aplica Or-opt(1), Or-opt(2) e Swap direcionados em O(n*L) por varredura,
    mantendo o custo computacional baixo mesmo em instâncias grandes (rbg443).
    """
    n = len(tour)
    if n < 4:
        return tour, custo

    usar_cand = n > 60
    movimentos = 0

    for tamanho_bloco in (1, 2):
        if n <= tamanho_bloco + 2 or movimentos >= max_movimentos:
            continue

        while movimentos < max_movimentos:
            if deadline is not None and time.perf_counter() >= deadline:
                return tour, custo

            melhorou = False
            pos: Optional[List[int]] = None
            if usar_cand:
                pos = [0] * n
                for idx, cidade in enumerate(tour):
                    pos[cidade] = idx

            limite_i = n - tamanho_bloco + 1
            for i in range(limite_i):
                if deadline is not None and (i & 31) == 0 and time.perf_counter() >= deadline:
                    return tour, custo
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

                if usar_cand and pos is not None:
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
                        resto = tour[:i] + tour[end_i + 1 :]
                        pos_ins = (j + 1 - tamanho_bloco) if j > end_i else (j + 1)
                        tour = resto[:pos_ins] + bloco + resto[pos_ins:]
                        custo += delta
                        movimentos += 1
                        melhorou = True
                        break
                if melhorou:
                    break
            if not melhorou:
                break

    # 1 varredura de Swap guiada (ou completa para n <= 100)
    if movimentos < max_movimentos and (deadline is None or time.perf_counter() < deadline):
        pos_s = [0] * n
        for idx, cidade in enumerate(tour):
            pos_s[cidade] = idx

        for i in range(n - 1):
            if deadline is not None and (i & 31) == 0 and time.perf_counter() >= deadline:
                break
            a = tour[i]
            prev_a = tour[i - 1]
            next_a = tour[i + 1]

            # Adjacente j = i + 1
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
                pos_s[b], pos_s[a] = i, j
                custo += delta_adj
                continue

            row_prev_a = matriz[prev_a]
            row_a = matriz[a]
            custo_a_old = row_prev_a[a] + row_a[next_a]

            if n <= 100:
                iter_j_s = range(i + 2, n)
            else:
                # Testa apenas nós que sejam bons sucessores de prev_a ou bons predecessores de next_a
                iter_j_s = [pos_s[v] for v in cand_out[prev_a] if pos_s[v] >= i + 2]

            for j in iter_j_s:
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
                    pos_s[b], pos_s[a] = i, j
                    custo += delta
                    break

    return tour, custo


# ==============================================================================
# 5. Algoritmo Principal: GA (Algoritmo Genético)
# ==============================================================================
@dataclass
class ResultadoGA:
    melhor_tour: List[int]
    melhor_custo: int
    tempo_segundos: float
    geracoes: int
    tempo_ate_melhor: float


def executar_ga(
    instancia: InstanciaATSP,
    tempo_limite: float = 5.0,
    seed: int = 42,
    tam_populacao: Optional[int] = None,
    taxa_crossover: float = 0.90,
    taxa_mutacao: float = 0.25,
    elitismo: int = 4,
    usar_busca_local: bool = True,
    max_geracoes: int = 50_000,
    parar_no_otimo: bool = True,
) -> ResultadoGA:
    """
    Executa o Algoritmo Genético (GA) especializado para ATSP.

    Fluxo evolutivo:
      1. Inicializa população híbrida (NN randomizado + aleatórios).
      2. A cada geração:
         a) Preserva os `elitismo` melhores indivíduos distintos.
         b) Seleciona pares de pais por Torneio (k = 3).
         c) Gera filhos via SCX (60%) ou OX (40%).
         d) Aplica mutação direcionada (com taxa adaptativa em estagnação).
         e) No modo memético padrão, aplica refinamento local leve nos filhos
            promissores / melhor da geração.
         f) Controla diversidade com substituição de clones e imigrantes periódicos.
    """
    rng = random.Random(seed)
    inicio_t = time.perf_counter()
    deadline = inicio_t + tempo_limite

    matriz = instancia.matriz
    n = instancia.dimensao
    otimo = instancia.otimo_conhecido

    # Tamanho populacional adaptativo se não fornecido explicitamente
    if tam_populacao is None:
        if n <= 60:
            tam_pop = 60
        elif n <= 180:
            tam_pop = 48
        else:
            tam_pop = 32
    else:
        tam_pop = max(10, tam_populacao)

    elitismo = min(elitismo, tam_pop // 4)
    cand_out, cand_in = construir_listas_candidatos(matriz, max_cand=min(20, max(8, n - 1)))

    # Passo 1: População inicial
    populacao = gerar_populacao_inicial(matriz, tam_pop, rng)

    # No modo memético, refina apenas os 2 melhores iniciais para não consumir o tempo evolutivo
    if usar_busca_local:
        for idx in range(min(2, tam_pop)):
            if time.perf_counter() >= deadline:
                break
            c, t = populacao[idx]
            t_ref, c_ref = refinamento_local_rapido(
                t, c, matriz, cand_out, cand_in, max_movimentos=80, deadline=deadline
            )
            populacao[idx] = (c_ref, t_ref)
        populacao.sort(key=lambda x: x[0])

    melhor_custo, melhor_tour = populacao[0][0], populacao[0][1][:]
    tempo_ate_melhor = time.perf_counter() - inicio_t

    geracao = 0
    sem_melhora = 0

    # Passo 2: Loop evolutivo
    while geracao < max_geracoes and time.perf_counter() < deadline:
        if parar_no_otimo and otimo is not None and melhor_custo <= otimo:
            break

        geracao += 1

        # Taxa de mutação adaptativa quando há estagnação
        mut_atual = min(0.65, taxa_mutacao + 0.02 * (sem_melhora // 5))
        mut_forte = sem_melhora >= 12

        # Elitismo com prevenção de clones exatos de custo
        nova_pop: List[Tuple[int, List[int]]] = []
        assinaturas_vistas = set()
        for c, t in populacao:
            chave = (c, t[0], t[1], t[n // 2])
            if chave not in assinaturas_vistas:
                nova_pop.append((c, t[:]))
                assinaturas_vistas.add(chave)
            if len(nova_pop) >= elitismo:
                break

        # Caso a população tenha colapsado, garante ao menos o melhor indivíduo
        if not nova_pop:
            nova_pop.append((populacao[0][0], populacao[0][1][:]))

        # Número de imigrantes para manter diversidade genética
        n_imigrantes = max(2, tam_pop // 10) if sem_melhora < 20 else max(4, tam_pop // 3)
        alvo_filhos = tam_pop - n_imigrantes

        # Geração de filhos via Seleção + Cruzamento + Mutação
        melhor_filho_idx = -1
        melhor_filho_custo = 10**18
        while len(nova_pop) < alvo_filhos and time.perf_counter() < deadline:
            pai1 = selecao_torneio(populacao, rng, k=3)
            pai2 = selecao_torneio(populacao, rng, k=3)

            if rng.random() < taxa_crossover:
                if rng.random() < 0.65:
                    filho = crossover_scx(pai1, pai2, matriz, cand_out, rng)
                else:
                    filho = crossover_ox(pai1, pai2, rng)
            else:
                filho = pai1[:]

            if rng.random() < mut_atual:
                filho = mutar_cromossomo(filho, rng, forte=mut_forte)

            custo_filho = calcular_custo_tour(filho, matriz)
            if custo_filho < melhor_filho_custo:
                melhor_filho_custo = custo_filho
                melhor_filho_idx = len(nova_pop)
            nova_pop.append((custo_filho, filho))

        # Imigrantes (renovação genética: metade construtiva randomizada, metade mutação forte do melhor)
        while len(nova_pop) < tam_pop and time.perf_counter() < deadline:
            if rng.random() < 0.5:
                ind = vizinho_mais_proximo_randomizado(
                    matriz, rng.randrange(n), rng, rcl_size=rng.choice([2, 3, 5])
                )
            else:
                ind = mutar_cromossomo(melhor_tour, rng, forte=True)
            custo_ind = calcular_custo_tour(ind, matriz)
            nova_pop.append((custo_ind, ind))

        # Refinamento local direcionado: aplica apenas no melhor filho da geração
        # (garante dezenas/centenas de gerações mesmo em n > 300!)
        if usar_busca_local and melhor_filho_idx != -1 and time.perf_counter() < deadline:
            c_f, t_f = nova_pop[melhor_filho_idx]
            max_mov = 60 if n <= 180 else 25
            t_f, c_f = refinamento_local_rapido(
                t_f, c_f, matriz, cand_out, cand_in,
                max_movimentos=max_mov, deadline=deadline
            )
            nova_pop[melhor_filho_idx] = (c_f, t_f)

        nova_pop.sort(key=lambda x: x[0])

        # Se surgiu um novo recorde global, aplica um polimento extra no campeão
        if usar_busca_local and nova_pop[0][0] < melhor_custo and time.perf_counter() < deadline:
            c_top, t_top = nova_pop[0]
            t_top, c_top = refinamento_local_rapido(
                t_top, c_top, matriz, cand_out, cand_in,
                max_movimentos=100, deadline=deadline
            )
            nova_pop[0] = (c_top, t_top)
            nova_pop.sort(key=lambda x: x[0])

        populacao = nova_pop[:tam_pop]

        if populacao[0][0] < melhor_custo:
            melhor_custo = populacao[0][0]
            melhor_tour = populacao[0][1][:]
            tempo_ate_melhor = time.perf_counter() - inicio_t
            sem_melhora = 0
        else:
            sem_melhora += 1
            if sem_melhora >= 35:
                sem_melhora = 0  # reinicia ciclo adaptativo após rodada de imigrantes

    # Validação de integridade final
    custo_recalculado = calcular_custo_tour(melhor_tour, matriz)
    assert validar_tour(melhor_tour, n), f"Tour inválido gerado em {instancia.nome}!"
    assert custo_recalculado == melhor_custo, (
        f"Inconsistência de custo em {instancia.nome}: {melhor_custo} vs {custo_recalculado}"
    )

    tempo_total = time.perf_counter() - inicio_t
    return ResultadoGA(
        melhor_tour=melhor_tour,
        melhor_custo=melhor_custo,
        tempo_segundos=tempo_total,
        geracoes=geracao,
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
        description="GA (Algoritmo Genético) para instâncias ATSP da TSPLIB 95."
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
        "--populacao",
        type=int,
        default=None,
        help="Tamanho fixo da população (padrão: adaptativo conforme dimensão n).",
    )
    parser.add_argument(
        "--puro",
        action="store_true",
        help="Desativa o refinamento local (executa GA estritamente puro sem busca local).",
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

    modo = "GA Puro (sem busca local)" if args.puro else "GA Memético (SCX + OX + Refinamento Local)"
    print("=" * 98)
    print(f"  {modo} — Benchmark ATSP (TSPLIB 95)")
    print(f"  Instâncias: {len(instancias)} | Execuções/instância: {args.execucoes} | Tempo limite: {args.tempo:.1f}s")
    print("=" * 98)
    cabecalho = (
        f"{'Instância':<12} {'n':>4} {'Ótimo':>8} {'Melhor':>8} {'Média':>10} "
        f"{'Gap Melhor':>11} {'Gap Médio':>10} {'Ger/Exec':>10} {'Tempo(s)':>9}"
    )
    print(cabecalho)
    print("-" * 98)

    linhas_csv = []
    gaps_melhores: List[float] = []
    gaps_medios: List[float] = []
    otimos_atingidos = 0

    for inst in instancias:
        custos = []
        tempos = []
        geracoes = []
        for r in range(args.execucoes):
            res = executar_ga(
                inst,
                tempo_limite=args.tempo,
                seed=args.seed + r * 1009,
                tam_populacao=args.populacao,
                usar_busca_local=not args.puro,
            )
            custos.append(res.melhor_custo)
            tempos.append(res.tempo_segundos)
            geracoes.append(res.geracoes)

        melhor = min(custos)
        media = statistics.mean(custos)
        tempo_med = statistics.mean(tempos)
        ger_med = statistics.mean(geracoes)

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
            f"{gap_m_str:>11} {gap_a_str:>10} {ger_med:>10.1f} {tempo_med:>9.2f}"
        )

        linhas_csv.append({
            "algoritmo": "GA_puro" if args.puro else "GA",
            "instancia": inst.nome,
            "dimensao": inst.dimensao,
            "otimo_tsplib": inst.otimo_conhecido,
            "melhor_custo": melhor,
            "custo_medio": round(media, 2),
            "desvio_padrao": round(statistics.stdev(custos), 2) if len(custos) > 1 else 0.0,
            "gap_melhor_pct": round(gap_melhor, 4) if gap_melhor is not None else "",
            "gap_medio_pct": round(gap_medio, 4) if gap_medio is not None else "",
            "geracoes_medias": round(ger_med, 1),
            "tempo_medio_s": round(tempo_med, 3),
        })

    print("-" * 98)
    if gaps_melhores:
        print(
            f"Resumo GA: {otimos_atingidos}/{len(gaps_melhores)} ótimos exatos atingidos | "
            f"Gap médio (melhor): {statistics.mean(gaps_melhores):.2f}% | "
            f"Gap médio (execuções): {statistics.mean(gaps_medios):.2f}%"
        )
    print("=" * 98)

    if args.salvar_csv:
        with open(args.salvar_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(linhas_csv[0].keys()))
            writer.writeheader()
            writer.writerows(linhas_csv)
        print(f"Resultados salvos em: {args.salvar_csv}")


if __name__ == "__main__":
    main()
