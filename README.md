<div align="center">
  <p>
    <img src="assets/logo-ufcirj.png" alt="Logo UFCI/RJ" height="88" />
    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
    <img src="assets/logo-ppges.png" alt="Logo PPGES - Programa de Pós-Graduação em Energia e Sociedade" height="88" />
  </p>

  <h1>Resolução do Problema do Caixeiro Viajante Assimétrico (ATSP)<br/>com ILS e Algoritmo Genético</h1>

  <p>
    <strong>PPGES – Programa de Pós-Graduação em Energia e Sociedade (UFCI/RJ)</strong><br/>
    <em>Disciplina: Estratégias Computacionais para Tomada de Decisão · Avaliação 2</em>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.8%2B%20(Biblioteca%20Padr%C3%A3o)-003f72?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.8+" />
    <img src="https://img.shields.io/badge/Benchmark-TSPLIB%2095%20(ATSP)-007791?style=for-the-badge" alt="TSPLIB 95 ATSP" />
    <img src="https://img.shields.io/badge/Grupo%201-ILS%20%26%20GA-00a878?style=for-the-badge" alt="Grupo 1: ILS e GA" />
  </p>
</div>

---

### Identificação Acadêmica

| Campo | Informação |
| :--- | :--- |
| **Instituição** | Universidade Federal de Ciência e Inovação do Rio de Janeiro (**UFCI/RJ**) |
| **Programa** | **PPGES** – Programa de Pós-Graduação em Energia e Sociedade (Mestrado) |
| **Disciplina** | Estratégias Computacionais para Tomada de Decisão |
| **Avaliação** | Avaliação 2 — **Grupo 1** (`(VNS ou ILS) e GA`) |
| **Professor** | Prof. Dr. **Pedro Henrique Gonzalez Silva** |
| **Integrantes** | • **Beatriz Mazzini Marques**<br/>• **Lincon Agrizzi Cangussu**<br/>• **Marcus Vinícius Mariath Machado Nogueira** |

### Síntese dos Resultados (19 Instâncias Oficiais TSPLIB 95 · 2,0 s/execução)

| Estratégia | Paradigma | Arquivo | Ótimos Exatos | Gap Médio (Melhor) | Gap Médio (3 Exec.) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **ILS** (*Iterated Local Search*) | Trajetória + VND Assimétrico | [`ils_atsp.py`](./ils_atsp.py) | **10 / 19** | **0,52%** | **0,75%** |
| **GA** (*Algoritmo Genético*) | Populacional (SCX + OX + Memético) | [`ga_atsp.py`](./ga_atsp.py) | **2 / 19** | **3,85%** | **4,85%** |

---

## Sumário

1. [Introdução e Contextualização](#1-introdução-e-contextualização)
2. [Formulação Matemática do ATSP](#2-formulação-matemática-do-atsp)
3. [Instâncias e Formato TSPLIB 95](#3-instâncias-e-formato-tsplib-95)
4. [Desafios Específicos do Caso Assimétrico](#4-desafios-específicos-do-caso-assimétrico)
5. [Estratégia 1: Iterated Local Search — ILS (`ils_atsp.py`)](#5-estratégia-1-iterated-local-search--ils-ils_atsppy)
6. [Estratégia 2: Algoritmo Genético — GA (`ga_atsp.py`)](#6-estratégia-2-algoritmo-genético--ga-ga_atsppy)
7. [Estrutura do Repositório e Guia de Execução](#7-estrutura-do-repositório-e-guia-de-execução)
8. [Protocolo Experimental e Resultados Comparativos](#8-protocolo-experimental-e-resultados-comparativos)
9. [Conclusões](#9-conclusões)
10. [Referências](#10-referências)

---

## 1. Introdução e Contextualização

O **Problema do Caixeiro Viajante Assimétrico** (*Asymmetric Traveling Salesman Problem* — **ATSP**) é um problema clássico de otimização combinatória pertencente à classe $\mathcal{NP}$-difícil. Ao contrário do TSP simétrico, no ATSP o custo de deslocamento entre dois vértices depende da direção percorrida ($d_{ij} \neq d_{ji}$). Essa característica surge naturalmente em diversas aplicações reais de tomada de decisão, tais como:

- **Logística urbana e roteirização:** vias de mão única, conversões proibidas, desníveis topográficos e padrões de tráfego direcionais;
- **Sequenciamento industrial (*scheduling*):** minimização de tempos de preparação (*setup*) dependentes da sequência entre tarefas em uma máquina;
- **Automação de armazéns (*stacker crane problem*):** movimentação de transelevadores e robôs industriais (origem das instâncias `rbg323`–`rbg443` da TSPLIB).

Como o número de ciclos hamiltonianos direcionados em um grafo completo de $n$ vértices cresce fatorialmente segundo $(n - 1)!$, métodos exatos (como *Branch-and-Bound* e *Branch-and-Cut*) podem demandar tempo proibitivo em instâncias de médio e grande porte. Neste trabalho, implementamos, avaliamos e comparamos duas meta-heurísticas representativas de paradigmas distintos para o ATSP sobre o conjunto oficial de instâncias da **TSPLIB 95**:

- **ILS (*Iterated Local Search*)** — meta-heurística de **trajetória** baseada em intensificação por busca local multi-vizinhança (VND) e escape estrutural por perturbação (*Double-Bridge direcionado*);
- **GA (*Genetic Algorithm*)** — meta-heurística **populacional** baseada em seleção por torneio, operadores de cruzamento direcionados (SCX e OX), mutação adaptativa, controle de diversidade e refinamento local memético.

---

## 2. Formulação Matemática do ATSP

Seja $G = (V, A)$ um grafo completo direcionado, em que $V = \{1, 2, \dots, n\}$ é o conjunto de vértices (cidades), $A = \{(i, j) \in V \times V \mid i \neq j\}$ é o conjunto de arcos direcionados e $c_{ij} \in \mathbb{Z}_{\ge 0}$ é o custo associado ao arco $(i, j)$, podendo ocorrer $c_{ij} \neq c_{ji}$.

### 2.1 Formulação em Programação Linear Inteira (PLI)

Definindo a variável binária $x_{ij} \in \{0, 1\}$, igual a $1$ se o arco $(i, j)$ pertence ao ciclo solução e $0$ caso contrário:

$$\min \sum_{i \in V} \sum_{\substack{j \in V \\ j \neq i}} c_{ij}\, x_{ij}$$

sujeito a:

$$\sum_{\substack{j \in V \\ j \neq i}} x_{ij} = 1, \quad \forall i \in V \qquad \text{(grau de saída unitário)}$$

$$\sum_{\substack{i \in V \\ i \neq j}} x_{ij} = 1, \quad \forall j \in V \qquad \text{(grau de entrada unitário)}$$

$$\sum_{i \in S} \sum_{j \in S,\, j \neq i} x_{ij} \le |S| - 1, \quad \forall S \subset V,\; 2 \le |S| \le n - 1 \qquad \text{(eliminação de subciclos — DFJ)}$$

$$x_{ij} \in \{0, 1\}, \quad \forall (i, j) \in A$$

### 2.2 Representação por Permutação (Adotada nas Meta-heurísticas)

Nas implementações de ILS e GA, uma solução viável é representada diretamente por uma permutação $\pi = (\pi_0, \pi_1, \dots, \pi_{n-1})$ dos índices $\{0, 1, \dots, n-1\}$, o que satisfaz automaticamente todas as restrições de grau e de eliminação de subciclos. A função objetivo avaliada é:

$$f(\pi) = \sum_{k=0}^{n-2} c_{\pi_k, \pi_{k+1}} + c_{\pi_{n-1}, \pi_0}$$

---

## 3. Instâncias e Formato TSPLIB 95

As instâncias utilizadas pertencem ao repositório oficial **TSPLIB 95** (*Universität Heidelberg*, Gerhard Reinelt), fornecidas no pacote `ALL_atsp.tar` e documentadas na Seção 3.3 do arquivo `Documentation.pdf`.

### 3.1 Estrutura dos Arquivos `.atsp`

Todas as instâncias ATSP da TSPLIB seguem a especificação:
- `TYPE: ATSP`
- `DIMENSION: <n>` (número de vértices)
- `EDGE_WEIGHT_TYPE: EXPLICIT`
- `EDGE_WEIGHT_FORMAT: FULL_MATRIX`
- `EDGE_WEIGHT_SECTION`: matriz completa $n \times n$ de inteiros listada linha por linha (onde $c_{ii}$ assume valores sentinela como `9999`, `9999999`, `100000000` ou `0`, nunca utilizados em tours válidos).

### 3.2 Conjunto Avaliado

O pacote `ALL_atsp.tar` contém **19 instâncias** de diferentes famílias e escalas (de $n = 17$ até $n = 443$ cidades), todas com valor ótimo global conhecido (Tabela 2 da `Documentation.pdf`):

| Família | Instâncias | Dimensões ($n$) | Origem / Característica |
| :--- | :--- | :---: | :--- |
| Repetto / Pekny | `br17`, `p43` | 17, 43 | Instâncias clássicas com muitos arcos de custo igual (platôs) |
| Fischetti (`ft*`) | `ft53`, `ft70` | 53, 70 | Instâncias fortemente assimétricas |
| Fischetti (`ftv*`) | `ftv33`, `ftv35`, `ftv38`, `ftv44`, `ftv47`, `ftv55`, `ftv64`, `ftv70`, `ftv170` | 34 a 171 | Roteirização de veículos assimétrica (Fischetti, Toth & Vigo) |
| Parcialmente simétricas | `ry48p`, `kro124p` | 48, 100 | Instâncias com subestruturas quase simétricas e alta dispersão de custos |
| Ascheuer (`rbg*`) | `rbg323`, `rbg358`, `rbg403`, `rbg443` | 323 a 443 | Aplicações reais de guindaste (*stacker crane*) em grande escala |

> **Nota sobre subproblemas derivados (`ftv90`–`ftv160`):** Conforme descrito na Seção 3.3 da `Documentation.pdf`, os arquivos `ftv90` até `ftv160` não são distribuídos separadamente, sendo definidos pelos primeiros $k + 1$ vértices de `ftv170.atsp` (ex.: `ftv120` corresponde aos primeiros 121 nós de `ftv170`). Ambos os scripts suportam automaticamente esses 8 subproblemas adicionais mediante a flag `--incluir-ftv-derivadas`.

---

## 4. Desafios Específicos do Caso Assimétrico

Um erro comum ao adaptar algoritmos de TSP simétrico para o ATSP é reutilizar diretamente o movimento **2-opt** ou cruzamentos baseados em inversão de segmentos:

- No **TSP simétrico**, inverter o segmento $(\pi_i, \pi_{i+1}, \dots, \pi_j)$ altera apenas **2 arestas** nas extremidades, pois o custo interno do segmento permanece idêntico.
- No **ATSP**, inverter esse mesmo segmento troca **todos os $j - i$ arcos internos** $(u \to v)$ por seus reversos $(v \to u)$, o que normalmente destrói boas sequências direcionadas e eleva o custo de avaliação ingênua para $O(j - i)$.

Para superar essa limitação, ambas as estratégias implementadas neste repositório foram construídas sobre dois princípios fundamentais para o ATSP:

1. **Operadores preservadores de orientação:** movimentos que removem e recolocam blocos mantendo o sentido original dos arcos internos (**Or-opt(1, 2, 3)**, **3-opt direcionado**, **Double-Bridge direcionado**, **SCX** e **OX**);
2. **Listas de candidatos bidirecionais (`cand_out` e `cand_in`):** para cada vértice $u$, pré-computam-se os $L$ sucessores de saída mais próximos ($c_{uv}$ mínimo) e os $L$ predecessores de entrada mais próximos ($c_{vu}$ mínimo), reduzindo varreduras de $O(n^2)$ e $O(n^3)$ para $O(n \cdot L)$ e $O(n \cdot L^2)$ e viabilizando instâncias de até $n = 443$ em Python puro.

---

## 5. Estratégia 1: Iterated Local Search — ILS (`ils_atsp.py`)

A implementação em [`ils_atsp.py`](./ils_atsp.py) segue o arcabouço clássico de **Iterated Local Search** (Lourenço, Martin & Stützle, 2003), composto por quatro módulos integrados:

### 5.1 Fluxo Geral do Algoritmo

```text
Algoritmo ILS_ATSP(instância, tempo_limite):
  1. Pré-computar listas de candidatos cand_out[u] e cand_in[u] (L <= 25)
  2. s_0  <- MultiStart_VizinhoMaisProximo(instância)
  3. s*   <- BuscaLocal_VND(s_0)
  4. s_best <- s*
  5. Enquanto tempo < tempo_limite e f(s_best) > ótimo_conhecido:
       a) Se estagnação >= 35 iterações:
            s' <- VizinhoMaisProximo_RCL(nó_aleatório, rcl ∈ {2, 3, 4})   # reinício construtivo
          Senão:
            força <- 1 (estag < 8), 2 (estag < 20), 3 (estag >= 20)
            s' <- Perturbação_DoubleBridgeDirecionado(s*, força)
       b) s*' <- BuscaLocal_VND(s')
       c) Se f(s*') < f(s*):
            s* <- s*'; estagnação <- 0
          Senão se f(s*') == f(s*) e rand() < 0.35:
            s* <- s*'                                                      # navegação em platôs
       d) Se f(s*') < f(s_best):
            s_best <- s*'; s* <- s*'; estagnação <- 0
  6. Validar permutação e recalcular custo exato de s_best
  7. Retornar s_best
```

### 5.2 Detalhamento dos Componentes

- **Construção Inicial (`gerar_solucao_inicial`):** executa a heurística do Vizinho Mais Próximo direcionado a partir de todos os nós (quando $n \le 80$) ou de uma amostra de 30 nós iniciais ($n > 80$), selecionando o melhor tour construtivo.
- **Busca Local — VND Assimétrico (`busca_local_vnd`):** explora 6 vizinhanças com estratégia *First Improvement* e cálculo incremental de variação de custo ($\Delta$) em **$O(1)$**:
  1. **Or-opt(1) (*Relocate*):** remove uma cidade $u$ e a reinsere entre $(v_j, v_{j+1})$ com:
     $$\Delta = c_{\text{prev}, \text{next}} + c_{v_j, u} + c_{u, v_{j+1}} - c_{\text{prev}, u} - c_{u, \text{next}} - c_{v_j, v_{j+1}}$$
  2. **Or-opt(2) e Or-opt(3):** realocam blocos contíguos de 2 e 3 cidades preservando integralmente os arcos internos. Para $n > 100$, os pontos de inserção $j$ são filtrados pelas listas `cand_in[u_first]` e `cand_out[u_last]`.
  3. **3-opt Direcionado (`busca_3opt_direcionado_candidatos`):** para cortes $i < j < k$, realiza a única reconexão 3-opt que mantém a orientação de todos os segmentos — trocando os blocos $B = [i+1 \dots j]$ e $C = [j+1 \dots k]$ — guiada por `cand_out`.
  4. **Swap (`busca_swap`):** troca as posições de duas cidades $(i, j)$, tratando separadamente os casos adjacente, não adjacente e de fechamento cíclico ($i = 0, j = n - 1$).
  5. **2-opt Assimétrico em $O(1)$ (`busca_2opt_assimetrico`):** pré-computa somas acumuladas diretas `fwd[t]` e reversas `rev[t]` ao longo do ciclo, permitindo avaliar a inversão de qualquer segmento $[i \dots j]$ em $O(1)$ exato. Aplicado para $n \le 200$, sendo especialmente eficaz em instâncias com subestruturas quase simétricas (`ry48p`, `kro124p`).
- **Perturbação (`perturbacao_double_bridge`):** movimento 4-opt não sequencial direcionado que divide o tour em 4 blocos $(A, B, C, D)$ e os reconecta como $A + D + C + B$ ou $A + C + B + D$, escapando da bacia de atração do VND sem destruir a orientação interna dos segmentos.

---

## 6. Estratégia 2: Algoritmo Genético — GA (`ga_atsp.py`)

A implementação em [`ga_atsp.py`](./ga_atsp.py) adota um **Algoritmo Genético especializado para ATSP** (com refinamento local memético leve por padrão e suporte ao modo estritamente puro via `--puro`).

### 6.1 Fluxo Evolutivo

```text
Algoritmo GA_ATSP(instância, tempo_limite):
  1. Pré-computar listas de candidatos cand_out[u] e cand_in[u]
  2. Definir tamanho populacional adaptativo (60 se n<=60; 48 se n<=180; 32 se n>180)
  3. P <- PopulaçãoInicialHíbrida(40% NN-RCL + 60% aleatórios)
  4. Se modo memético: refinar os 2 melhores indivíduos iniciais
  5. Enquanto tempo < tempo_limite e f(melhor) > ótimo_conhecido:
       a) Elitismo: preservar os E melhores indivíduos estruturalmente distintos
       b) Enquanto |P_nova| < tam_pop - n_imigrantes:
            - Selecionar pai1, pai2 via Torneio(k = 3)
            - Com prob. 0.90: filho <- SCX(65%) ou OX(35%); senão cópia de pai1
            - Com prob. adaptativa: filho <- MutaçãoDirecionada(filho)
       c) Inserir imigrantes (NN-RCL e mutações fortes do melhor global)
       d) Se modo memético:
            - Refinamento local leve no melhor filho da geração
            - Polimento extra caso haja novo recorde global
       e) P <- P_nova ordenada por custo
  6. Validar permutação e recalcular custo exato do melhor indivíduo
  7. Retornar melhor indivíduo
```

### 6.2 Operadores Genéticos Projetados para o ATSP

- **População Inicial Híbrida (`gerar_populacao_inicial`):** combina 40% de soluções construídas por Vizinho Mais Próximo com lista restrita de candidatos ($\text{RCL} \in \{1, 2, 3, 4\}$) e 60% de permutações aleatórias, fornecendo blocos construtivos de qualidade sem sacrificar a diversidade genética.
- **Seleção por Torneio ($k = 3$):** escolhe o indivíduo de menor custo entre 3 sorteados, garantindo pressão seletiva estável independentemente da magnitude dos custos da instância (que variam de dezenas em `br17` a dezenas de milhares em `ft70` e `kro124p`).
- **Cruzamento SCX — *Sequential Constructive Crossover* (65%):** baseado em Ahmed (2010), constrói o filho passo a passo a partir de um vértice inicial comparando o sucessor direcionado no Pai 1 e no Pai 2 (utilizando `cand_out` como alternativa quando o sucessor já foi visitado) e escolhendo o arco de menor custo em $O(n)$.
- **Cruzamento OX — *Order Crossover* (35%):** baseado em Davis (1985), copia um segmento contíguo do Pai 1 preservando exatamente sua direção e preenche as demais posições na ordem relativa do Pai 2. A alternância entre SCX e OX equilibra **exploração guiada por custos** e **preservação de diversidade**.
- **Mutação Direcionada Adaptativa (`mutar_cromossomo`):** aplica *Or-opt/Insertion* de blocos de 1 a 3 cidades (45%), *Swap* (30%) e *Double-Bridge direcionado* (25%). Quando há estagnação, a taxa de mutação cresce progressivamente até 65% e ativa mutação dupla (`forte=True`).
- **Controle de Diversidade e Modo Memético:** o elitismo filtra clones exatos por assinatura, imigrantes renovam parte da população a cada geração (intensificando-se em estagnação), e o refinamento local rápido (`refinamento_local_rapido`) aplica Or-opt(1, 2) e Swap guiados por candidatos apenas sobre o melhor filho da geração — preservando dezenas a centenas de gerações evolutivas dentro do limite de tempo.

---

## 7. Estrutura do Repositório e Guia de Execução

### 7.1 Estrutura de Arquivos

```text
est_comp_2/
├── README.md                # Documentação acadêmica e relatório dos experimentos
├── Documentation.pdf        # Documentação oficial TSPLIB 95 (Gerhard Reinelt)
├── ALL_atsp.tar             # Pacote compactado original das instâncias ATSP (TSPLIB 95)
├── ils_atsp.py              # Implementação autônoma da meta-heurística ILS
├── ga_atsp.py               # Implementação autônoma do Algoritmo Genético (GA)
├── resultados_ils.csv       # Resultados experimentais salvos do ILS (19 instâncias)
├── resultados_ga.csv        # Resultados experimentais salvos do GA (19 instâncias)
├── assets/                  # Identidade visual institucional utilizada no README
│   ├── logo-ufcirj.png      # Logo UFCI/RJ
│   └── logo-ppges.png       # Logo PPGES (Programa de Pós-Graduação em Energia e Sociedade)
└── instancias_atsp/         # 19 instâncias oficiais extraídas de ALL_atsp.tar
    ├── br17.atsp
    ├── ft53.atsp
    ├── ft70.atsp
    ├── ftv33.atsp ... ftv170.atsp
    ├── kro124p.atsp
    ├── p43.atsp
    ├── rbg323.atsp ... rbg443.atsp
    └── ry48p.atsp
```

### 7.2 Pré-requisitos

- **Python 3.8 ou superior** (testado em Python 3.12).
- **Nenhuma biblioteca externa é necessária** — ambos os scripts utilizam exclusivamente a biblioteca padrão do Python (`argparse`, `csv`, `dataclasses`, `gzip`, `math`, `os`, `random`, `statistics`, `time`, `typing`).

### 7.3 Como Executar

Abra o terminal na raiz do repositório (`est_comp_2/`) e execute os comandos desejados:

#### Execução padrão (todas as 19 instâncias de `instancias_atsp/`)
```bash
python ils_atsp.py
python ga_atsp.py
```

#### Reprodução exata do benchmark deste relatório (3 execuções, 2,0 s por instância, exportação em CSV)
```bash
python ils_atsp.py --execucoes 3 --tempo 2.0 --seed 42 --salvar-csv resultados_ils.csv
python ga_atsp.py --execucoes 3 --tempo 2.0 --seed 42 --salvar-csv resultados_ga.csv
```

#### Execução em instâncias específicas
```bash
python ils_atsp.py --instancias br17 p43 ry48p ft53 kro124p rbg443 --execucoes 5 --tempo 3.0
python ga_atsp.py --instancias br17 p43 ry48p ft53 kro124p rbg443 --execucoes 5 --tempo 3.0
```

#### Inclusão dos 8 subproblemas derivados de `ftv170` (`ftv90` a `ftv160`, totalizando 27 instâncias)
```bash
python ils_atsp.py --incluir-ftv-derivadas --execucoes 3 --tempo 2.0
python ga_atsp.py --incluir-ftv-derivadas --execucoes 3 --tempo 2.0
```

#### Execução do GA no modo estritamente puro (sem busca local memética)
```bash
python ga_atsp.py --puro --execucoes 3 --tempo 3.0 --salvar-csv resultados_ga_puro.csv
```

### 7.4 Referência de Parâmetros CLI

| Parâmetro | Scripts | Padrão | Descrição |
| :--- | :---: | :---: | :--- |
| `--pasta` | ILS, GA | `instancias_atsp` | Diretório com arquivos `.atsp` ou `.atsp.gz` |
| `--instancias` | ILS, GA | *(todas)* | Lista de nomes de instâncias específicas a executar |
| `--incluir-ftv-derivadas` | ILS, GA | `False` | Gera e avalia `ftv90`..`ftv160` a partir de `ftv170.atsp` |
| `--tempo` | ILS, GA | `3.0` | Tempo máximo (em segundos) por execução em cada instância |
| `--execucoes` | ILS, GA | `3` | Número de execuções independentes (sementes distintas) |
| `--seed` | ILS, GA | `42` | Semente base para reprodutibilidade (`seed + r * 1009`) |
| `--salvar-csv` | ILS, GA | `None` | Salva a tabela completa de métricas em arquivo `.csv` |
| `--populacao` | GA | *(adaptativo)* | Define um tamanho fixo de população para o GA |
| `--puro` | GA | `False` | Desativa o refinamento local (executa GA estritamente puro) |

---

## 8. Protocolo Experimental e Resultados Comparativos

### 8.1 Configuração Experimental

Para garantir comparação justa entre as duas meta-heurísticas, adotou-se o mesmo protocolo experimental:
- **Ambiente:** Python 3.12 (execução *single-thread* em CPU).
- **Orçamento:** 3 execuções independentes por instância (sementes `42`, `1051` e `2060`), com limite estrito de **2,0 segundos por execução** (com parada antecipada caso o ótimo conhecido da TSPLIB seja atingido).
- **Métrica de qualidade:** Desvio percentual relativo ao ótimo exato da Tabela 2 da `Documentation.pdf`:
  $$\text{Gap}(\%) = \frac{\text{Custo Encontrado} - \text{Ótimo TSPLIB}}{\text{Ótimo TSPLIB}} \times 100\%$$
- **Verificação:** 100% das soluções retornadas passaram por verificação automática de permutação válida e recálculo independente do custo na matriz original.

### 8.2 Tabela Comparativa Completa (19 Instâncias Oficiais)

Os dados abaixo correspondem integralmente aos arquivos [`resultados_ils.csv`](./resultados_ils.csv) e [`resultados_ga.csv`](./resultados_ga.csv):

| Instância | $n$ | Ótimo | ILS Melhor | ILS Média (± DP) | ILS Gap Melhor | ILS Gap Médio | ILS Iter/Exec | GA Melhor | GA Média (± DP) | GA Gap Melhor | GA Gap Médio | GA Ger/Exec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `br17` | 17 | 39 | **39** | 39,00 (± 0,00) | **0,00%** | 0,00% | 0,0 | **39** | 39,00 (± 0,00) | **0,00%** | 0,00% | 0,0 |
| `ftv33` | 34 | 1286 | **1286** | 1286,00 (± 0,00) | **0,00%** | 0,00% | 21,3 | 1339 | 1344,67 (± 8,96) | 4,12% | 4,56% | 1074,7 |
| `ftv35` | 36 | 1473 | **1473** | 1474,33 (± 1,15) | **0,00%** | 0,09% | 179,0 | 1491 | 1496,33 (± 4,62) | 1,22% | 1,58% | 947,0 |
| `ftv38` | 39 | 1530 | **1532** | 1534,67 (± 4,62) | **0,13%** | 0,31% | 211,3 | 1581 | 1595,67 (± 12,70) | 3,33% | 4,29% | 860,3 |
| `p43` | 43 | 5620 | **5620** | 5620,00 (± 0,00) | **0,00%** | 0,00% | 35,3 | 5627 | 5631,33 (± 6,66) | 0,12% | 0,20% | 770,7 |
| `ftv44` | 45 | 1613 | **1623** | 1626,67 (± 6,35) | **0,62%** | 0,85% | 131,3 | 1658 | 1668,33 (± 14,57) | 2,79% | 3,43% | 722,0 |
| `ftv47` | 48 | 1776 | **1776** | 1779,67 (± 6,35) | **0,00%** | 0,21% | 81,0 | 1853 | 1858,00 (± 8,66) | 4,34% | 4,62% | 637,7 |
| `ry48p` | 48 | 14422 | **14422** | 14487,00 (± 61,39) | **0,00%** | 0,45% | 55,7 | 14532 | 14855,33 (± 280,13) | 0,76% | 3,00% | 603,0 |
| `ft53` | 53 | 6905 | **6950** | 6963,33 (± 11,55) | **0,65%** | 0,84% | 60,0 | 7165 | 7435,67 (± 252,18) | 3,77% | 7,69% | 515,0 |
| `ftv55` | 56 | 1608 | **1608** | 1614,67 (± 11,55) | **0,00%** | 0,41% | 36,3 | **1608** | 1633,67 (± 27,68) | **0,00%** | 1,60% | 439,3 |
| `ftv64` | 65 | 1839 | **1839** | 1849,67 (± 10,07) | **0,00%** | 0,58% | 56,3 | 1896 | 1919,67 (± 31,94) | 3,10% | 4,39% | 472,3 |
| `ft70` | 70 | 38673 | **38712** | 38737,67 (± 24,17) | **0,10%** | 0,17% | 53,3 | 39589 | 39647,33 (± 57,52) | 2,37% | 2,52% | 394,0 |
| `ftv70` | 71 | 1950 | **1950** | 1954,67 (± 4,51) | **0,00%** | 0,24% | 44,3 | 2081 | 2114,00 (± 28,62) | 6,72% | 8,41% | 407,3 |
| `kro124p` | 100 | 36230 | **36631** | 36841,00 (± 184,16) | **1,11%** | 1,69% | 20,0 | 39415 | 39763,00 (± 327,43) | 8,79% | 9,75% | 224,0 |
| `ftv170` | 171 | 2755 | **2857** | 2870,00 (± 12,53) | **3,70%** | 4,17% | 21,7 | 3055 | 3140,00 (± 75,66) | 10,89% | 13,97% | 106,0 |
| `rbg323` | 323 | 1326 | **1344** | 1349,67 (± 5,13) | **1,36%** | 1,78% | 8,0 | 1430 | 1433,67 (± 5,51) | 7,84% | 8,12% | 46,7 |
| `rbg358` | 358 | 1163 | **1187** | 1188,33 (± 1,53) | **2,06%** | 2,18% | 7,7 | 1285 | 1292,67 (± 8,02) | 10,49% | 11,15% | 41,0 |
| `rbg403` | 403 | 2465 | **2465** | 2466,67 (± 2,08) | **0,00%** | 0,07% | 6,7 | 2491 | 2491,33 (± 0,58) | 1,05% | 1,07% | 32,7 |
| `rbg443` | 443 | 2720 | **2723** | 2723,67 (± 1,15) | **0,11%** | 0,13% | 5,7 | 2761 | 2766,67 (± 6,03) | 1,51% | 1,72% | 28,7 |
| **Média Geral** | — | — | **10/19 ótimos** | — | **0,52%** | **0,75%** | — | **2/19 ótimos** | — | **3,85%** | **4,85%** | — |

---

## 9. Conclusões

1. **Superioridade do ILS em orçamentos curtos (intensificação vs. diversificação):**  
   Com apenas 2,0 segundos por execução em Python puro, o **ILS atingiu 10 de 19 ótimos exatos** (incluindo `ry48p`, `ftv70` e `rbg403`, com 403 cidades), alcançando *gap* médio de **0,52%** (0,75% na média de todas as execuções) e baixa variabilidade entre sementes. O VND multi-vizinhança (Or-opt 1/2/3 + 3-opt direcionado + Swap + 2-opt assimétrico) garante exploração exaustiva de ótimos locais de alta qualidade, enquanto o *Double-Bridge direcionado* promove saltos estruturais limpos sem violar a assimetria dos arcos.

2. **Desempenho e papel complementar do Algoritmo Genético:**  
   O **GA** atingiu o ótimo global em `br17` e `ftv55`, apresentou desvios inferiores a 1,6% em instâncias desafiadoras (`p43`: 0,12%, `ry48p`: 0,76%, `rbg403`: 1,05%, `rbg443`: 1,51%) e obteve *gap* médio geral de **3,85%**, completando entre **28 e 1.074 gerações** por execução. O comportamento observado confirma um resultado bem documentado na literatura: algoritmos evolutivos distribuem seu esforço computacional por toda a população, privilegiando **diversificação global**, mas necessitam de maior horizonte de tempo ou busca local mais intensa (hibridização memética profunda) para igualar a velocidade de convergência de uma busca de trajetória especializada como o ILS.

3. **Impacto das listas de candidatos e da estrutura das instâncias:**  
   Em instâncias de grande porte (`rbg323`–`rbg443`), o uso de listas de candidatos de entrada e saída (`cand_in` e `cand_out`) foi decisivo para manter o tempo estritamente controlado em 2,0 segundos e ainda assim alcançar *gaps* de 0,00% (`rbg403`) e 0,11% (`rbg443`) no ILS, e 1,05%–1,51% no GA. Já em `ftv170`, que apresenta forte densidade de arcos curtos competitivos, a busca precisa explorar mais combinações de blocos longos, motivo pelo qual ambos os métodos exibiram seus maiores desvios relativos nessa instância (3,70% no ILS e 10,89% no GA), reduzíveis com o aumento do orçamento de tempo (`--tempo 10.0`).

---

## 10. Referências

- **REINELT, G.** *TSPLIB 95 — Documentation*. Institut für Angewandte Mathematik, Universität Heidelberg, 1995. Disponível em: <https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/>.

---

<div align="center">
  <img src="assets/logo-ufcirj.png" alt="UFCI/RJ" height="42" />
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/logo-ppges.png" alt="PPGES" height="42" />
  <br/>
  <sub><strong>PPGES – Programa de Pós-Graduação em Energia e Sociedade (UFCI/RJ)</strong> · Estratégias Computacionais para Tomada de Decisão · Avaliação 2</sub>
</div>
