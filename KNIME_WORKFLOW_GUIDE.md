# Guia KNIME - Análise ENEM 2019

Este guia traduz o pipeline Python/notebooks deste projeto para um workflow KNIME. A montagem abaixo reproduz a análise com três blocos:

1. limpeza e feature engineering;
2. KPIs de negócio;
3. modelagem e árvores navegáveis.

## Premissas

Use o arquivo bruto `microdados_enem_2019.csv` ou, se quiser pular a etapa pesada de limpeza, use `enem_2019_filtrado_reduzido_final.csv`.

Configuração recomendada do KNIME:

* aumentar o heap em `knime.ini`, porque o CSV bruto tem cerca de 2,3 GB;
* usar armazenamento em disco quando o KNIME sugerir;
* ativar execução por streaming nos trechos de leitura/filtro, se disponível;
* salvar tabelas intermediárias em CSV/Parquet para evitar reler o microdado bruto a cada execução.

## Workflow 1 - Limpeza da Base Bruta

### 1. Leitura

Nó:

* `CSV Reader`

Configuração:

* arquivo: `microdados_enem_2019.csv`;
* separador: `;`;
* encoding: `latin-1`;
* ler apenas as colunas:

```text
NU_INSCRICAO
TP_FAIXA_ETARIA
TP_SEXO
TP_ESTADO_CIVIL
TP_COR_RACA
TP_ST_CONCLUSAO
TP_ANO_CONCLUIU
TP_ESCOLA
SG_UF_PROVA
TP_PRESENCA_CN
TP_PRESENCA_CH
TP_PRESENCA_LC
TP_PRESENCA_MT
NU_NOTA_CN
NU_NOTA_CH
NU_NOTA_LC
NU_NOTA_MT
TP_STATUS_REDACAO
NU_NOTA_REDACAO
Q001
Q002
Q003
Q004
Q005
Q006
Q007
Q008
Q009
Q010
Q011
Q022
Q024
Q025
```

### 2. Filtros de presença

Nó:

* `Rule-based Row Filter` ou sequência de `Row Filter`

Regra:

```text
$TP_PRESENCA_CN$ = 1 AND
$TP_PRESENCA_CH$ = 1 AND
$TP_PRESENCA_LC$ = 1 AND
$TP_PRESENCA_MT$ = 1 AND
$TP_STATUS_REDACAO$ = 1 => TRUE
TRUE => FALSE
```

Resultado esperado com o microdado deste projeto:

```text
3.596.019 linhas
```

## Workflow 2 - Feature Engineering

Use `Column Expressions`, `Rule Engine`, `Math Formula`, `String Manipulation`, `One to Many` e `Column Rename` conforme o tipo da transformação.

### Indicadores básicos

`MEDIA_TOTAL`

```text
mean($NU_NOTA_CN$, $NU_NOTA_CH$, $NU_NOTA_LC$, $NU_NOTA_MT$)
```

`ACESSO_DIGITAL`

Regra correta:

```text
$Q025$ = "B" => 1
TRUE => 0
```

Não use `Q007` para internet. Neste projeto, `Q007` é usado como proxy de empregado doméstico na variável `ALTA_RENDA_ESTRUTURA`.

`VULN_SOCIAL`

Mapeie `Q006` para `RENDA_ESTIMADA` primeiro. Depois:

```text
$RENDA_ESTIMADA$ < 1247.50 => 1
TRUE => 0
```

`ALTO_DESEMPENHO`

No pipeline original:

```text
$MEDIA_TOTAL$ >= 672.78 => 1
TRUE => 0
```

Para o KPI de baixa renda com alto desempenho, use o corte de negócio:

```text
$MEDIA_TOTAL$ >= 700
```

### Mapas de categorias

`MAP_QTD`

```text
A -> 0
B -> 1
C -> 2
D -> 3
E -> 4
```

Aplicar em:

```text
Q010 -> QTD_CARROS
Q011 -> QTD_MOTOS
Q024 -> QTD_COMPUTADORES
Q022 -> QTD_CELULARES
```

`BENS_SCORE`

```text
$QTD_CARROS$ + $QTD_MOTOS$ + $QTD_COMPUTADORES$ + $QTD_CELULARES$
```

`MAP_RENDA`

```text
A -> 0
B -> 499.00
C -> 1247.50
D -> 1746.50
E -> 2245.50
F -> 2744.50
G -> 3493.00
H -> 4491.00
I -> 5489.00
J -> 6487.00
K -> 7485.00
L -> 8483.00
M -> 9481.00
N -> 10978.00
O -> 13473.00
P -> 17465.00
Q -> 19960.01
```

`RENDA_FAMILIAR_PER_CAPITA`

```text
$RENDA_ESTIMADA$ / $Q005$
```

`LOG_RENDA_PER_CAPITA`

```text
log(1 + $RENDA_FAMILIAR_PER_CAPITA$)
```

`YEO_RENDA_PER_CAPITA`

No Python foi usado `PowerTransformer(method="yeo-johnson")`. No KNIME, há três caminhos:

* usar nó Python integrado para aplicar o mesmo `sklearn.preprocessing.PowerTransformer`;
* substituir por `Normalizer`/`Math Formula` com `LOG_RENDA_PER_CAPITA` se quiser workflow 100% KNIME;
* manter o CSV já processado pelo Python como entrada.

Para reprodução numérica estrita, use o Python node.

### Escolaridade e ocupação dos pais

`EDU_MAP`

```text
A -> 0
B -> 1
C -> 2
D -> 3
E -> 4
F -> 5
G -> 6
H -> missing
```

Aplicar em:

```text
Q001 -> ESCOLARIDADE_PAI_NIVEL
Q002 -> ESCOLARIDADE_MAE_NIVEL
```

`OCUP_MAP`

```text
A -> 1
B -> 2
C -> 3
D -> 4
E -> 5
F -> missing
```

Aplicar em:

```text
Q003 -> OCUPACAO_PAI_NIVEL
Q004 -> OCUPACAO_MAE_NIVEL
```

Derivações:

```text
PAIS_ESCOLARIDADE_MAX = max(ESCOLARIDADE_PAI_NIVEL, ESCOLARIDADE_MAE_NIVEL)
PAIS_OCUPACAO_MAX = max(OCUPACAO_PAI_NIVEL, OCUPACAO_MAE_NIVEL)
PAIS_ELITE_PROFISSIONAL = 1 se OCUPACAO_PAI_NIVEL = 5 ou OCUPACAO_MAE_NIVEL = 5
PAIS_ELITE_INTELECTUAL = 1 se ESCOLARIDADE_PAI_NIVEL = 6 ou ESCOLARIDADE_MAE_NIVEL = 6
CAPITAL_CULTURAL_FAMILIAR = PAIS_ESCOLARIDADE_MAX + PAIS_OCUPACAO_MAX
```

### Escola, moradia e região

Tipo de escola:

```text
ESC_PUBLICA = TP_ESCOLA = 2
ESC_PRIVADA = TP_ESCOLA = 3
ESC_NAO_DECLARADO = TP_ESCOLA = 1
```

Moradia:

```text
Q008 e Q009: A=0, B=1, C=2, D=3, E=4
MORADIA_ALTO_PADRAO = 1 se banheiros >= 3 e quartos >= 3
```

Alta renda/estrutura:

```text
ALTA_RENDA_ESTRUTURA = 1 se:
Q006 >= "L"
AND Q007 in ("B", "C", "D", "E")
AND MORADIA_ALTO_PADRAO = 1
```

Região:

Use `Rule Engine` para mapear `SG_UF_PROVA`:

```text
Norte: AC, AP, AM, PA, RO, RR, TO
Nordeste: AL, BA, CE, MA, PB, PE, PI, RN, SE
Centro-Oeste: DF, GO, MT, MS
Sudeste: ES, MG, RJ, SP
Sul: PR, RS, SC
```

Depois use `One to Many` para criar:

```text
REGIAO_Norte
REGIAO_Nordeste
REGIAO_Centro-Oeste
REGIAO_Sudeste
REGIAO_Sul
```

`DESVANTAGEM_REGIONAL`

```text
REGIAO_Norte = 1 OR REGIAO_Nordeste = 1 => 1
TRUE => 0
```

### Índices compostos

`INDICE_VANTAGEM_SOCIOECONOMICA`

```text
ALTA_RENDA_ESTRUTURA
+ PAIS_ELITE_INTELECTUAL
+ PAIS_ELITE_PROFISSIONAL
+ ACESSO_DIGITAL
+ ESC_PRIVADA
+ MORADIA_ALTO_PADRAO
```

`SCORE_DESVANTAGEM_EMPILHADA`

```text
(ESC_PUBLICA = 1 OR ESC_NAO_DECLARADO = 1)
+ VULN_SOCIAL
+ DESVANTAGEM_REGIONAL
+ (PAIS_ESCOLARIDADE_MAX < 4)
+ (RENDA_FAMILIAR_PER_CAPITA < mediana da amostra)
```

No KNIME, calcule a mediana com `GroupBy` sem colunas de agrupamento, depois faça `Cross Joiner` para anexar a mediana a todas as linhas.

`DESVANTAGEM_MAXIMA`

```text
SCORE_DESVANTAGEM_EMPILHADA = 5 => 1
TRUE => 0
```

## Workflow 3 - KPIs de Negócio

### KPI 1 - Diferença por recursos domésticos

Crie flags:

```text
TEM_COMPUTADOR = QTD_COMPUTADORES > 0
TEM_INTERNET = Q025 = "B"
```

Nós:

* `GroupBy`
* `Math Formula`
* `Concatenate`

Para computador:

1. `GroupBy` por `TEM_COMPUTADOR`;
2. agregue `MEDIA_TOTAL` com média e contagem;
3. use `Pivoting` ou `Joiner` para colocar os grupos lado a lado;
4. calcule:

```text
media_com_computador - media_sem_computador
```

Para internet, repita com `TEM_INTERNET`.

Valores obtidos no Python sobre a base deste projeto:

```text
Computador em casa: +52,77 pontos
Internet em casa: +45,89 pontos
```

### KPI 2 - Gap de vulnerabilidade

Crie grupos:

```text
SEM_VULNERABILIDADE = SCORE_DESVANTAGEM_EMPILHADA = 0
ALTA_VULNERABILIDADE = SCORE_DESVANTAGEM_EMPILHADA >= 4
```

Use `Rule Engine` para criar `GRUPO_VULNERABILIDADE`:

```text
$SCORE_DESVANTAGEM_EMPILHADA$ = 0 => "Sem vulnerabilidade"
$SCORE_DESVANTAGEM_EMPILHADA$ >= 4 => "Alta vulnerabilidade"
TRUE => "Intermediário"
```

Depois:

1. filtre apenas os dois grupos extremos;
2. `GroupBy` por `GRUPO_VULNERABILIDADE`;
3. média de `MEDIA_TOTAL`;
4. diferença:

```text
media_sem_vulnerabilidade - media_alta_vulnerabilidade
```

Valor obtido no Python:

```text
+114,73 pontos
```

### KPI 3 - Baixa renda com alto desempenho

Nós:

* `Numeric Binner` ou `Quantile Filter`/`GroupBy`;
* `Rule Engine`;
* `GroupBy`;
* `Math Formula`.

Passos:

1. Calcule o percentil 25 de `RENDA_FAMILIAR_PER_CAPITA`.
2. Anexe o valor a todas as linhas com `Cross Joiner`.
3. Crie:

```text
BAIXA_RENDA = RENDA_FAMILIAR_PER_CAPITA <= P25
ALTO_DESEMPENHO_700 = MEDIA_TOTAL >= 700
```

4. Filtre `BAIXA_RENDA = 1`.
5. Conte total e soma de `ALTO_DESEMPENHO_700`.
6. Calcule:

```text
soma(ALTO_DESEMPENHO_700) / count(*) * 100
```

Valores obtidos no Python:

```text
P25 renda per capita: 178,21
Baixa renda com MEDIA_TOTAL >= 700: 274 / 903.238 = 0,0303%
```

## Workflow 4 - Modelagem e Árvores Navegáveis

### Entrada recomendada

Use `enem_2019_filtrado_reduzido_final.csv` já processado. Isso evita reimplementar as etapas OOF em KNIME.

Colunas usadas nas árvores deste projeto:

```text
ATRASO_ESCOLAR
STATUS_EDUCACIONAL
ESCOLARIDADE_PAI_NIVEL
ESCOLARIDADE_MAE_NIVEL
OCUPACAO_PAI_NIVEL
OCUPACAO_MAE_NIVEL
PAIS_ESCOLARIDADE_MAX
PAIS_OCUPACAO_MAX
PAIS_INFO_DESCONHECIDA
BENS_SCORE
DESEQUILIBRIO_NOTAS_OBJETIVAS
RENDA_FAMILIAR_PER_CAPITA
MORADIA_ALTO_PADRAO
```

Target:

```text
ALTO_DESEMPENHO
```

### Amostra e partição

Nós:

* `Missing Value`
* `Row Sampling`
* `Partitioning`

Configuração:

```text
Row Sampling: 1.000.000 linhas, seed 42
Partitioning: 80% treino / 20% teste
Stratified sampling por ALTO_DESEMPENHO
```

### Árvore direta

Nós:

* `Decision Tree Learner`
* `Decision Tree Predictor`
* `Scorer`
* `Decision Tree View`

Configuração equivalente:

```text
Target: ALTO_DESEMPENHO
Max depth: 4
Minimum records per node/leaf: 500
Split criterion: Gini
```

O nó `Decision Tree View` é o equivalente KNIME mais próximo das árvores navegáveis geradas neste projeto.

### Regressão logística + árvore substituta

Nós:

* `Logistic Regression Learner`
* `Logistic Regression Predictor`
* `Decision Tree Learner`
* `Decision Tree View`

Passos:

1. Treine `Logistic Regression Learner` com as features acima e target `ALTO_DESEMPENHO`.
2. Use `Logistic Regression Predictor` no conjunto de treino.
3. Crie uma coluna alvo substituta com a predição da regressão logística.
4. Treine `Decision Tree Learner` usando a predição como target.
5. Visualize com `Decision Tree View`.

Configuração equivalente da árvore substituta:

```text
Max depth: 4
Seed: 42
```

Essa árvore explica o comportamento da regressão logística, não diretamente o rótulo real.

## Workflow 5 - Exportações

Saídas recomendadas:

* `CSV Writer`: `enem_2019_filtrado_reduzido_final_knime.csv`;
* `CSV Writer`: `business_kpis_knime.csv`;
* `Decision Tree View`: exportar visualização ou manter no workflow;
* `Decision Tree to Ruleset`, se quiser tabela de regras;
* `Rule Engine` ou `Table Creator` para documentar cortes usados.

## Checagens de Consistência

Ao final, compare com os valores Python:

```text
Linhas após filtro: 3.596.019
Computador em casa: +52,77 pontos
Internet em casa: +45,89 pontos
Gap sem vulnerabilidade vs alta vulnerabilidade: +114,73 pontos
Baixa renda com MEDIA_TOTAL >= 700: 0,0303%
```

Se esses números divergirem muito, os erros mais prováveis são:

* `ACESSO_DIGITAL` calculado com `Q007` em vez de `Q025`;
* `Q006` comparado como número antes de mapear faixa de renda;
* mediana de renda calculada antes dos filtros de presença/redação;
* ausência de tratamento para `H` em escolaridade dos pais e `F` em ocupação dos pais;
* árvore treinada sem amostragem estratificada.

