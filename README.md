# Análise Socioeconômica e Desempenho no ENEM 2019

Este repositório contém uma análise aprofundada dos microdados do ENEM 2019, focada em entender como diferentes fatores socioeconômicos, estrutura familiar e trajetórias educacionais influenciam o desempenho dos candidatos nas provas.

## Estrutura do Projeto

O fluxo de processamento e análise dos dados está dividido em três arquivos principais:

### 1. `clean_data_final.ipynb`
Este notebook é a porta de entrada para os dados. Ele é responsável por:
* Carregar os microdados originais do ENEM 2019 (em sua estrutura bruta).
* Aplicar os filtros de base necessários para garantir a integridade da análise (considerando apenas alunos que estiveram **presentes em todas as provas** e que tiveram o status de **redação "Sem problemas"**).
* Invocar as funções de Feature Engineering para criar os indicadores compostos.
* Exportar o dataset final limpo e aprimorado que será utilizado na análise.

### 2. `clean_data.py`
Este script Python contém todo o "motor" lógico de Feature Engineering. Ele centraliza as funções que transformam variáveis brutas em features ricas para análise, tais como:
* **Indicadores Básicos:** `MEDIA_TOTAL`, atraso escolar e status educacional.
* **Indicadores Socioeconômicos:** `VULN_SOCIAL`, `ACESSO_DIGITAL`, renda familiar per capita, entre outros.
* **Capital Cultural Familiar:** Nível de escolaridade e ocupação dos pais.
* **Índices de Desempenho Relativo:** Cálculo de resíduos e subdesempenho utilizando regressões (Out-of-Fold) para garantir que não ocorra *data leakage* durante a modelagem.

A separação dessa lógica em um arquivo `.py` garante que as regras sejam padronizadas, testáveis e fáceis de serem importadas.

### 3. `analise-enem_final.ipynb`
O notebook principal do projeto. É aqui que os dados processados ganham vida através de:
* **Análise Univariada e Bivariada:** Visualização da distribuição de notas e do impacto isolado e combinado de vantagens estruturais.
* **Modelagem Preditiva:** Uso de modelos base (Decision Trees, Regressão Logística).
* **Extração de Regras Práticas:** Interpretação dos modelos de Machine Learning (como a árvore substituta ou *surrogate tree*) para encontrar heurísticas de negócio claras sobre quais perfis superam ou ficam abaixo das expectativas de nota.

### 4. `business_kpis.py`
Script de apuração dos KPIs de negócio. Ele lê o CSV consolidado gerado pelo notebook de limpeza e exporta `business_kpis.csv` com:
* **Diferença de desempenho por recursos domésticos:** diferença de `MEDIA_TOTAL` entre candidatos com e sem computador em casa (`Q024`/`QTD_COMPUTADORES`) e com e sem internet em casa (`Q025`/`ACESSO_DIGITAL`).
* **Gap de desempenho por vulnerabilidade:** diferença de `MEDIA_TOTAL` entre candidatos sem fatores de vulnerabilidade (`SCORE_DESVANTAGEM_EMPILHADA = 0`) e candidatos com alta vulnerabilidade (`SCORE_DESVANTAGEM_EMPILHADA >= 4`).
* **Taxa de baixa renda com alto desempenho:** percentual de candidatos no quartil inferior de renda per capita que atingem `MEDIA_TOTAL >= 700`.

### 5. `generate_interactive_trees.py`
Script que substitui as árvores estáticas em PNG por árvores navegáveis em HTML, inspiradas na experiência de navegação do KNIME. Ele gera arquivos locais em `interactive_trees/` com:
* zoom e pan;
* expansão e recolhimento de nós;
* busca por variável, regra ou classe;
* painel lateral com amostras, percentual da base, gini e distribuição por classe.

### 6. `KNIME_WORKFLOW_GUIDE.md`
Guia de montagem do mesmo pipeline no KNIME, cobrindo leitura, filtros, feature engineering, KPIs de negócio, modelagem e visualização navegável das árvores com nós nativos do KNIME.

### 7. `knime_workflows/ENEM_2019_Data_Mining_KNIME.knwf`
Workflow executável no KNIME 5.11.0 usando apenas nós KNIME nativos. Ele parte do CSV consolidado `enem_2019_filtrado_reduzido_final.csv`, cria grupos de KPI com `Rule Engine`, calcula agregações com `GroupBy`, treina uma árvore direta com `Decision Tree Learner` e também gera uma árvore substituta da regressão logística com `Logistic Regression Learner`, `Logistic Regression Predictor` e um segundo `Decision Tree View`.

## Como Executar

Para reproduzir a análise, certifique-se de ter os microdados do ENEM 2019 no mesmo diretório e siga os passos abaixo:

1. Instale as dependências (pandas, numpy, scikit-learn, matplotlib, seaborn, plotly, etc.).
2. Execute o notebook `clean_data_final.ipynb` por completo para gerar o CSV consolidado.
3. Execute `python business_kpis.py` para gerar a tabela objetiva de KPIs de negócio.
4. Execute `python generate_interactive_trees.py` para gerar as árvores navegáveis em HTML.
5. Abra `interactive_trees/index.html` no navegador para explorar as árvores.
6. Abra e execute o notebook `analise-enem_final.ipynb` para visualizar os resultados, gráficos e extração de regras do modelo.
7. Para reproduzir no KNIME, importe `knime_workflows/ENEM_2019_Data_Mining_KNIME.knwf` em `File > Import KNIME Workflow...` e execute o workflow inteiro. As árvores navegáveis ficam nos nós `Decision Tree View` e `Logistic Regression Tree View`.
