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

## Como Executar

Para reproduzir a análise, certifique-se de ter os microdados do ENEM 2019 no mesmo diretório e siga os passos abaixo:

1. Instale as dependências (pandas, numpy, scikit-learn, matplotlib, seaborn, plotly, etc.).
2. Execute o notebook `clean_data_final.ipynb` por completo para gerar o CSV consolidado.
3. Abra e execute o notebook `analise-enem_final.ipynb` para visualizar os resultados, gráficos e extração de regras do modelo.
