# ENEM 2019 Data Mining - KNIME Native Workflow

Este pacote usa apenas nos nativos do KNIME. Ele nao chama scripts Python.

## Entrada

O workflow le:

```text
/home/mjagf/dev/git-reps/cin/in1144 _mineracao/enem-2019-data-mining-study/enem_2019_filtrado_reduzido_final.csv
```

## Fluxo

- `CSV Reader`: importa o CSV consolidado.
- `Rule Engine`: cria flags/grupos de KPI.
- `GroupBy`: calcula medias e contagens por grupo.
- `Column Filter`: seleciona variaveis do modelo.
- `Partitioning`: separa treino/teste.
- `Decision Tree Learner`: treina a arvore no KNIME.
- `Decision Tree View`: abre a arvore navegavel dentro do KNIME.
- `Logistic Regression Learner`: treina a regressao logistica no KNIME.
- `Logistic Regression Predictor`: gera a classe prevista pela regressao.
- Segundo `Decision Tree Learner/View`: cria e abre a arvore substituta da regressao logistica.

## Limitacao objetiva

Este workflow nativo parte do CSV consolidado `enem_2019_filtrado_reduzido_final.csv`.
A limpeza pesada da base bruta e o feature engineering completo ainda estao
materializados nesse CSV de entrada. Os KPIs e as arvores navegaveis sao executados
com nos KNIME nativos.
