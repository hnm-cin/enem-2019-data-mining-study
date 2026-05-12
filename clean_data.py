"""
Pipeline de Feature Engineering - ENEM 2019
============================================
Cada transformação é uma função pura e independente.
O orquestrador `build_features()` aplica o pipeline completo.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import PowerTransformer

# ---------------------------------------------------------------------------
# 0. CONSTANTES & MAPEAMENTOS
# ---------------------------------------------------------------------------

COLS_NECESSARIAS = [
    "NU_INSCRICAO", "TP_FAIXA_ETARIA", "TP_SEXO", "TP_ESTADO_CIVIL",
    "TP_COR_RACA", "TP_ST_CONCLUSAO", "TP_ANO_CONCLUIU", "TP_ESCOLA",
    "TP_PRESENCA_CN", "TP_PRESENCA_CH", "TP_PRESENCA_LC", "TP_PRESENCA_MT",
    "NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC", "NU_NOTA_MT",
    "TP_STATUS_REDACAO", "NU_NOTA_REDACAO",
    "Q001", "Q002", "Q003", "Q004", "Q005", "Q006", "Q007",
    "Q008", "Q009", "Q010", "Q011", "Q022", "Q024", "Q025",
    "MEDIA_TOTAL", "ACESSO_DIGITAL", "VULN_SOCIAL", "ATRASO_ESCOLAR",
    "SG_UF_PROVA",
]

"""
Classificação de Educação dos Genitores:

Grupo 1 - nunca estudou
Grupo 2 - fundamental muito incompleto
Grupo 3 - fundamental incompleto
Grupo 4 - fundamental completo
Grupo 5 - médio completo
Grupo 6 - superior completo
Grupo 7 - pós-graduação
Não sei

"""
EDU_MAP = {
    "A": 0, "B": 1, "C": 2, "D": 3,
    "E": 4, "F": 5, "G": 6, "H": None,
}

"""
Classificação de Ocupação dos Genitores:

Grupo 1 - baixa qualificação
Grupo 2 - baixa qualificação
Grupo 3 - média qualificação
Grupo 4 - média alta qualificação
Grupo 5 - alta qualificação
Não sei

"""
OCUP_MAP = {
    "A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": None,
}

MAP_QTD = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}

MAP_RENDA = {
    "A": 0,       "B": 499.00,   "C": 1247.50,  "D": 1746.50,
    "E": 2245.50, "F": 2744.50,  "G": 3493.00,  "H": 4491.00,
    "I": 5489.00, "J": 6487.00,  "K": 7485.00,  "L": 8483.00,
    "M": 9481.00, "N": 10978.00, "O": 13473.00, "P": 17465.00,
    "Q": 19960.01,
}

MAPA_REGIOES = {
    "AC": "Norte",
    "AP": "Norte",
    "AM": "Norte",
    "PA": "Norte",
    "RO": "Norte",
    "RR": "Norte",
    "TO": "Norte",
    "AL": "Nordeste",
    "BA": "Nordeste",
    "CE": "Nordeste",
    "MA": "Nordeste",
    "PB": "Nordeste",
    "PE": "Nordeste",
    "PI": "Nordeste",
    "RN": "Nordeste",
    "SE": "Nordeste",
    "DF": "Centro-Oeste",
    "GO": "Centro-Oeste",
    "MT": "Centro-Oeste",
    "MS": "Centro-Oeste",
    "ES": "Sudeste",    
    "MG": "Sudeste",    
    "RJ": "Sudeste", 
    "SP": "Sudeste",
    "PR": "Sul",
    "RS": "Sul",
    "SC": "Sul",
}

ALTO_DESEMPENHO_THRESHOLD = 672.78

OOF_FEATURES = [
    "YEO_RENDA_PER_CAPITA", "ESC_PRIVADA", "ESC_NAO_DECLARADO", "ESC_PUBLICA",
    "PAIS_ELITE_INTELECTUAL", "PAIS_ELITE_PROFISSIONAL",
    "LOG_RENDA_PER_CAPITA", "ACESSO_DIGITAL",
]

OOF_FEATURES_OCUPACAO = [
    "OCUPACAO_PAI_NIVEL", "OCUPACAO_MAE_NIVEL",
    "PAIS_OCUPACAO_MAX", "PAIS_ELITE_PROFISSIONAL",
]
 
OOF_FEATURES_EDUCACAO = [
    "ESCOLARIDADE_PAI_NIVEL", "ESCOLARIDADE_MAE_NIVEL",
    "PAIS_ESCOLARIDADE_MAX", "PAIS_ELITE_INTELECTUAL",
    "CAPITAL_CULTURAL_FAMILIAR",
]
 
OOF_FEATURES_CAPITAL_COMBINADO = [
    "PAIS_ESCOLARIDADE_MAX", "PAIS_OCUPACAO_MAX",
    "PAIS_ELITE_INTELECTUAL", "PAIS_ELITE_PROFISSIONAL",
    "CAPITAL_CULTURAL_FAMILIAR",
    "LOG_RENDA_PER_CAPITA", "YEO_RENDA_PER_CAPITA",
    "ALTA_RENDA_ESTRUTURA", "MORADIA_ALTO_PADRAO",
    "ESC_PRIVADA", "ACESSO_DIGITAL",
]

def _calcular_residuos_oof(
    df: pd.DataFrame,
    features: list[str],
    target_col: str = "MEDIA_TOTAL",
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.Series:
    """
    Função auxiliar interna: ajusta regressão linear OOF e devolve os resíduos.
 
    - NaN nas features: imputados pela mediana do fold de treino.
    - NaN no target (ex.: candidatos ausentes sem MEDIA_TOTAL calculada):
      excluídos do treino e da validação; resíduo retornado como NaN para
      essas linhas — nunca como zero, que seria um valor falso.
 
    Retorna uma Series alinhada ao índice original do df.
    """
    X_raw = df[features].copy()
    y     = df[target_col]
 
    # máscara das linhas com target válido
    mask_valido = y.notna()
    X_valido    = X_raw.loc[mask_valido]
    y_valido    = y.loc[mask_valido]
 
    kf        = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_preds = np.full(mask_valido.sum(), np.nan)
 
    for train_idx, val_idx in kf.split(X_valido):
        X_train = X_valido.iloc[train_idx].copy()
        X_val   = X_valido.iloc[val_idx].copy()
        y_train = y_valido.iloc[train_idx]
 
        # imputação pela mediana do fold de treino
        medians = X_train.median()
        X_train = X_train.fillna(medians)
        X_val   = X_val.fillna(medians)
 
        model = LinearRegression()
        model.fit(X_train, y_train)
        oof_preds[val_idx] = model.predict(X_val)
 
    # reconstrói a Series no índice original, NaN onde target era NaN
    residuos_validos = pd.Series(
        y_valido.values - oof_preds,
        index=y_valido.index,
    )
    return residuos_validos.reindex(df.index)   # NaN para linhas sem target

# ---------------------------------------------------------------------------
# 1. CARREGAMENTO
# ---------------------------------------------------------------------------

def load_data(path: str) -> pd.DataFrame:
    """Lê o CSV do ENEM com as colunas necessárias."""
    return pd.read_csv(
        path,
        usecols=COLS_NECESSARIAS,
        sep=";",
        encoding="latin-1",
    )

# ---------------------------------------------------------------------------
# 2. VARIÁVEIS EDUCACIONAIS
# ---------------------------------------------------------------------------

def add_status_educacional(df: pd.DataFrame) -> pd.DataFrame:
    """
    STATUS_EDUCACIONAL:
        0 - egresso recente  |  1 - egresso antigo
        2 - concluinte       |  3 - cursando
        4 - fora da escola
    """
    def _classify(row):
        if row["TP_ST_CONCLUSAO"] == 1:
            return 0 if row["TP_ANO_CONCLUIU"] in [1, 2] else 1 #se concluiu em 2019 ou 2018 é egresso recente, senão antigo
        mapping = {2: 2, 3: 3}
        return mapping.get(row["TP_ST_CONCLUSAO"], 4)

    df = df.copy()
    df["STATUS_EDUCACIONAL"] = df.apply(_classify, axis=1).astype("int8")
    return df

def add_atraso_escolar(df: pd.DataFrame) -> pd.DataFrame:
    """1 se TP_FAIXA_ETARIA >= 4 (≥ 19 anos) e ainda cursando/não concluiu."""
    df = df.copy()
    df["ATRASO_ESCOLAR"] = (
        (df["TP_FAIXA_ETARIA"] >= 4) & (df["TP_ST_CONCLUSAO"].isin([2, 3, 4]))
    ).astype("int8")
    return df

def add_tipo_escola(df: pd.DataFrame) -> pd.DataFrame:
    """Dummies de tipo de escola: pública, privada, não declarado."""
    df = df.copy()
    df["ESC_PUBLICA"]       = (df["TP_ESCOLA"] == 2).astype("int8")
    df["ESC_PRIVADA"]       = (df["TP_ESCOLA"] == 3).astype("int8")
    df["ESC_NAO_DECLARADO"] = (df["TP_ESCOLA"] == 1).astype("int8")
    return df

# ---------------------------------------------------------------------------
# 3. CAPITAL HUMANO DOS PAIS
# ---------------------------------------------------------------------------

def add_escolaridade_pais(df: pd.DataFrame) -> pd.DataFrame:
    """Níveis numéricos de escolaridade e ocupação dos pais + scores compostos."""
    df = df.copy()
    df["ESCOLARIDADE_PAI_NIVEL"] = df["Q001"].map(EDU_MAP)
    df["ESCOLARIDADE_MAE_NIVEL"] = df["Q002"].map(EDU_MAP)
    df["OCUPACAO_PAI_NIVEL"]     = df["Q003"].map(OCUP_MAP)
    df["OCUPACAO_MAE_NIVEL"]     = df["Q004"].map(OCUP_MAP)

    df["PAIS_ESCOLARIDADE_MAX"] = df[
        ["ESCOLARIDADE_PAI_NIVEL", "ESCOLARIDADE_MAE_NIVEL"]
    ].max(axis=1, skipna=True)

    df["PAIS_OCUPACAO_MAX"] = df[
        ["OCUPACAO_PAI_NIVEL", "OCUPACAO_MAE_NIVEL"]
    ].max(axis=1, skipna=True)

    return df

def add_info_desconhecida_pais(df: pd.DataFrame) -> pd.DataFrame:
    """Flag e score de quantidade de informações desconhecidas sobre os pais."""
    df = df.copy()
    ignorado = {
        "Q001": "H", "Q002": "H", "Q003": "F", "Q004": "F",
    }
    df["PAIS_INFO_DESCONHECIDA"] = (
        (df["Q001"] == "H") | (df["Q002"] == "H") |
        (df["Q003"] == "F") | (df["Q004"] == "F")
    ).astype("int8")

    df["PAIS_SCORE_INFO_DESCONHECIDA"] = sum(
        (df[col] == val).astype(int) for col, val in ignorado.items()
    )
    return df

def add_elite_pais(df: pd.DataFrame) -> pd.DataFrame:
    """
    PAIS_ELITE_PROFISSIONAL: ao menos um pai com ocupação nível 5.
    PAIS_ELITE_INTELECTUAL : ao menos um pai com pós-graduação (nível 6).
    """
    df = df.copy()
    df["PAIS_ELITE_PROFISSIONAL"] = (
        (df["OCUPACAO_PAI_NIVEL"] == 5) | (df["OCUPACAO_MAE_NIVEL"] == 5)
    ).astype("int8")

    df["PAIS_ELITE_INTELECTUAL"] = (
        (df["ESCOLARIDADE_PAI_NIVEL"] == 6) | (df["ESCOLARIDADE_MAE_NIVEL"] == 6)
    ).astype("int8")

    return df

def add_capital_cultural_familiar(df: pd.DataFrame) -> pd.DataFrame:
    """Score composto: máx. escolaridade + máx. ocupação dos pais."""
    df = df.copy()
    df["CAPITAL_CULTURAL_FAMILIAR"] = (
        df["PAIS_ESCOLARIDADE_MAX"] + df["PAIS_OCUPACAO_MAX"]
    )
    return df

# ---------------------------------------------------------------------------
# 4. BENS & CONSUMO
# ---------------------------------------------------------------------------

def add_bens_materiais(df: pd.DataFrame) -> pd.DataFrame:
    """Quantidade de carros, motos, computadores, celulares e score total."""
    df = df.copy()
    df["QTD_CARROS"]      = df["Q010"].map(MAP_QTD)
    df["QTD_MOTOS"]       = df["Q011"].map(MAP_QTD)
    df["QTD_COMPUTADORES"] = df["Q024"].map(MAP_QTD)
    df["QTD_CELULARES"]   = df["Q022"].map(MAP_QTD)

    df["BENS_SCORE"] = (
        df["QTD_CARROS"] + df["QTD_MOTOS"] +
        df["QTD_COMPUTADORES"] + df["QTD_CELULARES"]
    )
    return df

# ---------------------------------------------------------------------------
# 5. RENDA & MORADIA
# ---------------------------------------------------------------------------

def add_renda(df: pd.DataFrame) -> pd.DataFrame:
    """
    RENDA_ESTIMADA              - ponto médio da faixa declarada.
    RENDA_FAMILIAR_PER_CAPITA   - renda / nº de moradores.
    LOG_RENDA_PER_CAPITA        - transformação log1p.
    YEO_RENDA_PER_CAPITA        - transformação Yeo-Johnson.
    """
    df = df.copy()
    df["RENDA_ESTIMADA"] = df["Q006"].map(MAP_RENDA)
    df["RENDA_FAMILIAR_PER_CAPITA"] = df["RENDA_ESTIMADA"] / df["Q005"]

    df["LOG_RENDA_PER_CAPITA"] = np.log1p(df["RENDA_FAMILIAR_PER_CAPITA"])

    pt = PowerTransformer(method="yeo-johnson")
    df["YEO_RENDA_PER_CAPITA"] = pt.fit_transform(
        df[["RENDA_FAMILIAR_PER_CAPITA"]]
    )
    return df

def add_moradia(df: pd.DataFrame) -> pd.DataFrame:
    """MORADIA_ALTO_PADRAO: 1 se ≥ 3 banheiros e ≥ 3 quartos."""
    df = df.copy()
    map_comodos = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
    banheiros = df["Q008"].map(map_comodos)
    quartos   = df["Q009"].map(map_comodos)
    df["MORADIA_ALTO_PADRAO"] = ((banheiros >= 3) & (quartos >= 3)).astype("int8")
    return df

def add_alta_renda_estrutura(df: pd.DataFrame) -> pd.DataFrame:
    """
    ALTA_RENDA_ESTRUTURA: conjunção de alta renda declarada,
    presença de empregada doméstica e moradia de alto padrão.
    """
    df = df.copy()
    df["ALTA_RENDA_ESTRUTURA"] = (
        (df["Q006"] >= "L") & # A partir de R$ 7.984,01 (8 salários de 2019)
        (df["Q007"].isin(["B", "C", "D", "E"])) & # 1 ou mais empregados
        (df["MORADIA_ALTO_PADRAO"] == 1) # 3 ou mais banheiros e 3 ou mais quartos
    ).astype("int8")
    return df

# ---------------------------------------------------------------------------
# 6. DESEMPENHO ACADÊMICO
# ---------------------------------------------------------------------------

def add_alto_desempenho(
    df: pd.DataFrame,
    threshold: float = ALTO_DESEMPENHO_THRESHOLD,
) -> pd.DataFrame:
    """ALTO_DESEMPENHO: 1 se MEDIA_TOTAL >= threshold (top ~5%)."""
    df = df.copy()
    df["ALTO_DESEMPENHO"] = (df["MEDIA_TOTAL"] >= threshold).astype("int8")
    return df

def add_desequilibrio_notas(df: pd.DataFrame) -> pd.DataFrame:
    """
    DESEQUILIBRIO_NOTAS_OBJETIVAS: CV das 4 provas objetivas.
    Menor valor → perfil mais generalista.
    """
    df = df.copy()
    provas = ["NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC", "NU_NOTA_MT"]
    df["DESEQUILIBRIO_NOTAS_OBJETIVAS"] = (
        df[provas].std(axis=1) / df[provas].mean(axis=1)
    )
    return df

# ---------------------------------------------------------------------------
# 7. GEOGRAFIA
# ---------------------------------------------------------------------------

def add_regiao(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mapeia SG_UF_PROVA para região e cria dummies.
    Também cria DESVANTAGEM_REGIONAL (Norte ou Nordeste).
    """
    df = df.copy()
    df["REGIAO"] = df["SG_UF_PROVA"].map(MAPA_REGIOES)
    df = pd.get_dummies(df, columns=["REGIAO"], drop_first=False, dtype="int8")

    nordeste = df.get("REGIAO_Nordeste", pd.Series(0, index=df.index))
    norte    = df.get("REGIAO_Norte",    pd.Series(0, index=df.index))
    df["DESVANTAGEM_REGIONAL"] = ((nordeste == 1) | (norte == 1)).astype("int8")
    return df

# ---------------------------------------------------------------------------
# 8. ÍNDICES COMPOSTOS
# ---------------------------------------------------------------------------

def add_indice_vantagem_socioeconomica(df: pd.DataFrame) -> pd.DataFrame:
    """
    INDICE_VANTAGEM_SOCIOECONOMICA: soma binária de 6 vantagens estruturais
    (alta renda, elite intelectual, elite profissional, acesso digital,
    escola privada, moradia de alto padrão).
    """
    df = df.copy()
    df["INDICE_VANTAGEM_SOCIOECONOMICA"] = (
        (df["ALTA_RENDA_ESTRUTURA"]  == 1).astype(int) +
        (df["PAIS_ELITE_INTELECTUAL"]  == 1).astype(int) +
        (df["PAIS_ELITE_PROFISSIONAL"] == 1).astype(int) +
        (df["ACESSO_DIGITAL"]          == 1).astype(int) +
        (df["ESC_PRIVADA"]             == 1).astype(int) +
        (df["MORADIA_ALTO_PADRAO"]     == 1).astype(int)
    )
    return df

def add_resiliencia_social(df: pd.DataFrame) -> pd.DataFrame:
    """
    RESILIENCIA_SOCIAL: aluno de escola pública, socialmente vulnerável,
    sem moradia de alto padrão, sem pais de elite e em região desfavorecida.
    """
    df = df.copy()
    df["RESILIENCIA_SOCIAL"] = (
        (df["ESC_PUBLICA"]           == 1) &
        (df["VULN_SOCIAL"]           == 1) &
        (df["MORADIA_ALTO_PADRAO"]   == 0) &
        (df["PAIS_ELITE_INTELECTUAL"]  == 0) &
        (df["PAIS_ELITE_PROFISSIONAL"] == 0) &
        (df["DESVANTAGEM_REGIONAL"]  == 1)
    ).astype("int8")
    return df

# ---------------------------------------------------------------------------
# 9. SUBDESEMPENHO RICO (OOF)
# ---------------------------------------------------------------------------

def add_subdesempenho_rico(
    df: pd.DataFrame,
    target_col: str = "MEDIA_TOTAL",
    n_splits: int = 5,
    threshold: float = 1.5,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """
    SUBDESEMPENHO_RICO: identifica alunos de alta vantagem socioeconômica
    cujo desempenho real ficou > `threshold` desvios-padrão abaixo do
    esperado pelo modelo OOF (sem data leakage).
    """
    df = df.copy()
    features = features or OOF_FEATURES

    residuos = _calcular_residuos_oof(df, features, target_col, n_splits)
    std = residuos.std()

    is_rich = (
        (
            (df["ESC_PRIVADA"]       == 1) |
            (df["ESC_NAO_DECLARADO"] == 1) |
            (df["ESC_PUBLICA"]       == 1)
        ) &
        (df["ALTA_RENDA_ESTRUTURA"] == 1) &
        (
            (df["PAIS_ELITE_INTELECTUAL"]  == 1) |
            (df["PAIS_ELITE_PROFISSIONAL"] == 1)
        )
    )

    df["SUBDESEMPENHO_RICO"] = (is_rich & (residuos < -threshold * std)).astype("int8")
    return df

# ---------------------------------------------------------------------------
# 10. RESIDUAIS OOF: PARADOXO & CONVERGÊNCIA INTERGERACIONAL
# ---------------------------------------------------------------------------
#
# Estratégia sem leakage
# ──────────────────────
# Em vez de cruzar com ALTO_DESEMPENHO (derivado do target), modelamos o
# desempenho esperado dado o capital dos pais via regressão OOF e usamos
# o RESÍDUO como sinal de paradoxo ou convergência.
#
#   Resíduo > +t*σ  → filho SUPERA o esperado dado o capital dos pais
#   Resíduo < -t*σ  → filho FICA ABAIXO do esperado dado o capital dos pais
#
# Isso é matematicamente equivalente à pergunta original, mas o sinal vem
# do erro de predição, nunca do target diretamente.
#
# Features usadas como preditores do capital dos pais (nunca o target):
 
def add_residual_capital_ocupacao(
    df: pd.DataFrame,
    target_col: str = "MEDIA_TOTAL",
    n_splits: int = 5,
    threshold: float = 1.0,
) -> pd.DataFrame:
    """
    Modela o desempenho esperado SOMENTE pelo capital ocupacional dos pais (OOF).
 
    Colunas geradas:
        RESIDUAL_OCUPACAO          — resíduo contínuo (z-score dos resíduos).
                                     Positivo = supera o que a ocupação dos pais preveria.
                                     Negativo = fica abaixo do esperado.
        PARADOXO_OCUPACAO          — 1 se pais de elite profissional E filho < -t*σ.
        CONVERGENCIA_OCUPACAO      — 1 se pais de elite profissional E filho > +t*σ.
 
    Sem leakage: o modelo usa apenas variáveis dos pais, nunca o target diretamente.
    """
    df = df.copy()
    residuos = _calcular_residuos_oof(df, OOF_FEATURES_OCUPACAO, target_col, n_splits)
    std = residuos.std()
 
    df["RESIDUAL_OCUPACAO"] = (residuos / std).round(4)   # z-score
 
    elite_prof = df["PAIS_ELITE_PROFISSIONAL"] == 1
    df["PARADOXO_OCUPACAO"]    = (elite_prof & (residuos < -threshold * std)).astype("int8")
    df["CONVERGENCIA_OCUPACAO"] = (elite_prof & (residuos >  threshold * std)).astype("int8")
 
    return df
 
def add_residual_capital_educacao(
    df: pd.DataFrame,
    target_col: str = "MEDIA_TOTAL",
    n_splits: int = 5,
    threshold: float = 1.0,
) -> pd.DataFrame:
    """
    Modela o desempenho esperado SOMENTE pelo capital educacional dos pais (OOF).

    Colunas geradas:
        RESIDUAL_EDUCACAO          — resíduo contínuo (z-score dos resíduos).
        PARADOXO_EDUCACAO          — 1 se pais elite intelectual E filho < -t*σ.
        CONVERGENCIA_EDUCACAO      — 1 se pais elite intelectual E filho > +t*σ.
    """
    df = df.copy()
    residuos = _calcular_residuos_oof(df, OOF_FEATURES_EDUCACAO, target_col, n_splits)
    std = residuos.std()

    df["RESIDUAL_EDUCACAO"] = (residuos / std).round(4)

    elite_edu = df["PAIS_ELITE_INTELECTUAL"] == 1
    df["PARADOXO_EDUCACAO"]    = (elite_edu & (residuos < -threshold * std)).astype("int8")
    df["CONVERGENCIA_EDUCACAO"] = (elite_edu & (residuos >  threshold * std)).astype("int8")

    return df

def add_gap_intergeracional(
    df: pd.DataFrame,
    target_col: str = "MEDIA_TOTAL",
    n_splits: int = 5,
) -> pd.DataFrame:
    """
    GAP_INTERGERACIONAL_SCORE: resíduo OOF do modelo que usa capital
    combinado dos pais (educação + ocupação + renda + escola) como preditores.

    Interpreta o quanto o filho supera (positivo) ou fica abaixo (negativo)
    do desempenho esperado dado TODO o capital familiar — sem tocar no target.

    CAPITAL_FAMILIAR_NORM: capital educacional dos pais normalizado 0–1.
        Feature auxiliar que o modelo pode usar diretamente.
    """
    df = df.copy()

    # Feature auxiliar limpa: capital educacional dos pais (sem target)
    df["CAPITAL_FAMILIAR_NORM"] = (df["PAIS_ESCOLARIDADE_MAX"].fillna(0) / 6.0).round(4)

    residuos = _calcular_residuos_oof(
        df, OOF_FEATURES_CAPITAL_COMBINADO, target_col, n_splits
    )
    std = residuos.std()
    df["GAP_INTERGERACIONAL_SCORE"] = (residuos / std).round(4)

    return df
 
 
# ---------------------------------------------------------------------------
# 10b. PERFIS DE CAPITAL: RENDA vs. CAPITAL CULTURAL
# ---------------------------------------------------------------------------
 
def add_perfis_capital(df: pd.DataFrame) -> pd.DataFrame:
    """
    Quatro combinações da diagonal renda × educação dos pais.
    Todas as colunas usam apenas preditores — sem leakage.
 
    NOVO_RICO            : alta renda + pais SEM pós-graduação.
    INTELECTUAL_POBRE    : pais COM pós-graduação + SEM alta renda.
    ELITE_CONSOLIDADA    : alta renda + pais COM pós-graduação.
    DUPLA_DESVANTAGEM_CAPITAL: SEM alta renda + pais SEM pós-graduação.
    """
    df = df.copy()
    alta_renda = df["ALTA_RENDA_ESTRUTURA"] == 1
    elite_edu  = df["PAIS_ELITE_INTELECTUAL"] == 1
 
    df["NOVO_RICO"]                  = ( alta_renda & ~elite_edu).astype("int8")
    df["INTELECTUAL_POBRE"]          = (~alta_renda &  elite_edu).astype("int8")
    df["ELITE_CONSOLIDADA"]          = ( alta_renda &  elite_edu).astype("int8")
    df["DUPLA_DESVANTAGEM_CAPITAL"]  = (~alta_renda & ~elite_edu).astype("int8")
 
    return df
 
 
# ---------------------------------------------------------------------------
# 10c. PERFIS ESCOLA × CAPITAL FAMILIAR
# ---------------------------------------------------------------------------
 
def add_perfis_escola_capital(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cruza tipo de escola com capital cultural familiar.
    Apenas preditores — sem leakage.
 
    ESCOLA_PUBLICA_CAPITAL_ALTO : escola pública + pais com escolaridade ≥ nível 4.
    ESCOLA_PRIVADA_CAPITAL_BAIXO: escola privada + pais com escolaridade < nível 3.
    """
    df = df.copy()
    capital_alto  = df["PAIS_ESCOLARIDADE_MAX"].fillna(0) >= 4
    capital_baixo = df["PAIS_ESCOLARIDADE_MAX"].fillna(0) < 3
 
    df["ESCOLA_PUBLICA_CAPITAL_ALTO"]  = ((df["ESC_PUBLICA"] == 1) & capital_alto).astype("int8")
    df["ESCOLA_PRIVADA_CAPITAL_BAIXO"] = ((df["ESC_PRIVADA"] == 1) & capital_baixo).astype("int8")
 
    return df
 
 
# ---------------------------------------------------------------------------
# 10d. PERFIL COGNITIVO: EQUILÍBRIO DAS NOTAS
# ---------------------------------------------------------------------------
 
def add_perfil_cognitivo(df: pd.DataFrame) -> pd.DataFrame:
    """
    Classifica o candidato pelo grau de equilíbrio entre as provas objetivas.
    Usa APENAS DESEQUILIBRIO_NOTAS_OBJETIVAS (CV das notas) — sem target.

    PERFIL_COGNITIVO_CV: variável ordinal 0–2 (Int8 nullable).
        0 → generalista  (CV ≤ Q33)
        1 → intermediário (Q33 < CV ≤ Q66)
        2 → especialista  (CV > Q66)
        NA → candidato sem CV calculado (ausente em alguma prova)
    """
    df = df.copy()
    cv = df["DESEQUILIBRIO_NOTAS_OBJETIVAS"]
    q33, q66 = cv.quantile(0.33), cv.quantile(0.66)

    df["PERFIL_COGNITIVO_CV"] = (
        pd.cut(cv, bins=[-np.inf, q33, q66, np.inf], labels=[0, 1, 2])
        .cat.codes
        .replace(-1, pd.NA)
        .astype("Int8")   # maiúsculo: nullable, suporta inteiro + NaN
    )

    return df
 
# ---------------------------------------------------------------------------
# 10e. DESVANTAGEM EMPILHADA (versão granular)
# ---------------------------------------------------------------------------
 
def add_desvantagem_empilhada(df: pd.DataFrame) -> pd.DataFrame:
    """
    SCORE_DESVANTAGEM_EMPILHADA: soma de até 5 condições desfavoráveis.
    Apenas preditores — sem leakage.
 
        +1  escola pública | escola não informado
        +1  vulnerabilidade social (VULN_SOCIAL)
        +1  região desfavorecida (Norte ou Nordeste)
        +1  pais sem escolaridade superior (nível < 4)
        +1  renda per capita abaixo da mediana da amostra
 
    DESVANTAGEM_MAXIMA: flag binária — todas as 5 condições simultaneamente.
    """
    df = df.copy()
    mediana_renda      = df["RENDA_FAMILIAR_PER_CAPITA"].median()
    pais_sem_superior  = df["PAIS_ESCOLARIDADE_MAX"].fillna(0) < 4
 
    df["SCORE_DESVANTAGEM_EMPILHADA"] = (
        ((df["ESC_PUBLICA"] == 1) | (df["ESC_NAO_DECLARADO"] == 1)).astype(int) +
        (df["VULN_SOCIAL"] == 1).astype(int) +
        (df["DESVANTAGEM_REGIONAL"] == 1).astype(int) +
        pais_sem_superior.astype(int) +
        (df["RENDA_FAMILIAR_PER_CAPITA"] < mediana_renda).astype(int)
    ).astype("int8")
 
    df["DESVANTAGEM_MAXIMA"] = (df["SCORE_DESVANTAGEM_EMPILHADA"] == 5).astype("int8")
 
    return df

# ---------------------------------------------------------------------------
# 11. PIPELINE ORQUESTRADOR
# ---------------------------------------------------------------------------

# Ordem importa: cada estágio pode depender de colunas criadas no anterior.
PIPELINE: list[callable] = [
    # base
    add_status_educacional,
    add_atraso_escolar,
    add_tipo_escola,
    # capital humano dos pais
    add_escolaridade_pais,
    add_info_desconhecida_pais,
    add_elite_pais,
    add_capital_cultural_familiar,
    # bens & renda
    add_bens_materiais,
    add_renda,
    add_moradia,
    add_alta_renda_estrutura,
    # desempenho
    add_alto_desempenho,
    add_desequilibrio_notas,
    # geografia
    add_regiao,
    # índices compostos base
    add_indice_vantagem_socioeconomica,
    add_resiliencia_social,
    # paradoxos & convergências via resíduos OOF (sem leakage)
    add_residual_capital_ocupacao,
    add_residual_capital_educacao,
    add_gap_intergeracional,
    # perfis de capital (apenas preditores)
    add_perfis_capital,
    add_perfis_escola_capital,
    # perfil cognitivo (apenas CV das notas, sem target)
    add_perfil_cognitivo,
    # desvantagem granular
    add_desvantagem_empilhada,
    # OOF: deve ser o último — depende de YEO/LOG_RENDA, ESC_*, PAIS_ELITE_*
    add_subdesempenho_rico,
]

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica o pipeline completo de feature engineering ao DataFrame de entrada.

    Uso:
        df_raw = load_data("enem_2019_filtrado_presentes.csv")
        df_feat = build_features(df_raw)
        df_feat.to_csv("enem_2019_filtrado_reduzido2.csv", index=False)
    """
    for step in PIPELINE:
        df = step(df)
    return df

# ---------------------------------------------------------------------------
# 12. PONTO DE ENTRADA
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    INPUT_PATH  = "enem_2019_filtrado_presentes.csv"
    OUTPUT_PATH = "enem_2019_filtrado_reduzido2.csv"

    print(f"[1/3] Carregando dados de '{INPUT_PATH}'...")
    df_raw = load_data(INPUT_PATH)

    print(f"[2/3] Aplicando pipeline de feature engineering ({len(PIPELINE)} etapas)...")
    df_feat = build_features(df_raw)

    print(f"[3/3] Salvando resultado em '{OUTPUT_PATH}'...")
    df_feat.to_csv(OUTPUT_PATH, index=False)

    print(f"Concluído. Shape final: {df_feat.shape}")