"""Classificação de tipos de processo do TCU por stacking."""

import argparse
import json
import re
import sqlite3
import warnings
from contextlib import closing
from datetime import datetime
from functools import cache, partial
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline

SEMENTE = 42
N_PARTICOES = 3
MAX_ITER_MLP = 30
ROTULOS_MODELOS = {
    "mlp": "MLP (baseline)",
    "naive_bayes": "Complement Naive Bayes (baseline)",
    "regressao_caracteres": "Regressão logística de caracteres (baseline)",
    "stacking": "Stacking (nossa abordagem)",
}
ROTULOS_METRICAS = {
    "acuracia": "Acurácia",
    "precisao_macro": "Precisão macro",
    "recall_macro": "Recall macro",
    "f1_macro": "F1 macro",
    "roc_auc_macro_ovr": "ROC AUC macro (OvR)",
}
CORES_MODELOS = {
    "mlp": "#64748b",
    "naive_bayes": "#9a5b19",
    "regressao_caracteres": "#7249a0",
    "stacking": "#00796b",
}

PADROES = {
    r"\btomadas?\s+de\s+contas\b": "tomada de contas",
    r"\batos de concessão\b": "atos de concessão",
    r"\brecurso de revisão\b": "recurso de revisão",
    r"\bsolicitação do congresso nacional\b": "solicitação do congresso nacional",
    r"\bindisponibilidade de bens\b": "indisponibilidade de bens",
    r"\bprocessos? administrativos?\b": "processo administrativo",
    r"\brecursos?\s+de\s+reconsidera[cç][aã]o\b": "recurso de reconsideração",
    r"\bembargos?\s+de\s+[\w\s]*?declara[cç][aã]o\b": "embargos de declaração",
    r"\bauditoria\b": "auditoria",
    r"\bpresta[cç][aã]o\s+de\s+[\w\s]*?contas\b": "prestação de contas",
    r"\bpedidos?\s+de\s+[\w\s]*?reexame\b": "pedido de reexame",
    r"\bpens[aã]o\b": "pensão",
    r"\brepresenta[cç][aã]o\b": "representação",
    r"\baposentadoria\b": "aposentadoria",
    r"\batos de admissão\b": "atos de admissão",
    r"\bdenúncia\b": "denúncia",
}
PADROES_COMPILADOS = [(re.compile(p), classe) for p, classe in PADROES.items()]


def normalizar_tipo(tipo):
    tipo = " ".join(tipo.lower().split())
    tipo = re.sub(r"^[ivxlcdm]+\s*-\s*", "", tipo)
    tipo = re.sub(r"^assunto:\s*", "", tipo)
    tipo = re.sub(r"\s+\(.*\)\s*$", "", tipo).strip(" .,;:")
    if tipo == "sigiloso":
        return ""
    for padrao, classe in PADROES_COMPILADOS:
        if padrao.search(tipo):
            return classe
    return tipo


def localizar_banco():
    import kagglehub

    pasta = Path(kagglehub.dataset_download("ferraz/acordaos-tcu"))
    bancos = sorted(
        p for p in pasta.rglob("*")
        if p.is_file() and p.suffix.lower() in {".db", ".sqlite", ".sqlite3"}
    )
    if len(bancos) != 1:
        raise ValueError("Esperava um banco SQLite no download. Use --banco com o arquivo correto.")
    return bancos[0]


def carregar_dados(banco, top_classes):
    with closing(sqlite3.connect(f"{banco.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        dados = pd.read_sql_query("SELECT tipo_processo, voto FROM acordaos", conn)

    total = len(dados)
    dados = dados.dropna().astype(str)
    dados["tipo_processo"] = dados["tipo_processo"].map(normalizar_tipo)
    dados["voto"] = dados["voto"].str.split().str.join(" ")
    dados = dados[dados["tipo_processo"].ne("") & dados["voto"].ne("")].copy()
    validos = len(dados)

    # Um mesmo voto normalizado deve aparecer no máximo uma vez no experimento.
    dados["chave_voto"] = dados["voto"].str.casefold()
    rotulos_por_voto = dados.groupby("chave_voto")["tipo_processo"].transform("nunique")
    dados = dados[rotulos_por_voto.eq(1)].drop_duplicates("chave_voto")
    unicos = len(dados)
    frequencias = dados.groupby("tipo_processo").size().sort_values(
        ascending=False, kind="stable"
    )
    classes = frequencias[frequencias >= 10].head(top_classes).index
    if len(classes) < 2:
        raise ValueError("São necessárias duas classes com pelo menos 10 votos únicos cada.")
    dados = dados[dados["tipo_processo"].isin(classes)].drop(columns="chave_voto")

    print(f"  Linhas originais: {total}. Válidas: {validos}. Únicas sem conflitos: {unicos}.",
          flush=True)
    print(f"  Recorte final: {len(dados)} votos em {len(classes)} classes.", flush=True)
    return dados


# Palavras que o ml.ipynb acrescenta às stopwords do NLTK em português.
STOPWORDS_EXTRAS_NOTEBOOK = [
    "art", "tcu", "conselheiro", "acórdão", "tribunal", "contas", "união", "ministro",
    "relator", "representante", "ministério", "público", "secretaria", "processo",
    "senhor", "senhora", "voto", "seguinte",
]
ESPECIALISTAS = ("mlp", "naive_bayes", "regressao_caracteres")
# "ajustada" é a melhor configuração encontrada pelo busca_tfidf.py na validação.
VETORIZACOES = {
    "ajustada": {
        "mlp": {"max_features": 1000, "sublinear_tf": True},
        "naive_bayes": {"ngram_range": (1, 2), "max_features": 50_000, "min_df": 5,
                        "sublinear_tf": True, "stop_words": "nltk_notebook"},
        "regressao_caracteres": {"analyzer": "char_wb", "ngram_range": (3, 5),
                                 "max_features": 20_000, "sublinear_tf": True},
    },
    "original": {
        "mlp": {"max_features": 1000},
        "naive_bayes": {"ngram_range": (1, 2), "max_features": 20_000},
        "regressao_caracteres": {"analyzer": "char_wb", "ngram_range": (3, 5),
                                 "max_features": 20_000},
    },
}


@cache
def carregar_stopwords(nome):
    """Devolve a lista de stopwords pelo nome: None, "nltk" ou "nltk_notebook"."""
    if nome is None:
        return None
    import nltk

    try:
        base = nltk.corpus.stopwords.words("portuguese")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        base = nltk.corpus.stopwords.words("portuguese")
    extras = STOPWORDS_EXTRAS_NOTEBOOK if nome == "nltk_notebook" else []
    return sorted(set(base) | set(extras))


def opcoes_vetorizacao(vetorizacao, especialista):
    opcoes = dict(VETORIZACOES[vetorizacao][especialista])
    opcoes["stop_words"] = carregar_stopwords(opcoes.get("stop_words"))
    return opcoes


def criar_especialista(especialista, vetorizacao):
    vetorizador = TfidfVectorizer(dtype=np.float32, **opcoes_vetorizacao(vetorizacao, especialista))
    if especialista == "mlp":
        classificador = MLPClassifier(hidden_layer_sizes=(128,), max_iter=MAX_ITER_MLP,
                                      random_state=SEMENTE)
    elif especialista == "naive_bayes":
        classificador = ComplementNB()
    else:
        classificador = LogisticRegression(max_iter=500, random_state=SEMENTE)
    return make_pipeline(vetorizador, classificador)


def criar_ensemble(baselines, criar_final=None):
    return StackingClassifier(
        estimators=[(nome, criar()) for nome, criar in baselines.items()],
        final_estimator=(criar_final() if criar_final else
                         LogisticRegression(max_iter=500, random_state=SEMENTE)),
        stack_method="predict_proba",
        cv=StratifiedKFold(n_splits=N_PARTICOES, shuffle=True, random_state=SEMENTE),
    )


def configurar_cpu(vetorizacao):
    baselines = {e: partial(criar_especialista, e, vetorizacao) for e in ESPECIALISTAS}
    return {**baselines, "stacking": partial(criar_ensemble, baselines)}, "CPU"


def configurar_gpu(vetorizacao):
    from modelos_gpu import ClassificadorGPU, verificar_gpu

    nome_gpu = verificar_gpu()
    algoritmos = {"mlp": "mlp", "naive_bayes": "naive_bayes",
                  "regressao_caracteres": "logistica"}
    baselines = {
        e: partial(ClassificadorGPU, algoritmos[e], opcoes_vetorizacao(vetorizacao, e),
                   **({"max_iter": MAX_ITER_MLP} if e == "mlp" else {}), random_state=SEMENTE)
        for e in ESPECIALISTAS
    }
    ensemble = partial(criar_ensemble, baselines, partial(ClassificadorGPU, "logistica"))
    return {**baselines, "stacking": ensemble}, nome_gpu


def avaliar(modelo, treino, teste, nome, saida):
    inicio = perf_counter()
    with warnings.catch_warnings(record=True) as avisos:
        warnings.filterwarnings(
            "always",
            message=r"Stochastic Optimizer: Maximum iterations.*",
            category=ConvergenceWarning,
            module=r"sklearn\.neural_network\._multilayer_perceptron",
        )
        modelo.fit(treino["voto"], treino["tipo_processo"])

    ajustes_no_limite = 0
    for aviso in avisos:
        if (issubclass(aviso.category, ConvergenceWarning)
                and Path(aviso.filename).name == "_multilayer_perceptron.py"
                and str(aviso.message).startswith("Stochastic Optimizer: Maximum iterations")):
            ajustes_no_limite += 1
        else:
            warnings.showwarning(aviso.message, aviso.category, aviso.filename, aviso.lineno)

    print(f"  Treino concluído em {perf_counter() - inicio:.1f} s.", flush=True)
    if ajustes_no_limite:
        total_ajustes = N_PARTICOES + 1 if nome == "stacking" else 1
        print(
            f"  Convergência da MLP: {ajustes_no_limite} de {total_ajustes} "
            f"ajuste(s) atingiram o limite de {MAX_ITER_MLP} iterações.",
            flush=True,
        )
    print(f"  Avaliando {len(teste)} votos de teste e gerando a matriz de confusão...",
          flush=True)
    real = teste["tipo_processo"]
    probabilidades = modelo.predict_proba(teste["voto"])
    classes = modelo.classes_
    previsto = classes[probabilidades.argmax(axis=1)]
    relatorio = classification_report(
        real, previsto, labels=classes, output_dict=True, zero_division=0
    )
    assert isinstance(relatorio, dict)
    pd.DataFrame(relatorio).T.to_csv(saida / f"classes_{nome}.csv")

    figura, eixo = plt.subplots(figsize=(10, 8), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(
        real, previsto, labels=classes, xticks_rotation=45, ax=eixo, colorbar=False
    )
    eixo.set(title=f"Matriz de confusão — {ROTULOS_MODELOS[nome]}",
             xlabel="Previsto", ylabel="Real")
    figura.savefig(saida / f"confusao_{nome}.png", dpi=150)
    plt.close(figura)

    # Cada coluna é avaliada como um problema binário um-contra-os-demais.
    auc_macro = np.mean([
        float(roc_auc_score(real.eq(classe), probabilidades[:, i]))
        for i, classe in enumerate(classes)
    ])
    falsos_positivos = np.linspace(0, 1, 1001)
    curvas = []
    for i, classe in enumerate(classes):
        fpr, tpr, _ = roc_curve(real.eq(classe), probabilidades[:, i])
        curvas.append(np.interp(falsos_positivos, fpr, tpr))

    macro = relatorio["macro avg"]
    metricas = {
        "acuracia": accuracy_score(real, previsto),
        "precisao_macro": macro["precision"],
        "recall_macro": macro["recall"],
        "f1_macro": macro["f1-score"],
        "roc_auc_macro_ovr": auc_macro,
    }
    return metricas, (falsos_positivos, np.mean(curvas, axis=0))


def plotar_metricas(tabela, saida):
    comparacao = tabela.loc[list(ROTULOS_MODELOS), list(ROTULOS_METRICAS)].T.mul(100)
    comparacao = comparacao.rename(index=ROTULOS_METRICAS, columns=ROTULOS_MODELOS)
    eixo = comparacao.plot.bar(figsize=(14, 6), rot=0, color=list(CORES_MODELOS.values()))
    eixo.set(title="Comparação no conjunto de teste", ylabel="Pontuação (%)", ylim=(0, 110))
    for barras in eixo.containers:
        eixo.bar_label(barras, fmt="%.2f", padding=3)
    eixo.legend(loc="lower center", ncols=2, bbox_to_anchor=(0.5, -0.23))
    eixo.figure.savefig(saida / "metricas_comparativas.png", dpi=150, bbox_inches="tight")
    plt.close(eixo.figure)

    baselines = list(ESPECIALISTAS)
    diferencas = tabela.loc[[f"diferenca_stacking_{nome}" for nome in baselines]].T.mul(100)
    diferencas.columns = [ROTULOS_MODELOS[nome] for nome in baselines]
    diferencas = diferencas.rename(index=ROTULOS_METRICAS).iloc[::-1]
    eixo = diferencas.plot.barh(figsize=(12, 7), color=[CORES_MODELOS[n] for n in baselines])
    eixo.axvline(0, color="#333333", linewidth=0.8)
    for barras in eixo.containers:
        eixo.bar_label(barras, fmt="%+.2f", padding=4)
    minimo = diferencas.min().min()
    maximo = diferencas.max().max()
    margem = max(max(abs(minimo), abs(maximo)) * 0.25, 0.2)
    eixo.set(
        title=f'{ROTULOS_MODELOS["stacking"]} menos cada baseline',
        xlabel="Diferença em pontos percentuais",
        xlim=(min(0, minimo) - margem, max(0, maximo) + margem),
    )
    eixo.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14))
    eixo.figure.savefig(saida / "diferencas_metricas.png", dpi=150, bbox_inches="tight")
    plt.close(eixo.figure)


def plotar_curvas_roc(curvas, tabela, saida):
    figura, eixo = plt.subplots(figsize=(7, 6), layout="constrained")
    for nome, (fpr, tpr) in curvas.items():
        auc = tabela.loc[nome, "roc_auc_macro_ovr"]
        eixo.plot(fpr, tpr, color=CORES_MODELOS[nome], linestyle="--" if nome == "mlp" else "-",
                  label=f"{ROTULOS_MODELOS[nome]} · AUC {auc:.4f}")
    eixo.plot([0, 1], [0, 1], color="#333333", linestyle=":", label="Referência aleatória")
    eixo.set(title="Curvas ROC macro (um-contra-os-demais)",
             xlabel="Taxa de falsos positivos", ylabel="Taxa de verdadeiros positivos",
             xlim=(0, 1), ylim=(0, 1.02))
    eixo.legend(loc="lower right")
    figura.savefig(saida / "curvas_roc_macro.png", dpi=150)
    plt.close(figura)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banco", type=Path, help="SQLite local. Se omitido, baixa via KaggleHub.")
    parser.add_argument("--top-classes", type=int, default=10)
    parser.add_argument("--dispositivo", choices=("gpu", "cpu"), default="gpu",
                        help="Dispositivo de treinamento (padrão: gpu).")
    parser.add_argument(
        "--vetorizacao", choices=tuple(VETORIZACOES), default="ajustada",
        help="Configuração do TF-IDF dos especialistas: a ajustada pelo busca_tfidf.py "
             "(padrão) ou a original do trabalho.",
    )
    parser.add_argument(
        "--saida", type=Path,
        help="Diretório novo para as métricas e gráficos. Padrão: resultados/<data_e_hora>.",
    )
    args = parser.parse_args()
    if args.saida is None:
        horario = datetime.now(ZoneInfo("America/Belem")).strftime("%Y-%m-%d_%H-%M-%S_%f")
        args.saida = Path(__file__).resolve().parent / "resultados" / horario
    if args.top_classes < 2:
        parser.error("--top-classes deve ser pelo menos 2")
    if args.saida.exists():
        parser.error("--saida deve indicar um diretório novo")
    inicio_execucao = perf_counter()
    origem = str(args.banco) if args.banco else "Acórdãos TCU via KaggleHub"
    if args.dispositivo == "gpu":
        try:
            fabricas_modelos, nome_dispositivo = configurar_gpu(args.vetorizacao)
        except (ImportError, OSError) as erro:
            parser.error(f"Falha ao carregar as bibliotecas CUDA: {erro}. "
                         "Confira a instalação ou selecione --dispositivo cpu.")
        except RuntimeError as erro:
            parser.error(f"GPU indisponível: {erro}. Confira o acesso ao driver NVIDIA "
                         "ou selecione --dispositivo cpu.")
    else:
        fabricas_modelos, nome_dispositivo = configurar_cpu(args.vetorizacao)
    print(f"Dispositivo de treinamento: {nome_dispositivo}. "
          f"Vetorização: {args.vetorizacao}.", flush=True)
    total_etapas = len(fabricas_modelos) + 2
    print(f"[1/{total_etapas}] Carregando e preparando os dados ({origem})...", flush=True)
    try:
        dados = carregar_dados(args.banco or localizar_banco(), args.top_classes)
    except (ValueError, sqlite3.Error, pd.errors.DatabaseError) as erro:
        parser.error(str(erro))

    treino, teste = train_test_split(
        dados, test_size=0.2, random_state=SEMENTE, stratify=dados["tipo_processo"]
    )
    if teste["tipo_processo"].nunique() != dados["tipo_processo"].nunique():
        parser.error("O teste precisa conter todas as classes selecionadas.")
    if treino["tipo_processo"].value_counts().reindex(
        dados["tipo_processo"].unique(), fill_value=0
    ).min() < N_PARTICOES:
        parser.error("O treino precisa de pelo menos um voto de cada classe por partição.")

    args.saida.mkdir(parents=True)
    (args.saida / "dispositivo.txt").write_text(
        f"{args.dispositivo}: {nome_dispositivo}\n", encoding="utf-8"
    )
    (args.saida / "vetorizacao.json").write_text(json.dumps(
        {"vetorizacao": args.vetorizacao, **VETORIZACOES[args.vetorizacao]},
        indent=2, ensure_ascii=False,
    ), encoding="utf-8")
    print(f"  Divisão estratificada: {len(treino)} votos de treino e {len(teste)} de teste.",
          flush=True)
    distribuicao = pd.DataFrame({
        "treino": treino["tipo_processo"].value_counts(),
        "teste": teste["tipo_processo"].value_counts(),
    }).sort_values("treino", ascending=False)
    distribuicao.to_csv(args.saida / "distribuicao.csv")
    figura, eixo = plt.subplots(figsize=(9, 5))
    distribuicao.iloc[::-1].plot.barh(stacked=True, ax=eixo)
    eixo.set(xlabel="Número de votos", ylabel="Tipo de processo")
    figura.savefig(args.saida / "distribuicao.png", dpi=150, bbox_inches="tight")
    plt.close(figura)

    resultados = {}
    curvas = {}
    for etapa, (nome, criar) in enumerate(fabricas_modelos.items(), start=2):
        print(f"[{etapa}/{total_etapas}] Treinando {ROTULOS_MODELOS[nome]}...", flush=True)
        if nome == "stacking":
            print(f"  Ajustando três especialistas em {N_PARTICOES} rodadas de validação cruzada e no treino completo.",
                  flush=True)
        resultados[nome], curvas[nome] = avaliar(criar(), treino, teste, nome, args.saida)
        print(f"  F1 macro no teste: {resultados[nome]['f1_macro']:.4f}.", flush=True)
    print(f"[{total_etapas}/{total_etapas}] Salvando métricas e gráficos comparativos...",
          flush=True)
    tabela = pd.DataFrame.from_dict(resultados, orient="index")
    for nome in ESPECIALISTAS:
        tabela.loc[f"diferenca_stacking_{nome}"] = tabela.loc["stacking"] - tabela.loc[nome]
    tabela.to_csv(args.saida / "metricas.csv", index_label="modelo")
    plotar_metricas(tabela, args.saida)
    plotar_curvas_roc(curvas, tabela, args.saida)
    print(tabela.rename(index=ROTULOS_MODELOS).round(4).to_string())
    print(f"Execução concluída em {perf_counter() - inicio_execucao:.1f} s. "
          f"Resultados em {args.saida.resolve()}.", flush=True)


if __name__ == "__main__":
    main()
