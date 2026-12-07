"""Busca dos parâmetros de vetorização de cada especialista do stacking.

A busca usa somente o treino do trabalho2.py, dividido em ajuste (80%) e
validação (20%). Cada configuração é treinada no ajuste, medida na validação e
gravada em disco assim que termina. Só no fim o teste é usado, para comparar a
configuração padrão com a melhor configuração de cada especialista e do
stacking.

Execuções interrompidas continuam de onde pararam com o mesmo --saida.
"""

import argparse
import hashlib
import itertools
import json
import platform
import warnings
from datetime import datetime
from functools import cache, partial
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline

import trabalho2 as t2

ESPECIALISTAS = ("naive_bayes", "regressao_caracteres", "mlp")
COLUNAS_PARAMETROS = ("analyzer", "ngram_range", "max_features", "min_df", "max_df",
                      "stop_words", "representacao")
METRICAS = tuple(t2.ROTULOS_METRICAS)

# Configuração original do trabalho2.py (--vetorizacao original).
PADRAO = {
    "mlp": dict(analyzer="word", ngram_range=[1, 1], max_features=1000, min_df=1,
                max_df=1.0, stop_words="nenhuma", representacao="tfidf"),
    "naive_bayes": dict(analyzer="word", ngram_range=[1, 2], max_features=20_000, min_df=1,
                        max_df=1.0, stop_words="nenhuma", representacao="tfidf"),
    "regressao_caracteres": dict(analyzer="char_wb", ngram_range=[3, 5], max_features=20_000,
                                 min_df=1, max_df=1.0, stop_words="nenhuma",
                                 representacao="tfidf"),
}
GRADES = {
    "naive_bayes": dict(
        analyzer=["word"], ngram_range=[[1, 1], [1, 2]], max_features=[20_000, 50_000],
        min_df=[1, 5], max_df=[1.0, 0.7], stop_words=["nenhuma", "nltk", "nltk_notebook"],
        representacao=["tfidf", "tfidf_sublinear", "contagem"],
    ),
    "regressao_caracteres": dict(
        analyzer=["char_wb"], ngram_range=[[3, 5], [2, 4]], max_features=[20_000, 50_000],
        min_df=[1, 5], max_df=[1.0, 0.7], stop_words=["nenhuma"],
        representacao=["tfidf", "tfidf_sublinear"],
    ),
    "mlp": dict(
        analyzer=["word"], ngram_range=[[1, 1]], max_features=[1000, 5000, 20_000],
        min_df=[1, 5], max_df=[1.0, 0.7], stop_words=["nenhuma", "nltk", "nltk_notebook"],
        representacao=["tfidf", "tfidf_sublinear"],
    ),
}


def silenciar_avisos():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    # Aviso do scikit-learn sobre stopwords que o tokenizador quebraria de outro jeito.
    warnings.filterwarnings("ignore", message="Your stop_words may be inconsistent")


@cache
def listas_stopwords():
    nomes = ("nenhuma", "nltk", "nltk_notebook")
    return {nome: t2.carregar_stopwords(None if nome == "nenhuma" else nome) for nome in nomes}


def grade(especialista):
    opcoes = GRADES[especialista]
    for valores in itertools.product(*opcoes.values()):
        yield dict(zip(opcoes, valores))


def identificador(especialista, parametros):
    texto = json.dumps([especialista, parametros], sort_keys=True)
    return f"{especialista}-{hashlib.sha1(texto.encode()).hexdigest()[:10]}"


def criar_modelo(especialista, parametros):
    opcoes = dict(
        analyzer=parametros["analyzer"], ngram_range=tuple(parametros["ngram_range"]),
        max_features=parametros["max_features"], min_df=parametros["min_df"],
        max_df=parametros["max_df"], stop_words=listas_stopwords()[parametros["stop_words"]],
        dtype=np.float32,
    )
    if parametros["representacao"] == "contagem":
        vetorizador = CountVectorizer(**opcoes)
    else:
        vetorizador = TfidfVectorizer(
            sublinear_tf=parametros["representacao"] == "tfidf_sublinear", **opcoes
        )
    if especialista == "mlp":
        classificador = MLPClassifier(hidden_layer_sizes=(128,), max_iter=t2.MAX_ITER_MLP,
                                      random_state=t2.SEMENTE)
    elif especialista == "naive_bayes":
        classificador = ComplementNB()
    else:
        classificador = LogisticRegression(max_iter=500, random_state=t2.SEMENTE)
    return make_pipeline(vetorizador, classificador)


def medir(real, probabilidades, classes):
    previsto = classes[probabilidades.argmax(axis=1)]
    precisao, recall, f1, _ = precision_recall_fscore_support(
        real, previsto, labels=classes, average="macro", zero_division=0
    )
    auc = float(np.mean([
        roc_auc_score(np.asarray(real) == classe, probabilidades[:, i])
        for i, classe in enumerate(classes)
    ]))
    return dict(acuracia=accuracy_score(real, previsto), precisao_macro=precisao,
                recall_macro=recall, f1_macro=f1, roc_auc_macro_ovr=auc)


@cache
def ler_divisao(caminho):
    return pd.read_pickle(caminho)


def executar(caminho_divisao, especialista, parametros):
    silenciar_avisos()
    inicio = perf_counter()
    linha = {"id": identificador(especialista, parametros), "especialista": especialista,
             **{c: json.dumps(parametros[c]) if c == "ngram_range" else parametros[c]
                for c in COLUNAS_PARAMETROS}}
    try:
        ajuste, validacao = ler_divisao(caminho_divisao)
        modelo = criar_modelo(especialista, parametros)
        modelo.fit(ajuste["voto"], ajuste["tipo_processo"])
        segundos_treino = perf_counter() - inicio
        probabilidades = modelo.predict_proba(validacao["voto"])
        linha.update(medir(validacao["tipo_processo"], probabilidades, modelo.classes_))
        linha.update(termos=len(modelo[0].vocabulary_), segundos_treino=round(segundos_treino, 1))
        if especialista == "mlp":
            linha["iteracoes_mlp"] = modelo[-1].n_iter_
    except Exception as erro:  # Uma configuração com problema não interrompe a busca.
        linha["erro"] = f"{type(erro).__name__}: {erro}"
    linha["segundos_total"] = round(perf_counter() - inicio, 1)
    linha["parametros"] = json.dumps(parametros, sort_keys=True)
    linha["concluido_em"] = agora().isoformat(timespec="seconds")
    return linha


def agora():
    return datetime.now(ZoneInfo("America/Belem"))


def anexar(caminho, linha, colunas):
    pd.DataFrame([linha]).reindex(columns=colunas).to_csv(
        caminho, mode="a", header=not caminho.exists(), index=False
    )


def ids_concluidos(caminho, coluna="id"):
    if not caminho.exists():
        return set()
    return set(pd.read_csv(caminho)[coluna].astype(str))


COLUNAS_VALIDACAO = ["id", "especialista", *COLUNAS_PARAMETROS, *METRICAS, "termos",
                     "iteracoes_mlp", "segundos_treino", "segundos_total", "erro",
                     "parametros", "concluido_em"]
COLUNAS_TESTE = ["cenario", "modelo", *METRICAS, "segundos", "parametros", "concluido_em"]


def buscar(tarefas, caminho_divisao, n_jobs, caminho_csv):
    if not tarefas:
        return
    print(f"Busca: {len(tarefas)} configurações a testar com {n_jobs} processos.", flush=True)
    # Os processos paralelos importam este arquivo como módulo para achar as funções.
    import busca_tfidf

    inicio = perf_counter()
    resultados = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
        delayed(busca_tfidf.executar)(caminho_divisao, especialista, parametros)
        for especialista, parametros in tarefas
    )
    for feitas, linha in enumerate(resultados, start=1):
        anexar(caminho_csv, linha, COLUNAS_VALIDACAO)
        decorrido = perf_counter() - inicio
        restante = decorrido / feitas * (len(tarefas) - feitas)
        situacao = (f"ERRO {linha['erro']}" if "erro" in linha
                    else f"F1 macro {linha['f1_macro']:.4f}")
        print(f"[{feitas}/{len(tarefas)}] {linha['id']} {situacao} "
              f"({linha['segundos_total']:.0f} s; faltam ~{restante / 60:.0f} min)", flush=True)


def escolher_melhores(caminho_csv, saida):
    tabela = pd.read_csv(caminho_csv)
    tabela = tabela[tabela["erro"].isna()] if "erro" in tabela else tabela
    tabela = tabela.sort_values(["especialista", "f1_macro"], ascending=[True, False])
    tabela.groupby("especialista").head(10).to_csv(saida / "top10_validacao.csv", index=False)
    melhores = {
        especialista: json.loads(grupo.iloc[0]["parametros"])
        for especialista, grupo in tabela.groupby("especialista")
    }
    f1 = tabela.set_index("id")["f1_macro"]
    (saida / "melhores.json").write_text(json.dumps({
        especialista: {
            "parametros": parametros,
            "f1_macro_validacao": float(f1[identificador(especialista, parametros)]),
            "f1_macro_validacao_padrao": float(
                f1.get(identificador(especialista, PADRAO[especialista]), np.nan)
            ),
        }
        for especialista, parametros in melhores.items()
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return melhores


def avaliar_no_teste(melhores, treino, teste, saida):
    caminho_csv = saida / "teste.csv"
    feitos = set()
    if caminho_csv.exists():
        feitos = set(pd.read_csv(caminho_csv)[["cenario", "modelo"]].itertuples(index=False))
    for cenario, configuracoes in (("padrao", PADRAO), ("ajustado", melhores)):
        fabricas = {e: partial(criar_modelo, e, configuracoes[e]) for e in ESPECIALISTAS}
        modelos = {**fabricas, "stacking": partial(t2.criar_ensemble, fabricas)}
        pasta = saida / "teste" / cenario
        pasta.mkdir(parents=True, exist_ok=True)
        for nome, criar in modelos.items():
            if (cenario, nome) in feitos:
                continue
            print(f"Teste: {cenario} / {t2.ROTULOS_MODELOS[nome]}...", flush=True)
            inicio = perf_counter()
            metricas, _ = t2.avaliar(criar(), treino, teste, nome, pasta)
            anexar(caminho_csv, {
                "cenario": cenario, "modelo": nome, **metricas,
                "segundos": round(perf_counter() - inicio, 1),
                "parametros": json.dumps(
                    configuracoes if nome == "stacking" else configuracoes[nome], sort_keys=True
                ),
                "concluido_em": agora().isoformat(timespec="seconds"),
            }, COLUNAS_TESTE)
            print(f"  F1 macro no teste: {metricas['f1_macro']:.4f}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--banco", type=Path, help="SQLite local. Se omitido, usa o KaggleHub.")
    parser.add_argument("--top-classes", type=int, default=10)
    parser.add_argument("--n-jobs", type=int, default=4,
                        help="Configurações treinadas em paralelo (padrão: 4).")
    parser.add_argument("--fracao", type=float, default=1.0,
                        help="Fração dos votos usada; valores menores servem para testes rápidos.")
    parser.add_argument("--sem-teste", action="store_true",
                        help="Para depois da busca, sem avaliar no conjunto de teste.")
    parser.add_argument("--saida", type=Path,
                        help="Diretório dos resultados. Se já existir, a busca continua de onde parou.")
    args = parser.parse_args()
    if args.saida is None:
        args.saida = (Path(__file__).resolve().parent / "resultados"
                      / f"busca_tfidf_{agora():%Y-%m-%d_%H-%M-%S}")
    args.saida.mkdir(parents=True, exist_ok=True)
    silenciar_avisos()

    print("Carregando e preparando os dados...", flush=True)
    dados = t2.carregar_dados(args.banco or t2.localizar_banco(), args.top_classes)
    if args.fracao < 1:
        dados = dados.groupby("tipo_processo", group_keys=False).sample(
            frac=args.fracao, random_state=t2.SEMENTE)
    # Mesma divisão do trabalho2.py; a validação sai apenas do treino.
    treino, teste = train_test_split(dados, test_size=0.2, random_state=t2.SEMENTE,
                                     stratify=dados["tipo_processo"])
    ajuste, validacao = train_test_split(treino, test_size=0.2, random_state=t2.SEMENTE,
                                         stratify=treino["tipo_processo"])
    caminho_divisao = args.saida / ".divisao_ajuste_validacao.pkl"
    pd.to_pickle((ajuste, validacao), caminho_divisao)

    configuracao = {
        "inicio": agora().isoformat(timespec="seconds"),
        "selecao": "maior F1 macro na validação, por especialista",
        "semente": t2.SEMENTE,
        "top_classes": args.top_classes,
        "fracao": args.fracao,
        "votos": {"ajuste": len(ajuste), "validacao": len(validacao), "teste": len(teste)},
        "configuracao_padrao": PADRAO,
        "grades": GRADES,
        "classificadores": {
            "mlp": f"MLPClassifier(hidden_layer_sizes=(128,), max_iter={t2.MAX_ITER_MLP})",
            "naive_bayes": "ComplementNB()",
            "regressao_caracteres": "LogisticRegression(max_iter=500)",
            "stacking": "StackingClassifier com LogisticRegression(max_iter=500), "
                        f"predict_proba e {t2.N_PARTICOES} partições",
        },
        "representacao": {
            "tfidf": "TfidfVectorizer()",
            "tfidf_sublinear": "TfidfVectorizer(sublinear_tf=True)",
            "contagem": "CountVectorizer() (bag of words)",
        },
        "stopwords": listas_stopwords(),
        "versoes": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                    "numpy": np.__version__, "pandas": pd.__version__},
    }
    caminho_configuracao = args.saida / "configuracao.json"
    if caminho_configuracao.exists():
        anterior = json.loads(caminho_configuracao.read_text(encoding="utf-8"))
        if anterior["votos"] != configuracao["votos"]:
            parser.error("--saida contém uma busca com outros dados; use outro diretório.")
        print(f"Continuando a busca em {args.saida}.", flush=True)
    else:
        caminho_configuracao.write_text(json.dumps(configuracao, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    print(f"  Ajuste: {len(ajuste)} votos. Validação: {len(validacao)}. Teste: {len(teste)}.",
          flush=True)

    caminho_validacao = args.saida / "validacao.csv"
    feitos = ids_concluidos(caminho_validacao)
    tarefas = [(e, p) for e in ESPECIALISTAS for p in grade(e)
               if identificador(e, p) not in feitos]
    buscar(tarefas, caminho_divisao, args.n_jobs, caminho_validacao)

    melhores = escolher_melhores(caminho_validacao, args.saida)
    print("Melhores configurações na validação:", flush=True)
    print(json.dumps(melhores, indent=2, ensure_ascii=False), flush=True)
    if not args.sem_teste:
        avaliar_no_teste(melhores, treino, teste, args.saida)
    caminho_divisao.unlink(missing_ok=True)
    print(f"Concluído. Resultados em {args.saida}.", flush=True)


if __name__ == "__main__":
    main()
