# Classificação de acórdãos do TCU com stacking

Projeto do Trabalho 2 de Inteligência Computacional, na opção **Métodos de Ensemble Avançados**. O sistema classifica o tipo de processo a partir do texto do voto de um acórdão do Tribunal de Contas da União. [Enunciado](Avaliacao2026_2.pdf) · [Base Acórdãos TCU](https://www.kaggle.com/datasets/ferraz/acordaos-tcu/data)

## Nossa abordagem

O **Stacking (nossa abordagem)** combina três especialistas com representações TF-IDF distintas:

| Especialista | Representação do voto |
| --- | --- |
| MLP | Palavras individuais |
| Complement Naive Bayes | Palavras e pares consecutivos de palavras |
| Regressão logística | Sequências de 3 a 5 caracteres dentro dos limites de palavras |

A regressão logística final aprende a combinar as probabilidades dos especialistas. Para gerar seus dados de treino, a validação cruzada estratificada divide o conjunto de treino em três partições. Em cada rodada, duas ajustam os especialistas e a terceira recebe as previsões. Os três especialistas também são avaliados isoladamente como baselines no mesmo conjunto de teste do stacking. [Fluxo detalhado](doc/nossa_abordagem.md)

## Como executar

Use Bash e Python 3 com suporte a `venv`. Para o modo padrão, use Linux com GPU NVIDIA e driver compatível com CUDA 13. O script cria o ambiente virtual `.venv` e instala as dependências necessárias na primeira execução. A instalação e o download da base exigem internet.

```bash
# GPU NVIDIA, modo padrão
./run.sh

# CPU com scikit-learn
./run.sh --dispositivo cpu

# Cria o ambiente e instala as dependências com uv em vez de venv/pip
./run.sh --uv

# Vetorização original do trabalho, em vez da ajustada (padrão)
./run.sh --vetorizacao original

# Banco SQLite já baixado
./run.sh --banco /caminho/acordaos.db

# Lista de opções
./run.sh --help
```

O modo GPU usa cuML para a vetorização, o Naive Bayes e as regressões logísticas, e PyTorch para a MLP. A leitura do SQLite e a geração dos gráficos ocorrem na CPU.

Cada execução grava seus arquivos em `resultados/`, em uma pasta com data e hora de Belém. Ela contém o dispositivo e a vetorização usados, a distribuição das classes, a tabela de métricas, os relatórios por classe, as matrizes de confusão e os gráficos comparativos. Para escolher outro destino, passe um diretório novo com `--saida`.

## Resultados

Na execução de referência com a RTX 4070 SUPER e a vetorização original (`--vetorizacao original`), o experimento usou 48.551 votos de dez tipos de processo. Foram 38.840 votos de treino e 9.711 de teste.

| Modelo | Acurácia | Precisão macro | Recall macro | F1 macro | ROC AUC macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP (baseline) | 85,18% | 79,53% | 77,43% | 78,39% | 98,33% |
| Complement Naive Bayes (baseline) | 71,02% | 65,85% | 45,93% | 46,65% | 89,81% |
| Regressão logística de caracteres (baseline) | 83,07% | 78,37% | 69,46% | 72,42% | 98,04% |
| **Stacking (nossa abordagem)** | **85,95%** | **81,49%** | 77,40% | **79,17%** | 98,07% |

O stacking teve o maior F1 macro, com ganho de 0,78 ponto percentual sobre a MLP. A MLP obteve o maior recall macro e a maior ROC AUC macro.

### Vetorização ajustada

O script [busca_tfidf.py](busca_tfidf.py) testou 248 configurações de vetorização para os três especialistas. Cada configuração foi treinada em 80% do treino e avaliada nos 20% restantes, e a escolhida foi a de maior F1 macro nessa validação. O conjunto de teste ficou fora da escolha. A configuração com melhor resultado foi:

| Especialista | Representação | Unidades | `max_features` | `min_df` | `max_df` | Stopwords |
| --- | --- | --- | ---: | ---: | ---: | --- |
| MLP | TF-IDF com `sublinear_tf=True` | palavras | 1.000 | 1 | 1,0 | nenhuma |
| Complement Naive Bayes | TF-IDF com `sublinear_tf=True` | palavras e pares de palavras | 50.000 | 5 | 1,0 | NLTK em português + termos extras do `ml.ipynb` |
| Regressão logística de caracteres | TF-IDF com `sublinear_tf=True` | 3 a 5 caracteres (`char_wb`) | 20.000 | 1 | 1,0 | nenhuma |

Com essa configuração, treinando no treino completo e avaliando nos mesmos 9.711 votos de teste, em CPU com scikit-learn:

| Modelo | Acurácia | Precisão macro | Recall macro | F1 macro | ROC AUC macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP (baseline) | 85,90% | 80,01% | 78,90% | 79,37% | 98,52% |
| Complement Naive Bayes (baseline) | 72,86% | 69,53% | 49,20% | 51,26% | 90,05% |
| Regressão logística de caracteres (baseline) | 85,53% | 81,44% | 73,52% | 76,07% | **98,57%** |
| **Stacking (nossa abordagem)** | **87,58%** | **83,28%** | **80,30%** | **81,64%** | 98,41% |

Na mesma execução, a configuração original em CPU teve F1 macro de 77,76% na MLP, 46,65% no Naive Bayes, 72,51% na regressão e 79,08% no stacking. O ajuste elevou o F1 macro do stacking em 2,56 pontos percentuais. A mudança com maior efeito foi `sublinear_tf=True`, que usa o logaritmo da frequência de cada termo no voto. Essa é a vetorização padrão do `run.sh`. A original continua disponível com `--vetorizacao original`.

Com a vetorização ajustada no modo GPU padrão (`./run.sh`), em uma RTX 3060, sobre os mesmos 9.711 votos de teste:

| Modelo | Acurácia | Precisão macro | Recall macro | F1 macro | ROC AUC macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP (baseline) | 86,16% | 80,95% | 78,39% | 79,56% | 98,50% |
| Complement Naive Bayes (baseline) | 72,87% | 69,54% | 49,23% | 51,30% | 90,05% |
| Regressão logística de caracteres (baseline) | 85,58% | 81,51% | 73,57% | 76,14% | **98,57%** |
| **Stacking (nossa abordagem)** | **87,54%** | **83,48%** | **79,66%** | **81,30%** | 98,42% |

O stacking teve F1 macro 1,74 ponto percentual acima da MLP e 2,13 pontos acima do stacking com a vetorização original na RTX 4070 SUPER (79,17%). A diferença de cerca de 0,3 ponto em relação à execução em CPU vem da MLP em PyTorch e da tokenização do cuML, que não são idênticas às do scikit-learn.

## Documentação

- [Dados e pré-processamento](doc/dados.md)
- [Fluxo do stacking](doc/nossa_abordagem.md)
- [Algoritmos utilizados](doc/algoritmos.md)
- [Resultados em CPU e limitações](doc/resultados_e_limitacoes.md)
