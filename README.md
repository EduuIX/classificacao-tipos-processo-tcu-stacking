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

# Banco SQLite já baixado
./run.sh --banco /caminho/acordaos.db

# Lista de opções
./run.sh --help
```

O modo GPU usa cuML para a vetorização, o Naive Bayes e as regressões logísticas, e PyTorch para a MLP. A leitura do SQLite e a geração dos gráficos ocorrem na CPU.

Cada execução grava seus arquivos em `resultados/`, em uma pasta com data e hora de Belém. Ela contém o dispositivo usado, a distribuição das classes, a tabela de métricas, os relatórios por classe, as matrizes de confusão e os gráficos comparativos. Para escolher outro destino, passe um diretório novo com `--saida`.

## Resultados

Na execução de referência com a RTX 4070 SUPER, o experimento usou 48.551 votos de dez tipos de processo. Foram 38.840 votos de treino e 9.711 de teste.

| Modelo | Acurácia | Precisão macro | Recall macro | F1 macro | ROC AUC macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP (baseline) | 85,18% | 79,53% | 77,43% | 78,39% | 98,33% |
| Complement Naive Bayes (baseline) | 71,02% | 65,85% | 45,93% | 46,65% | 89,81% |
| Regressão logística de caracteres (baseline) | 83,07% | 78,37% | 69,46% | 72,42% | 98,04% |
| **Stacking (nossa abordagem)** | **85,95%** | **81,49%** | 77,40% | **79,17%** | 98,07% |

O stacking teve o maior F1 macro, com ganho de 0,78 ponto percentual sobre a MLP. A MLP obteve o maior recall macro e a maior ROC AUC macro.

## Documentação

- [Dados e pré-processamento](doc/dados.md)
- [Fluxo do stacking](doc/nossa_abordagem.md)
- [Algoritmos utilizados](doc/algoritmos.md)
- [Resultados em CPU e limitações](doc/resultados_e_limitacoes.md)
