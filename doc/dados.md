# Dados e pré-processamento dos acórdãos do TCU

A tarefa é classificar o **tipo de processo** a partir do **texto do voto**. A fonte é a base pública Acórdãos TCU, disponível no Kaggle. O programa pode baixar a base via KaggleHub ou abrir um arquivo SQLite local indicado com `--banco`. A leitura é feita em modo somente leitura na tabela `acordaos`. [Base no Kaggle](https://www.kaggle.com/datasets/ferraz/acordaos-tcu/data) · [Implementação](../trabalho2.py)

| Coluna | Papel no experimento |
| --- | --- |
| `voto` | Texto usado como entrada pelos classificadores. |
| `tipo_processo` | Rótulo usado no treinamento e na avaliação. |

## Limpeza e normalização

1. **Remoção de campos ausentes.** São descartadas as linhas em que o voto ou o tipo de processo é nulo.
2. **Normalização do rótulo.** O tipo de processo é convertido para minúsculas. São ajustados os espaços e removidos, quando presentes, prefixos como `II -` e `assunto:`, observações entre parênteses no fim do rótulo e pontuação nas extremidades. Depois, o primeiro padrão aplicável consolida variantes conhecidas. Por exemplo, `II - Assunto: tomadas de contas (observação)` passa a `tomada de contas`. Rótulos sem correspondência conservam o texto normalizado.
3. **Filtragem de registros inválidos.** O rótulo normalizado `sigiloso` é tratado como vazio. No texto do voto, sequências de espaços, tabulações e quebras de linha são substituídas por um único espaço. Linhas com voto ou rótulo vazio após o tratamento são descartadas.
4. **Deduplicação e resolução de conflitos.** Para comparar votos, o programa usa o texto com espaços normalizados e ignora diferenças de caixa. Se várias linhas têm a mesma chave e o mesmo rótulo normalizado, apenas uma é mantida. Se a mesma chave está associada a rótulos distintos, todas as linhas desse grupo são removidas.

## Seleção de classes e divisão dos dados

Após a limpeza, o programa conta os votos únicos por classe. Por padrão, mantém até dez classes, escolhidas pela frequência entre as que têm pelo menos dez votos únicos. A opção `--top-classes` permite alterar esse recorte. As frequências do conjunto limpo definem o escopo da tarefa antes da divisão. Dentro do recorte, a distribuição observada é mantida, sem reamostragem.

A divisão estratificada, com semente 42, reserva cerca de 80% dos votos para treino e 20% para teste. A estratificação preserva aproximadamente a proporção de cada classe nos dois conjuntos. Os três baselines e o stacking usam a mesma divisão.

| Etapa da execução reportada | Registros |
| --- | ---: |
| Linhas na tabela original | 298.942 |
| Registros válidos após a limpeza | 56.481 |
| Votos únicos sem conflito de rótulo | 53.113 |
| Votos no recorte das dez classes | 48.551 |
| Treino | 38.840 |
| Teste | 9.711 |

A distribuição é concentrada em *tomada de contas*, com 4.328 votos de teste, ante 180 de *recurso de revisão*. Por isso, as métricas macro complementam a acurácia ao dar o mesmo peso a cada classe. O programa grava as contagens de cada classe por conjunto em `distribuicao.csv`.

## Vetorização do texto

Os classificadores recebem vetores numéricos de TF-IDF. O peso de cada termo considera sua frequência no voto e sua raridade no corpus de ajuste. Cada especialista usa seu próprio vocabulário.

| Especialista | Unidades do vocabulário | Limite (ajustada) | Limite (original) |
| --- | --- | ---: | ---: |
| MLP | Palavras individuais | 1.000 | 1.000 |
| Complement Naive Bayes | Palavras e pares consecutivos de palavras | 50.000 | 20.000 |
| Regressão logística de caracteres | Sequências de 3 a 5 caracteres dentro dos limites de palavras | 20.000 | 20.000 |

A vetorização ajustada, usada por padrão, foi escolhida pelo [busca_tfidf.py](../busca_tfidf.py) e difere da original em três pontos. Os três especialistas usam `sublinear_tf=True`, que substitui a contagem de cada termo no voto por 1 + log(contagem). No Naive Bayes, os termos precisam aparecer em pelo menos 5 votos (`min_df=5`), e as stopwords do NLTK em português, acrescidas dos termos extras do `ml.ipynb`, são removidas. A vetorização original continua disponível com `--vetorizacao original`. [Resultados da busca](../README.md#vetorização-ajustada)

Na validação cruzada do stacking, cada vetorizador aprende o vocabulário e os pesos de TF-IDF apenas nas duas partições usadas para ajustar o especialista naquela rodada. Para a avaliação final, cada pipeline aprende esses parâmetros no treino completo e aplica a mesma transformação aos votos de teste. [Fluxo do stacking](nossa_abordagem.md)

Na GPU, o cuML conta os termos em lotes para limitar o uso de memória durante a criação de n-gramas. As frequências dos lotes e o número de votos em que cada termo aparece são somados para selecionar um único vocabulário no conjunto usado para ajuste. Por isso, `min_df` e `max_df` são aplicados sobre todos os votos de ajuste, e não sobre cada lote. Com esse vocabulário fixo, o programa estima os pesos de TF-IDF sobre o mesmo conjunto. Votos de validação e teste passam apenas pela transformação.

## Limitações do recorte

A deduplicação reduz a repetição de textos idênticos entre treino e teste. Votos com pequenas alterações, modelos textuais compartilhados ou vínculos com o mesmo processo ainda podem aparecer em ambos. Uma avaliação agrupada por identificador de processo ou uma divisão cronológica poderia investigar esse efeito, caso a base ofereça campos adequados. As métricas dizem respeito às classes selecionadas e aos registros que passaram pela limpeza. [Resultados e limitações](resultados_e_limitacoes.md)
