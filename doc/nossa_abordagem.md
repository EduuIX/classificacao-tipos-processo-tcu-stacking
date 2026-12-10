# Classificação de acórdãos do TCU com stacking

A nossa abordagem segue a opção **Métodos de Ensemble Avançados** do Trabalho 2. Dado o texto de um voto, o comitê estima a qual tipo de processo ele pertence. O experimento usa a base pública Acórdãos TCU e avalia o stacking contra os três especialistas treinados isoladamente. [Enunciado](../Avaliacao2026_2.pdf) · [Notebook original](../ml.ipynb) · [Implementação](../trabalho2.py)

## Fluxo do programa

```mermaid
flowchart TD
    A["SQLite: texto do voto e tipo de processo"] --> B["Limpeza, deduplicação e seleção das classes"]
    B --> C["Divisão estratificada"]
    C --> D["Treino (80%)"]
    C --> T["Teste reservado (20%)"]
    D --> E["Três partições: probabilidades na partição reservada"]
    E --> F["Ajuste da regressão logística final"]
    D --> G["Especialistas ajustados no treino completo"]
    G --> H["Probabilidades dos três especialistas para cada voto de teste"]
    T --> H
    H --> I["Regressão logística final produz as probabilidades do stacking"]
    F --> I
    D --> J["Três baselines ajustados separadamente no treino completo"]
    T --> J
    I --> K["Comparação com os rótulos reais do teste"]
    J --> K
```

## Preparação dos dados

O programa lê a tabela SQLite `acordaos`. A coluna `voto` fornece o texto de entrada e `tipo_processo` é o rótulo. Regras de normalização consolidam variações dos nomes dos processos. Registros com campos ausentes, textos vazios ou rótulo sigiloso são excluídos. Para identificar duplicatas textuais, o programa normaliza os espaços e ignora diferenças de caixa. Mantém uma cópia quando os rótulos coincidem e exclui o grupo de registros quando há conflito entre rótulos.

O recorte padrão reúne as dez classes mais frequentes entre aquelas com pelo menos dez votos únicos. As frequências definem o escopo da tarefa antes da divisão. A proporção observada de cada classe é preservada aproximadamente por uma divisão estratificada de 80% para treino e 20% para teste, com semente 42. Na execução reportada, foram selecionados 48.551 votos, dos quais 38.840 ficaram no treino e 9.711 no teste.

## Especialistas e representações do voto

Cada especialista tem seu próprio pipeline com TF-IDF. Essa representação dá mais peso a termos que aparecem no voto e são relativamente raros no conjunto usado para ajustar o vetor. Os vetorizadores são ajustados com os dados disponíveis em cada etapa de treino.

Ao ajustar um pipeline, o vetorizador define o vocabulário e calcula o peso associado à frequência de cada termo nos documentos de treino. Em seguida, converte os votos em vetores com uma coluna por termo do vocabulário e passa esses vetores ao classificador. Ao receber um voto de validação ou teste, o pipeline reaproveita as mesmas colunas e pesos. Termos ausentes do vocabulário aprendido são ignorados.

| Especialista | Representação | Contribuição esperada |
| --- | --- | --- |
| MLP | Até 1.000 termos de palavra | Aprende relações não lineares entre os termos com uma camada oculta de 128 unidades. |
| Complement Naive Bayes | Até 50.000 unigramas e bigramas de palavras (20.000 na vetorização original) | Usa evidências associadas a termos e expressões jurídicas curtas. |
| Regressão logística | Até 20.000 n-gramas de 3 a 5 caracteres dentro dos limites de palavras | Usa fragmentos que podem ser compartilhados por flexões, abreviações e variantes de escrita. |

A complementaridade é uma hipótese de projeto. A comparação com cada especialista isolado mede o desempenho do comitê completo frente a cada baseline. Um experimento retirando um especialista de cada vez permitiria investigar sua contribuição dentro do comitê.

## Treinamento do comitê

### Previsões na partição reservada

O stacking divide os 38.840 votos de treino da execução reportada em três partições estratificadas. As cópias dos especialistas e dos vetorizadores usadas em cada rodada são ajustadas do zero com as duas partições indicadas.

| Rodada | Dados para ajustar os três pipelines | Votos que recebem probabilidades |
| --- | --- | --- |
| 1 | Partições 2 e 3 | Partição 1 |
| 2 | Partições 1 e 3 | Partição 2 |
| 3 | Partições 1 e 2 | Partição 3 |

Se um voto está na partição 2, entram no treinamento do modelo final apenas as probabilidades que os três especialistas produziram para ele na rodada 2. Isso vale tanto para o classificador quanto para o vocabulário e os pesos de TF-IDF usados para gerar essas probabilidades.

### Aprendizado da combinação

Para cada voto de treino, o stacking concatena as probabilidades dos três especialistas seguindo a ordem das classes. Com dez classes, são dez valores da MLP, dez do Complement Naive Bayes e dez da regressão logística de caracteres. A entrada do modelo final tem, portanto, 38.840 linhas e 30 colunas na execução reportada. Se o recorte tiver apenas duas classes, o scikit-learn mantém uma probabilidade por especialista porque a outra é seu complemento.

A regressão logística final recebe essa matriz e os rótulos reais dos votos de treino. Para cada classe, ela aprende pesos com os quais combina as probabilidades de entrada. Isso permite, por exemplo, que uma probabilidade alta de *denúncia* produzida pelo especialista de palavras tenha um peso diferente da probabilidade de *denúncia* produzida pelo especialista de caracteres. Os pesos dependem das previsões nas partições reservadas e dos rótulos usados no ajuste.

O `StackingClassifier` também mantém uma versão de cada especialista ajustada com todos os 38.840 votos de treino. São essas versões que serão utilizadas para fazer previsões no teste.

## Inferência passo a passo

1. O mesmo texto do voto entra nos três pipelines. Cada um o converte em seu próprio vetor TF-IDF com o vocabulário ajustado no treino completo.
2. Cada especialista aplica `predict_proba` e devolve uma distribuição de probabilidades sobre as classes do recorte.
3. O stacking concatena as três distribuições na mesma ordem de colunas usada no treinamento do modelo final.
4. A regressão logística final devolve uma nova distribuição sobre as classes. O programa escolhe a classe com maior probabilidade.

Em um exemplo ilustrativo com três classes, os especialistas discordam sobre o mesmo voto.

| Modelo | Auditoria | Denúncia | Pensão |
| --- | ---: | ---: | ---: |
| MLP | 0,55 | 0,35 | 0,10 |
| Complement Naive Bayes | 0,30 | 0,65 | 0,05 |
| Regressão logística de caracteres | 0,44 | 0,49 | 0,07 |

O modelo final recebe os nove valores nessa ordem. Se os pesos aprendidos produzirem `[0.34, 0.61, 0.05]`, a previsão será **denúncia**. Os números são hipotéticos e servem para mostrar o que passa de uma etapa para a outra.

## Protocolo de avaliação

A **MLP**, o **Complement Naive Bayes** e a **regressão logística de caracteres** são ajustados isoladamente sobre todo o treino, com os mesmos pipelines e hiperparâmetros dos respectivos especialistas do ensemble. Os três baselines e o **Stacking (nossa abordagem)** são avaliados nos mesmos votos de teste. As classes previstas são comparadas com os rótulos reais para calcular acurácia, precisão macro, recall macro, F1 macro e matrizes de confusão. Para as curvas ROC e a AUC, o programa usa as probabilidades finais de cada modelo. Calcula-se a AUC de cada classe contra todas as demais e toma-se a média. O programa salva as métricas, as matrizes de confusão, as barras comparativas, as diferenças entre os modelos e as curvas ROC macro.

## Execução na GPU

O modo padrão usa CUDA. O cuML executa TF-IDF, Complement Naive Bayes e as duas funções da regressão logística, como especialista de caracteres e como combinador final. O PyTorch treina a MLP usada como baseline e como especialista. O scikit-learn coordena as partições e a concatenação das probabilidades. A leitura do SQLite, a preparação dos rótulos, o cálculo das métricas e a exportação ficam na CPU.

Para reproduzir o experimento a partir da raiz do projeto, execute `./run.sh`. Use `./run.sh --dispositivo cpu` para escolher os modelos do scikit-learn. Os modos usam a mesma divisão dos dados, e diferenças de implementação podem mudar as previsões. Cada execução cria uma pasta com data e hora de Belém em `resultados/` e registra o dispositivo em `dispositivo.txt`. Para personalizar o destino, passe um diretório novo com `--saida`. Com um banco local, acrescente `--banco /caminho/acordaos.db`. [Resultados e interpretação](resultados_e_limitacoes.md)
