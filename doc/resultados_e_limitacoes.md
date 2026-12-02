# Resultados e limitações do experimento

A execução reportada para os acórdãos do TCU usou o modo CPU e comparou a MLP isolada e o stacking sobre o mesmo conjunto de teste. A tabela reproduz as métricas apresentadas em quatro casas decimais.

| Métrica | MLP (baseline) | Stacking (nossa abordagem) | Diferença em pontos percentuais |
| --- | ---: | ---: | ---: |
| Acurácia | 85,09% | 86,03% | +0,94 |
| Precisão macro | 79,14% | 81,82% | +2,68 |
| Recall macro | 76,63% | 77,19% | +0,56 |
| F1 macro | 77,74% | 79,16% | +1,42 |
| ROC AUC macro (um-contra-os-demais) | 98,33% | 98,03% | −0,30 |

O maior ganho observado foi em precisão macro. O aumento de 1,42 ponto percentual em F1 macro indica uma melhora média por classe no equilíbrio entre precisão e recall. A redução da AUC indica uma pequena perda na ordenação dos exemplos por pontuação, em média nas comparações um-contra-os-demais. A decisão pela classe com maior probabilidade e a ordenação avaliada pela AUC medem aspectos diferentes do desempenho.

## Limitações e próximos experimentos

- **Desbalanceamento.** No teste, *tomada de contas* reúne 4.328 dos 9.711 votos, enquanto *recurso de revisão* reúne 180. A acurácia é mais influenciada pelas classes frequentes. Os relatórios por classe e as matrizes de confusão permitem investigar quais categorias se beneficiaram.
- **Generalização.** O teste vem de uma única divisão estratificada. Votos parecidos ou pertencentes ao mesmo processo podem aparecer nos dois conjuntos mesmo após remover duplicatas. Havendo um identificador adequado, uma divisão por processo permitiria avaliar melhor esse efeito. Um teste cronológico também seria relevante para a classificação de acórdãos futuros.
- **Escopo.** As métricas dizem respeito às dez classes selecionadas. O sistema precisaria de avaliação adicional para lidar com tipos mais raros ou fora do recorte.
- **Custo e convergência.** O stacking ajusta cada especialista nas três rodadas da validação cruzada e novamente no treino completo. A MLP atingiu o limite de 30 iterações na execução reportada. Testar outros limites e medir o tempo de treino permitiria avaliar o custo em relação ao ganho.
- **Contribuição de cada especialista.** A execução reportada na tabela compara o ensemble com a MLP isolada. A implementação atual também avalia os outros dois especialistas como baselines. A retirada controlada de cada componente do comitê permitiria estimar sua contribuição dentro do ensemble.
