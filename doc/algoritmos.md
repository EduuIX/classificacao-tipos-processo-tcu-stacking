# Algoritmos usados no trabalho

| Algoritmo | Como funciona | Papel no experimento |
| --- | --- | --- |
| Perceptron multicamadas (MLP) | Rede neural que combina os termos ponderados em uma camada oculta. As ativações permitem aprender relações não lineares entre as entradas. | É avaliada isoladamente como **MLP (baseline)** e também integra o comitê. |
| Complement Naive Bayes | Aprende pesos para os termos de uma classe a partir dos exemplos das demais classes, que formam seu complemento. É usado em classificação de textos com muitos atributos e pode lidar bem com classes desbalanceadas. | Especialista em palavras e pares de palavras, também avaliado isoladamente como baseline. |
| Regressão logística multinomial | Combina as entradas com pesos aprendidos para produzir uma probabilidade por classe. | Um modelo classifica votos diretamente a partir de n-gramas de caracteres e também é avaliado isoladamente como baseline. Outro combina as probabilidades dos especialistas no stacking. |

TF-IDF é a técnica usada para converter cada voto em um vetor numérico. O stacking, por sua vez, é o método de ensemble que treina um modelo final para combinar as previsões dos especialistas. [Arquitetura detalhada](nossa_abordagem.md) · [Implementação](../trabalho2.py)
