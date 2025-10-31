# Perceptrons-Multicamadas
Este repositório implementa uma série de experimentos com Perceptrons Multicamadas (MLPs) usando PyTorch. O objetivo é analisar o impacto de diferentes arquiteturas (número de neurônios na camada oculta) e taxas de aprendizado no treinamento de uma rede neural para classificação de imagens do FashionMNIST.

Experimentos realizados:
1. Comparação de 3 MLPs com diferentes tamanhos de camada oculta ([64, 256, 512])
2. Análise das curvas de treinamento (loss e acurácia) para cada arquitetura
3. Seleção do melhor modelo baseado na acurácia de validação
4. Comparação de duas taxas de aprendizado diferentes no melhor modelo

Dataset: FashionMNIST
- 60000 imagens de treino e 10000 de teste
- 10 classes de itens de vestuário
- Imagens em escala de cinza 28x28 pixels

Dependências necessárias:
- torch
- torchvision
- matplotlib
- numpy
