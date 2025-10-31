# Atividade 1 — MLP experiments
Este repositório contém um experimento completo com perceptrons multicamadas (MLP) aplicado ao dataset FashionMNIST.

Objetivo:
- Comparar o efeito do tamanho da camada oculta (parâmetro `num_hiddens`) sobre as curvas de aprendizado (loss e acurácia).
- Escolher o melhor tamanho de camada com base na acurácia de validação e estudar o impacto de diferentes taxas de aprendizado nesse melhor modelo.

O que está incluído:
- `Atividade1_MLP_colab.py`: script auto-contido que baixa o FashionMNIST, treina três MLPs com diferentes valores de `num_hiddens`, salva curvas de loss/accuracy (treino e validação), seleciona o melhor modelo e compara duas taxas de aprendizado.
- Imagens geradas com as curvas (PNG) para análise e inclusão em relatórios.
- Este `README.md` com instruções de execução e interpretação dos resultados.

O script foi escrito para ser executado tanto em máquinas locais (terminal/IDE) quanto em notebooks (Jupyter/Colab); veja a seção "Como executar" para opções de uso.

Como executar (Colab):
1. Abra um novo notebook no Google Colab.
2. Faça upload deste arquivo ou monte o repositório/Drive.
3. Se necessário, instale dependências em uma célula:

```bash
!pip install torch torchvision matplotlib
```

4. Execute o script (por exemplo, em uma célula do Colab):

```python
%run Atividade1_MLP_colab.py
```

Saídas geradas:
- `mlp_hidden_compare_loss.png` — curvas de loss (treino/val) comparando os diferentes tamanhos de camada oculta
- `mlp_hidden_compare_acc.png` — curvas de acurácia (treino/val) comparando os diferentes tamanhos de camada oculta
- `best_lr_compare_acc.png` — comparação de acurácia de validação para duas taxas de aprendizado (melhor modelo)
- `best_lr_compare_loss.png` — comparação de loss de validação para duas taxas de aprendizado (melhor modelo)

Observações:
- O script detecta automaticamente GPU/CPU e usa `cuda` quando disponível.
- O número de épocas está definido para 10 por padrão para manter o tempo de execução razoável; aumente se quiser mais convergência.
- Se preferir um fluxo em células (Jupyter/Colab), abra o `.py` e divida nas seções comentadas.

Orientações para discussão (incluir no seu relatório Colab):
- Compare as curvas de aprendizado entre os tamanhos de camada oculta: identifique sinais de underfitting (capacidade insuficiente) ou overfitting (diferença tre/val, perda de generalização).
- Para o melhor modelo, discuta como a alteração da taxa de aprendizado afeta a velocidade de convergência e a estabilidade (valores mais altos convergem mais rápido, mas podem ser instáveis; valores menores treinam mais devagar e mais estáveis).

Se quiser, posso também dividir o script em um notebook (.ipynb) pronto para Colab com células separadas e explicações em texto — quer que eu faça isso? 
