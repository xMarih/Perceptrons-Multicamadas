# Resultados do Experimento MLP - FashionMNIST
> Gerado em: 2025-10-31 19:05:26

## Configurações
- Batch size: 256
- Épocas: 10
- Hidden sizes testados: [64, 256, 512]
- Taxas de aprendizado comparadas: base=0.1, alt=0.01
- Device: cpu


## Discussão

### Impacto do Tamanho da Camada Oculta:
- Camadas menores (64 neurônios): Podem ter capacidade limitada, resultando em underfitting
- Camadas médias (256 neurônios): Geralmente oferecem bom equilíbrio entre capacidade e generalização
- Camadas grandes (512 neurônios): Maior capacidade, mas podem requerer mais regularização

### Impacto da Taxa de Aprendizado:
- Taxa alta (LR=0.1): Convergência mais rápida, mas pode ser instável
- Taxa baixa (LR=0.01): Treinamento mais estável, mas convergência mais lenta

---

## Gráficos gerados

### Curvas: comparação de hidden sizes
![](mlp_hidden_compare_loss.png)

![](mlp_hidden_compare_acc.png)

### Comparação de learning rates (melhor modelo)
![](best_lr_compare_acc.png)

![](best_lr_compare_loss.png)

---

## Logs detalhados (treinamento por época)

```
Device: cpu
H=64 LR=0.1 Ep=1/10  train_loss=0.7371 train_acc=0.7397  val_loss=0.5701 val_acc=0.7825
H=64 LR=0.1 Ep=2/10  train_loss=0.5101 train_acc=0.8166  val_loss=0.5171 val_acc=0.8062
H=64 LR=0.1 Ep=3/10  train_loss=0.4643 train_acc=0.8334  val_loss=0.4973 val_acc=0.8122
H=64 LR=0.1 Ep=4/10  train_loss=0.4392 train_acc=0.8429  val_loss=0.4389 val_acc=0.8397
H=64 LR=0.1 Ep=5/10  train_loss=0.4194 train_acc=0.8505  val_loss=0.4363 val_acc=0.8413
H=64 LR=0.1 Ep=6/10  train_loss=0.4029 train_acc=0.8548  val_loss=0.4083 val_acc=0.8513
H=64 LR=0.1 Ep=7/10  train_loss=0.3899 train_acc=0.8615  val_loss=0.4597 val_acc=0.8250
H=64 LR=0.1 Ep=8/10  train_loss=0.3837 train_acc=0.8632  val_loss=0.4228 val_acc=0.8426
H=64 LR=0.1 Ep=9/10  train_loss=0.3707 train_acc=0.8667  val_loss=0.4464 val_acc=0.8349
H=64 LR=0.1 Ep=10/10  train_loss=0.3650 train_acc=0.8700  val_loss=0.3834 val_acc=0.8621
H=256 LR=0.1 Ep=1/10  train_loss=0.6871 train_acc=0.7592  val_loss=0.5675 val_acc=0.7850
H=256 LR=0.1 Ep=2/10  train_loss=0.4779 train_acc=0.8280  val_loss=0.5193 val_acc=0.8102
H=256 LR=0.1 Ep=3/10  train_loss=0.4317 train_acc=0.8454  val_loss=0.4425 val_acc=0.8402
H=256 LR=0.1 Ep=4/10  train_loss=0.4068 train_acc=0.8547  val_loss=0.4321 val_acc=0.8418
H=256 LR=0.1 Ep=5/10  train_loss=0.3880 train_acc=0.8603  val_loss=0.4090 val_acc=0.8505
H=256 LR=0.1 Ep=6/10  train_loss=0.3710 train_acc=0.8663  val_loss=0.4396 val_acc=0.8373
H=256 LR=0.1 Ep=7/10  train_loss=0.3578 train_acc=0.8708  val_loss=0.4114 val_acc=0.8481
H=256 LR=0.1 Ep=8/10  train_loss=0.3463 train_acc=0.8754  val_loss=0.3778 val_acc=0.8657
H=256 LR=0.1 Ep=9/10  train_loss=0.3354 train_acc=0.8793  val_loss=0.3705 val_acc=0.8638
H=256 LR=0.1 Ep=10/10  train_loss=0.3263 train_acc=0.8831  val_loss=0.3811 val_acc=0.8600
H=512 LR=0.1 Ep=1/10  train_loss=0.6628 train_acc=0.7653  val_loss=0.5577 val_acc=0.7885
H=512 LR=0.1 Ep=2/10  train_loss=0.4695 train_acc=0.8312  val_loss=0.6043 val_acc=0.7700
H=512 LR=0.1 Ep=3/10  train_loss=0.4248 train_acc=0.8476  val_loss=0.5031 val_acc=0.8170
H=512 LR=0.1 Ep=4/10  train_loss=0.3952 train_acc=0.8588  val_loss=0.4453 val_acc=0.8390
H=512 LR=0.1 Ep=5/10  train_loss=0.3771 train_acc=0.8628  val_loss=0.4081 val_acc=0.8513
H=512 LR=0.1 Ep=6/10  train_loss=0.3601 train_acc=0.8714  val_loss=0.4088 val_acc=0.8491
H=512 LR=0.1 Ep=7/10  train_loss=0.3469 train_acc=0.8748  val_loss=0.3819 val_acc=0.8614
H=512 LR=0.1 Ep=8/10  train_loss=0.3368 train_acc=0.8784  val_loss=0.3850 val_acc=0.8592
H=512 LR=0.1 Ep=9/10  train_loss=0.3268 train_acc=0.8821  val_loss=0.3981 val_acc=0.8471
H=512 LR=0.1 Ep=10/10  train_loss=0.3173 train_acc=0.8860  val_loss=0.3843 val_acc=0.8595
H=64 final val_acc=0.8621
H=256 final val_acc=0.8600
H=512 final val_acc=0.8595
Best hidden size by val accuracy: 64 val_acc=0.8621
Retraining best model with two learning rates for comparison:
H=64 LR=0.1 Ep=1/10  train_loss=0.7336 train_acc=0.7412  val_loss=0.5425 val_acc=0.7987
H=64 LR=0.1 Ep=2/10  train_loss=0.5115 train_acc=0.8171  val_loss=0.4849 val_acc=0.8238
H=64 LR=0.1 Ep=3/10  train_loss=0.4625 train_acc=0.8336  val_loss=0.4717 val_acc=0.8239
H=64 LR=0.1 Ep=4/10  train_loss=0.4357 train_acc=0.8433  val_loss=0.4405 val_acc=0.8393
H=64 LR=0.1 Ep=5/10  train_loss=0.4190 train_acc=0.8499  val_loss=0.4271 val_acc=0.8453
H=64 LR=0.1 Ep=6/10  train_loss=0.4045 train_acc=0.8555  val_loss=0.4058 val_acc=0.8554
H=64 LR=0.1 Ep=7/10  train_loss=0.3918 train_acc=0.8593  val_loss=0.4050 val_acc=0.8565
H=64 LR=0.1 Ep=8/10  train_loss=0.3829 train_acc=0.8638  val_loss=0.4255 val_acc=0.8483
H=64 LR=0.1 Ep=9/10  train_loss=0.3724 train_acc=0.8667  val_loss=0.3908 val_acc=0.8594
H=64 LR=0.1 Ep=10/10  train_loss=0.3661 train_acc=0.8686  val_loss=0.4160 val_acc=0.8539
H=64 LR=0.01 Ep=1/10  train_loss=1.3387 train_acc=0.5878  val_loss=0.8598 val_acc=0.7334
H=64 LR=0.01 Ep=2/10  train_loss=0.8092 train_acc=0.7234  val_loss=0.6973 val_acc=0.7590
H=64 LR=0.01 Ep=3/10  train_loss=0.7006 train_acc=0.7549  val_loss=0.6371 val_acc=0.7751
H=64 LR=0.01 Ep=4/10  train_loss=0.6486 train_acc=0.7705  val_loss=0.6005 val_acc=0.7883
H=64 LR=0.01 Ep=5/10  train_loss=0.6151 train_acc=0.7828  val_loss=0.5747 val_acc=0.7959
H=64 LR=0.01 Ep=6/10  train_loss=0.5871 train_acc=0.7937  val_loss=0.5554 val_acc=0.8017
H=64 LR=0.01 Ep=7/10  train_loss=0.5662 train_acc=0.7997  val_loss=0.5396 val_acc=0.8079
H=64 LR=0.01 Ep=8/10  train_loss=0.5509 train_acc=0.8057  val_loss=0.5291 val_acc=0.8104
H=64 LR=0.01 Ep=9/10  train_loss=0.5361 train_acc=0.8103  val_loss=0.5159 val_acc=0.8149
H=64 LR=0.01 Ep=10/10  train_loss=0.5244 train_acc=0.8147  val_loss=0.5078 val_acc=0.8179

Discussion:
1) Hidden size:
 - Smaller hidden layers (e.g., 64) may underfit: lower capacity, slower improvement in validation accuracy.
 - Medium (256) is often a good trade-off between capacity and generalization for FashionMNIST in this setup.
 - Very large (512) can sometimes overfit (train accuracy high but val accuracy not improving) or require more regularization/epochs.

2) Learning rate:
 - LR=0.1 (baseline) vs LR=0.01 (lower): Lower LR often trains more stably but may converge slower; higher LR can converge faster but may be unstable.

Please open the generated PNG files to inspect the learning curves in detail:
 - mlp_hidden_compare_loss.png, mlp_hidden_compare_acc.png, best_lr_compare_acc.png, best_lr_compare_loss.png
```


## Arquivos gerados
- mlp_hidden_compare_loss.png
- mlp_hidden_compare_acc.png
- best_lr_compare_acc.png
- best_lr_compare_loss.png
