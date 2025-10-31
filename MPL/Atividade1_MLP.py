# Atividade 1 - Perceptron Multicamadas (MLP) com PyTorch
import os
import math
import copy
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------
# Configurações do Experimento
# ---------------------------
# Hiperparâmetros básicos
BATCH_SIZE = 256  # Tamanho do lote de dados processado em cada iteração
EPOCHS = 10       # Número de épocas de treinamento
# Detecta se GPU está disponível, senão usa CPU
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# Coletor de logs: todas as mensagens serão escritas neste array e, ao final,
# exportadas para um arquivo Markdown (Resultados.md).
log_lines = []
log_lines.append(f'Device: {DEVICE}')

# Configurações do experimento
HIDDEN_SIZES = [64, 256, 512]  # Diferentes tamanhos de camada oculta para comparação
BASE_LR = 0.1                  # Taxa de aprendizado base
ALT_LR = 0.01                  # Taxa de aprendizado alternativa (mais baixa) para comparação

# For Windows compatibility
NUM_WORKERS = 0 if os.name == 'nt' else 2

# ---------------------------
# Data
# ---------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_ds = datasets.FashionMNIST(root='data', train=True, download=True, transform=transform)
test_ds = datasets.FashionMNIST(root='data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
val_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

INPUT_DIM = 28 * 28
NUM_CLASSES = 10

# ---------------------------
# Definição do Modelo MLP
# ---------------------------
class MLP(nn.Module):
    """
    Implementação do Perceptron Multicamadas (MLP) com uma camada oculta.
    
    Arquitetura:
    1. Flatten: transforma a imagem 28x28 em um vetor de 784 elementos
    2. Camada Linear: INPUT_DIM (784) -> num_hiddens neurônios
    3. ReLU: função de ativação não-linear
    4. Dropout: regularização para prevenir overfitting (20% de dropout)
    5. Camada Linear: num_hiddens -> NUM_CLASSES (10 classes)
    """
    def __init__(self, num_hiddens):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),               # Transforma imagem 2D em vetor 1D
            nn.Linear(INPUT_DIM, num_hiddens),  # Primeira camada densa
            nn.ReLU(),                 # Ativação não-linear
            nn.Dropout(0.2),           # Regularização
            nn.Linear(num_hiddens, NUM_CLASSES)  # Camada de saída
        )

    def forward(self, x):
        return self.net(x)

# ---------------------------
# Funções Auxiliares para Treinamento e Avaliação
# ---------------------------

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    print("inicia treinamento one_epoch")
    """
    Treina o modelo por uma época completa.
    
    Parâmetros:
    - model: modelo PyTorch a ser treinado
    - dataloader: carregador de dados de treinamento
    - criterion: função de perda (CrossEntropyLoss)
    - optimizer: otimizador (SGD)
    - device: dispositivo onde o modelo está (CPU/GPU)
    
    Retorna:
    - loss média da época
    - acurácia média da época
    """
    model.train()  # Modo de treinamento
    running_loss = 0.0
    correct = 0
    total = 0
    for xb, yb in dataloader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * xb.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == yb).sum().item()
        total += xb.size(0)
    return running_loss / total, correct / total


def evaluate(model, dataloader, criterion, device):
    print("inicia avaliação do modelo")
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in dataloader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            running_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += xb.size(0)
    return running_loss / total, correct / total


def run_experiment(num_hiddens, lr, epochs=EPOCHS, device=DEVICE):
    print("inicia experimento")
    
    model = MLP(num_hiddens).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    for ep in range(1, epochs+1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        history['train_loss'].append(tr_loss)
        history['train_acc'].append(tr_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        #log_lines
        log_lines.append(f'H={num_hiddens} LR={lr} Ep={ep}/{epochs}  train_loss={tr_loss:.4f} train_acc={tr_acc:.4f}  val_loss={val_loss:.4f} val_acc={val_acc:.4f}')
    return model, history



def plot_histories(all_results, out_prefix='mlp'):
    print("inicia graficos de históricos")
    
    # Loss plot
    plt.figure(figsize=(12,5))
    for h, data in all_results.items():
        epochs = range(1, len(data['history']['train_loss'])+1)
        plt.plot(epochs, data['history']['train_loss'], label=f'Train loss H={h}')
        plt.plot(epochs, data['history']['val_loss'], '--', label=f'Val loss H={h}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Train and Validation Loss for different hidden sizes')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{out_prefix}_loss.png')
    plt.show()

    # Accuracy plot
    plt.figure(figsize=(12,5))
    for h, data in all_results.items():
        epochs = range(1, len(data['history']['train_acc'])+1)
        plt.plot(epochs, data['history']['train_acc'], label=f'Train acc H={h}')
        plt.plot(epochs, data['history']['val_acc'], '--', label=f'Val acc H={h}')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Train and Validation Accuracy for different hidden sizes')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{out_prefix}_acc.png')
    plt.show()

if __name__ == '__main__':

    # Execução dos experimentos principais
    all_results = {}
    for h in HIDDEN_SIZES:
        model, hist = run_experiment(h, BASE_LR)
        all_results[h] = {'model': model, 'history': hist}

    # Gera e salva os gráficos comparativos
    plot_histories({h: {'history': all_results[h]['history']} for h in all_results}, out_prefix='mlp_hidden_compare')

    # Seleciona o melhor modelo pela última acurácia de validação
    best_h = None
    best_val_acc = -1.0
    for h, data in all_results.items():
        val_acc = data['history']['val_acc'][-1]
        log_lines.append(f'H={h} final val_acc={val_acc:.4f}')
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_h = h

    log_lines.append(f'Best hidden size by val accuracy: {best_h} val_acc={best_val_acc:.4f}')

    # Re-treina o melhor modelo com duas taxas de aprendizado para comparação
    log_lines.append('Retraining best model with two learning rates for comparison:')
    model_base, hist_base = run_experiment(best_h, BASE_LR)
    model_alt, hist_alt = run_experiment(best_h, ALT_LR)

    # Plot comparison entre taxas de aprendizado
    
    plt.figure(figsize=(12,5))
    epochs = range(1, len(hist_base['val_acc'])+1)
    plt.plot(epochs, hist_base['val_acc'], label=f'Val acc LR={BASE_LR}')
    plt.plot(epochs, hist_alt['val_acc'], '--', label=f'Val acc LR={ALT_LR}')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy')
    plt.title(f'Validation Accuracy comparison for best model H={best_h}')
    plt.legend()
    plt.tight_layout()
    plt.savefig('best_lr_compare_acc.png')

    plt.figure(figsize=(12,5))
    epochs = range(1, len(hist_base['val_loss'])+1)
    plt.plot(epochs, hist_base['val_loss'], label=f'Val loss LR={BASE_LR}')
    plt.plot(epochs, hist_alt['val_loss'], '--', label=f'Val loss LR={ALT_LR}')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Loss')
    plt.title(f'Validation Loss comparison for best model H={best_h}')
    plt.legend()
    plt.tight_layout()
    plt.savefig('best_lr_compare_loss.png')

    # Adiciona a discussão e instruções finais ao log
    
    log_lines.append('\nDiscussion:')
    log_lines.append('1) Hidden size:')
    log_lines.append(' - Smaller hidden layers (e.g., 64) may underfit: lower capacity, slower improvement in validation accuracy.')
    log_lines.append(' - Medium (256) is often a good trade-off between capacity and generalization for FashionMNIST in this setup.')
    log_lines.append(' - Very large (512) can sometimes overfit (train accuracy high but val accuracy not improving) or require more regularization/epochs.')
    log_lines.append('\n2) Learning rate:')
    log_lines.append(f' - LR={BASE_LR} (baseline) vs LR={ALT_LR} (lower): Lower LR often trains more stably but may converge slower; higher LR can converge faster but may be unstable.')
    log_lines.append('\nPlease open the generated PNG files to inspect the learning curves in detail:')
    log_lines.append(' - mlp_hidden_compare_loss.png, mlp_hidden_compare_acc.png, best_lr_compare_acc.png, best_lr_compare_loss.png')

    def format_training_results(log_lines):
        """Formata os resultados do treinamento em tabelas markdown.

        Usa regex para extrair H, LR, epoch, train_loss, train_acc, val_loss, val_acc
        de cada linha de log com formato conhecido. Ignora linhas que não casem.
        """
        import re

        # regex para capturar tokens como H=64 LR=0.1 Ep=1/10 train_loss=0.7395 train_acc=0.7408 val_loss=0.5252 val_acc=0.8146
        pattern = re.compile(r"H=(?P<h>\d+)\s+LR=(?P<lr>[0-9.]+)\s+Ep=(?P<ep>\d+)/(?:\d+)\s+train_loss=(?P<tr_loss>[0-9.]+)\s+train_acc=(?P<tr_acc>[0-9.]+)\s+val_loss=(?P<val_loss>[0-9.]+)\s+val_acc=(?P<val_acc>[0-9.]+)")

        tables = {}

        for line in log_lines:
            if not line or line.strip() == "":
                continue
            m = pattern.search(line)
            if not m:
                # não é uma linha de época -> ignora
                continue
            h = m.group('h')
            lr = m.group('lr')
            config = f"H={h} LR={lr}"
            ep = m.group('ep')
            tr_loss = m.group('tr_loss')
            tr_acc = m.group('tr_acc')
            val_loss = m.group('val_loss')
            val_acc = m.group('val_acc')

            tables.setdefault(config, []).append([ep, tr_loss, tr_acc, val_loss, val_acc])

        # Formata todas as tabelas em markdown
        headers = ["Época", "Train Loss", "Train Acc", "Val Loss", "Val Acc"]
        markdown_tables = []
        for config, rows in tables.items():
            table = f"\n### Configuração: {config}\n\n"
            table += "| " + " | ".join(headers) + " |\n"
            table += "|" + "|".join(["---" for _ in headers]) + "|\n"
            for row in rows:
                table += "| " + " | ".join(row) + " |\n"
            markdown_tables.append(table)

        return "\n".join(markdown_tables)

    # Ao final, escreve tudo em um arquivo Markdown
    results_path = os.path.join(os.path.dirname(__file__), 'Resultados.md')
    from datetime import datetime
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # Formata os resultados em tabelas
    formatted_results = format_training_results(log_lines)
    print("inicia formatação dos resultados do treinamento")
    with open(results_path, 'w') as f:
        f.write(f'# Resultados do Experimento MLP\n')
        f.write(f'Data de execução: {now}\n\n')
        
        # Adiciona as tabelas de resultados
        f.write('## Resultados do Treinamento\n')
        f.write(formatted_results)
        
        f.write('\n## Gráficos Gerados\n\n')
        f.write('### Comparação de Tamanhos da Camada Oculta\n')
        f.write('![Comparação de Loss](mlp_hidden_compare_loss.png)\n')
        f.write('![Comparação de Acurácia](mlp_hidden_compare_acc.png)\n\n')
        
        f.write('### Comparação de Taxas de Aprendizado\n')
        f.write('![Comparação de Loss - LR](best_lr_compare_loss.png)\n')
        f.write('![Comparação de Acurácia - LR](best_lr_compare_acc.png)\n\n')

    # Estatísticas da comparação de taxas de aprendizado (melhor modelo)
    def summarize_history(hist):
        best_val_acc = max(hist['val_acc'])
        best_epoch = hist['val_acc'].index(best_val_acc) + 1
        final_val_acc = hist['val_acc'][-1]
        final_val_loss = hist['val_loss'][-1]
        return {'best_val_acc': best_val_acc, 'best_epoch': best_epoch, 'final_val_acc': final_val_acc, 'final_val_loss': final_val_loss}

    hist_base_sum = summarize_history(hist_base)
    hist_alt_sum = summarize_history(hist_alt)

    print("inicia discussão do modelo")

    with open(results_path, 'w', encoding='utf-8') as f:
        f.write(f'# Resultados do Experimento MLP - FashionMNIST\n')
        f.write(f'> Gerado em: {now}\n\n')

        f.write('## Configurações\n')
        f.write(f'- Batch size: {BATCH_SIZE}\n')
        f.write(f'- Épocas: {EPOCHS}\n')
        f.write(f'- Hidden sizes testados: {HIDDEN_SIZES}\n')
        f.write(f'- Taxas de aprendizado comparadas: base={BASE_LR}, alt={ALT_LR}\n')
        f.write(f'- Device: {DEVICE}\n\n')
        # Add the discussion section
        f.write('\n## Discussão\n\n')
        f.write('### Impacto do Tamanho da Camada Oculta:\n')
        f.write('- Camadas menores (64 neurônios): Podem ter capacidade limitada, resultando em underfitting\n')
        f.write('- Camadas médias (256 neurônios): Geralmente oferecem bom equilíbrio entre capacidade e generalização\n')
        f.write('- Camadas grandes (512 neurônios): Maior capacidade, mas podem requerer mais regularização\n\n')
        
        f.write('### Impacto da Taxa de Aprendizado:\n')
        f.write(f'- Taxa alta (LR={BASE_LR}): Convergência mais rápida, mas pode ser instável\n')
        f.write(f'- Taxa baixa (LR={ALT_LR}): Treinamento mais estável, mas convergência mais lenta\n')

        f.write('\n---\n\n')
        f.write('## Gráficos gerados\n')
        # Embute as imagens geradas (se visualizador suportar imagens locais)
        f.write('\n### Curvas: comparação de hidden sizes\n')
        f.write('![](mlp_hidden_compare_loss.png)\n\n')
        f.write('![](mlp_hidden_compare_acc.png)\n\n')
        f.write('### Comparação de learning rates (melhor modelo)\n')
        f.write('![](best_lr_compare_acc.png)\n\n')
        f.write('![](best_lr_compare_loss.png)\n\n')

        f.write('---\n\n')
        f.write('## Logs detalhados (treinamento por época)\n\n')
        f.write('```\n')
        for line in log_lines:
            f.write(line + '\n')
        f.write('```\n\n')
        f.write('\n## Arquivos gerados\n')
        f.write('- mlp_hidden_compare_loss.png\n')
        f.write('- mlp_hidden_compare_acc.png\n')
        f.write('- best_lr_compare_acc.png\n')
        f.write('- best_lr_compare_loss.png\n')
    # Indica local do arquivo de resultados no log também
    log_lines.append(f'Resultados salvos em: {results_path}')
    print("Fim da execução. Resultados escritos em 'Resultados.md'.")
