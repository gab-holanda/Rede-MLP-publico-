import numpy as np
import pandas as pd
import os
import math
import pickle
import matplotlib.pyplot as plt

# 1. Selecionar aleatoriamente hiperparâmetros da rede neural:
def gerar_configuracoes(n_configs, input_size, output_size, funcoes_ativacao):
    ativacoes_disponiveis = list(funcoes_ativacao.keys())
    configuracoes = []
    for _ in range(n_configs):
        n_camadas = np.random.randint(1, 5)
        camadas_ocultas = [np.random.choice([2, 8, 16, 32, 64, 128, 256]) for _ in range(n_camadas)]
        taxa_aprendizado = np.random.choice([0.1, 0.01, 0.001, 0.0001, 0.00001])
        func_ativacao = np.random.choice(ativacoes_disponiveis)
        camadas = [input_size] + camadas_ocultas + [output_size]
        batch_size = np.random.choice([1, 8, 16, 32, 64, 128])
        configuracoes.append({
            'taxa': taxa_aprendizado,
            'camadas': camadas,
            'ativacao': func_ativacao,
            'batch_size': batch_size,
        })
    return configuracoes

# 2. Funções de ativações utilizadas:

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def elu(x, alpha=1.0):
    return np.where(x > 0, x, alpha * (np.exp(x) - 1))

def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

def swish(x):
    return x * sigmoid(x)

# 3. Derivadas das fuunções de ativação (olhar tópico 1): 

def tanh_deriv(x):
    return 1 - np.tanh(x) ** 2

def leaky_relu_deriv(x, alpha=0.01):
    return np.where(x > 0, 1.0, alpha)

def swish_deriv(x):
    s = sigmoid(x)
    return s * (1 + x * (1 - s))

def elu_deriv(x, alpha=1.0):
    return np.where(x > 0, 1, alpha * np.exp(x))

def sigmoid_deriv(x):
    s = sigmoid(x)
    return s * (1 - s)

def relu_deriv(x):
    return (x > 0).astype(float)

# 4. Função de Ativação da camada de saída:
def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

# 5 Estrutura da Rede MLP:

# 5.1 forward
def forward(X, pesos, vieses, ativ_func):
    ativacoes = [X]
    zs = []
    for i in range(len(pesos) - 1):
        z = np.dot(ativacoes[-1], pesos[i]) + vieses[i]
        a = ativ_func(z)
        zs.append(z)
        ativacoes.append(a)
    # Saída com softmax (mantida)
    z = np.dot(ativacoes[-1], pesos[-1]) + vieses[-1]
    a = softmax(z)
    zs.append(z)
    ativacoes.append(a)
    return ativacoes, zs

# 5.2 Backpropagation:
def backward(ativacoes, zs, y_true, pesos, ativ_deriv):
    grad_pesos = [None] * len(pesos)
    grad_vieses = [None] * len(pesos)
    m = y_true.shape[0]

    # Erro na saída (softmax + cross-entropy)
    delta = ativacoes[-1] - y_true

    for i in reversed(range(len(pesos))):
        grad_pesos[i] = np.dot(ativacoes[i].T, delta) / m
        grad_vieses[i] = np.mean(delta, axis=0)

        if i > 0:
            da = np.dot(delta, pesos[i].T)
            dz = da * ativ_deriv(zs[i-1])
            delta = dz

    return grad_pesos, grad_vieses

def calcular_loss(X, y, pesos, vieses, ativ_func):
    ativacoes, _ = forward(X, pesos, vieses, ativ_func)
    y_pred = ativacoes[-1]
    loss = -np.mean(np.sum(y * np.log(y_pred + 1e-15), axis=1))
    return round(loss, 5)

def atualiza_pesos(pesos, vieses, grad_pesos, grad_vieses, taxa):
    for i in range(len(pesos)):
        pesos[i] -= taxa * grad_pesos[i]
        vieses[i] -= taxa * grad_vieses[i]
    return pesos, vieses

def adam_update(pesos, vieses, grad_pesos, grad_vieses, m_w, v_w, m_b, v_b, t, 
                taxa, beta1=0.9, beta2=0.999, epsilon=1e-8):
    for i in range(len(pesos)):
        # Atualiza momentos para pesos
        m_w[i] = beta1 * m_w[i] + (1 - beta1) * grad_pesos[i]
        v_w[i] = beta2 * v_w[i] + (1 - beta2) * (grad_pesos[i] ** 2)

        # Correção de viés
        m_w_corr = m_w[i] / (1 - beta1 ** t)
        v_w_corr = v_w[i] / (1 - beta2 ** t)

        # Atualiza pesos
        pesos[i] -= taxa * m_w_corr / (np.sqrt(v_w_corr) + epsilon)

        # Atualiza momentos para vieses
        m_b[i] = beta1 * m_b[i] + (1 - beta1) * grad_vieses[i]
        v_b[i] = beta2 * v_b[i] + (1 - beta2) * (grad_vieses[i] ** 2)

        m_b_corr = m_b[i] / (1 - beta1 ** t)
        v_b_corr = v_b[i] / (1 - beta2 ** t)

        # Atualiza vieses
        vieses[i] -= taxa * m_b_corr / (np.sqrt(v_b_corr) + epsilon)

    return pesos, vieses, m_w, v_w, m_b, v_b

# 6. Métricas para avaliar o desempenho da Rede MLP:

def acuracia(y_pred, y_teste):
    acertos = np.sum(np.argmax(y_pred, axis=1) == np.argmax(y_teste, axis=1))
    return acertos / len(y_teste)

def matriz_confusao(y_pred, y_teste, num_classes):
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_teste, axis=1)

    matriz = np.zeros((num_classes, num_classes), dtype=int)

    for t, p in zip(y_true_classes, y_pred_classes):
        matriz[t, p] += 1

    return matriz

def precisao_por_classe(matriz_confusao):
    precisao = []
    for i in range(matriz_confusao.shape[0]):
        total_preditos_para_classe = np.sum(matriz_confusao[:, i])
        if total_preditos_para_classe == 0:
            precisao.append(0.0)
        else:
            precisao.append(matriz_confusao[i, i] / total_preditos_para_classe)
    return np.array(precisao)

def recall_por_classe(matriz_confusao):
    recall = []
    for i in range(matriz_confusao.shape[0]):
        total_reais_da_classe = np.sum(matriz_confusao[i, :])
        if total_reais_da_classe == 0:
            recall.append(0.0)
        else:
            recall.append(matriz_confusao[i, i] / total_reais_da_classe)
    return np.array(recall)

def f1_score_por_classe(precisao, recall):
    f1 = []
    for p, r in zip(precisao, recall):
        if p + r == 0:
            f1.append(0.0)
        else:
            f1.append(2 * (p * r) / (p + r))
    return np.array(f1)

def f1_score_macro(f1_por_classe):
    return np.mean(f1_por_classe)

# 7. Coisas espefificas do TCC: 

# 7.1 Salvar os resultados em uma planilha:
def salvar_resultados_pandas(resultados, PASTA_RESULTADOS, nome_arquivo='resultados_mlp.csv', comecar_na_epoca=0):
    import pandas as pd
    caminho_completo = os.path.join(PASTA_RESULTADOS, nome_arquivo)

    linhas = []
    for i, r in enumerate(resultados):
        config = r['config']
        linha = {
            'Experimento': i + comecar_na_epoca,
            'Arquitetura': "-".join(map(str, [int(n) for n in config['camadas']])),
            'Ativacao': config['ativacao'],
            'TaxaAprendizado': round(float(config['taxa']), 5),
            'CriterioParada': r['Parada'],
            'EpocasTreinadas': r['epocas'],
            'LossValidacao': round(r['loss_valid'], 4),
            'LossTeste': round(r['loss_teste'], 4),
            'MenorLossTreinamento': round(r['loss_treino'], 4),
            'EpocaMenorTreinamento': r.get('epoca_menor_loss_treino', r['epocas']),
            'AcuraciaTeste (%)': round(r['acc_teste'] * 100, 2),
            'TempoTreinamento (s)': round(r['tempo_treinamento'], 2),
            'MatrizConfusao': r['matriz_confusao'],
            'PrecisaoClasses': r['precisao_classes'],
            'RecallClasses': r.get('recall_classes', ''),
            'F1Classes': r.get('f1_classes', ''),
            'F1Macro': round(r.get('f1_macro', 0.0), 4),
            'Paciencia': r['paciencia'],
            'Otimizador': r['otimizador'],
            'DataAugmentation': r['data_augmentation'],
            'BatchSize': r['batch_size'],
            'N_Treino': r['n_amostras_treino'],
            'N_Teste': r['n_amostras_teste'],
            'N_Validacao': r['n_amostras_validacao'],
            'Seed': r['seed'],
            'Resolucao': r['resolucao']
        }
        linhas.append(linha)

    df = pd.DataFrame(linhas)
    df.to_csv(caminho_completo, index=False, sep=';', encoding='utf-8-sig')
    print(f"CSV salvo com sucesso: {caminho_completo}")

# 7.2 Salvar o experimento:
def salvar_experimento(
    idx, config, pesos, vieses, acc, epocas, tempo_treinamento, matriz, precisao_classes,
    recall_classes, f1_classes, f1_macro,  # novos
    PASTA_RESULTADOS, comecar_na_epoca, criterio_parada,
    loss_treino_final, loss_valid_final, loss_teste,
    epoca_menor_loss_treino, resolucao, batch_size
):


    os.makedirs(PASTA_RESULTADOS, exist_ok=True)

    camadas_str = "-".join(map(str, config['camadas']))
    nome_arquivo = f"exp_{idx+1:04d}_acc_{int(acc*100)}_{camadas_str}.pkl"
    caminho_completo = os.path.join(PASTA_RESULTADOS, nome_arquivo)

    experimento = {
        'idx': idx + comecar_na_epoca,
        'config': {
            'camadas': [int(c) for c in config['camadas']],
            'ativacao': config['ativacao'],
            'taxa_aprendizado': float(config['taxa']),
            'otimizador': 'adam',
            'batch_size': batch_size,
            'criterio_parada': criterio_parada,
            'resolucao': resolucao,
        },
        'pesos': pesos,
        'vieses': vieses,
        'acc_teste': acc,
        'epocas': epocas,
        'tempo_treinamento': tempo_treinamento,
        'loss_teste': loss_teste,
        'loss_treino_final': loss_treino_final,
        'loss_valid_final': loss_valid_final,
        'epoca_menor_loss_treino': epoca_menor_loss_treino,
        'matriz_confusao': matriz,
        'precisao_classes': precisao_classes,
        'recall_classes': recall_classes,     # novo
        'f1_classes': f1_classes,             # novo
        'f1_macro': f1_macro                  # novo
    }


    with open(caminho_completo, 'wb') as f:
        pickle.dump(experimento, f)

# 7.3 Criar gráficos:
def plotar_graficos_treino(
    loss_treino, loss_valid, acc_treino, acc_valid,
    idx, acc_teste, PASTA_RESULTADOS, comecar_na_epoca=0
):

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))

    # Loss
    axs[0].plot(loss_treino, label='Treino')
    axs[0].plot(loss_valid, label='Validação')
    axs[0].set_title('Loss por Época')
    axs[0].set_xlabel('Épocas')
    axs[0].set_ylabel('Loss')
    axs[0].legend()

    # Acurácia
    axs[1].plot(acc_treino, label='Treino')
    axs[1].plot(acc_valid, label='Validação')
    axs[1].set_title('Acurácia por Época')
    axs[1].set_xlabel('Épocas')
    axs[1].set_ylabel('Acurácia')
    axs[1].legend()

    plt.tight_layout()

    nome_figura = f"experimento_{idx+comecar_na_epoca}_acc_{acc_teste:.4f}.png"
    caminho_figura = os.path.join(PASTA_RESULTADOS, nome_figura)

    plt.savefig(caminho_figura)
    plt.close()


