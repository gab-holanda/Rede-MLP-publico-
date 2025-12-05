import numpy as np
from one_hot_mlp import *
from funcoes import *
import time
import os
import pickle

funcoes_ativacao = {
    'relu': (relu, relu_deriv),
    'tanh': (tanh, tanh_deriv),
    'sigmoid': (sigmoid, sigmoid_deriv),
    'leaky_relu': (leaky_relu, leaky_relu_deriv),
    'swish': (swish, swish_deriv),
    'elu': (elu, elu_deriv),
}

input_size = X_treino.shape[1]
output_size = y_treino.shape[1]

# Random Search
comecar_na_epoca = 1
n_configs = 50
epocas = 1000
paciencia = 5
melhor_config = None
resultados = []
seed = 42
t = 0  # contador de updates do Adam
np.random.seed(seed)
data_augmentation = 'não'

if aplicar_data_augmentation:
    data_augmentation = '90graus'

PASTA_RESULTADOS = r"sua_pasta_aqui"

configuracoes = gerar_configuracoes(n_configs=n_configs, input_size=input_size, output_size=output_size, funcoes_ativacao=funcoes_ativacao)

for idx, config in enumerate(configuracoes):
    
    criterio_parada = 'Epocas'
    print(f"\n Treinando configuração {idx+comecar_na_epoca}/{n_configs}: {config}")

    taxa = config['taxa']
    camadas = config['camadas']
    ativ_func, ativ_deriv = funcoes_ativacao[config['ativacao']]
    batch_size = config['batch_size']

    # Inicialização dos pesos
    pesos = []
    vieses = []

    for i in range(len(camadas) - 1): 
        fan_in = camadas[i]
        fan_out = camadas[i+1]

        if config['ativacao'] in ['sigmoid', 'tanh']:
            W = np.random.randn(fan_in, fan_out) * np.sqrt(1. / fan_in)  # Xavier normal
        else:
            W = np.random.randn(fan_in, fan_out) * np.sqrt(2. / fan_in)  # He normal

        b = np.random.randn(camadas[i+1])
        pesos.append(W)
        vieses.append(b)

    epocas_sem_melhora = 0
    menor_loss_valid = float('inf')

    start_time = time.time()  # começa a contar o tempo antes do loop

    # Inicialização fora do loop de treino, para cada camada i
    m_w = [np.zeros_like(p) for p in pesos]
    v_w = [np.zeros_like(p) for p in pesos]
    m_b = [np.zeros_like(b) for b in vieses]  # vieses devem estar definidos
    v_b = [np.zeros_like(b) for b in vieses]

    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8
    loss_treino_por_epoca = []
    loss_valid_por_epoca = []
    acc_treino_por_epoca = []
    acc_valid_por_epoca = []

    for epoch in range(epocas):

        indices = np.arange(len(X_treino))
        np.random.shuffle(indices)
        X_treino = X_treino[indices]
        y_treino = y_treino[indices]

        for i in range(0, len(X_treino), batch_size):
            X_batch = X_treino[i:i+batch_size]
            y_batch = y_treino[i:i+batch_size]

            ativacoes, zs = forward(X_batch, pesos, vieses, ativ_func)
            y_pred = ativacoes[-1]

            grad_pesos, grad_vieses = backward(ativacoes, zs, y_batch, pesos, ativ_deriv)

            t += 1  # contador para o bias-corrected do Adam
            pesos, vieses, m_w, v_w, m_b, v_b = adam_update(
                pesos, vieses, grad_pesos, grad_vieses, m_w, v_w, m_b, v_b, t, taxa
            )

        # Após todas as atualizações da época, calcule loss/acc:
        loss_treino = calcular_loss(X_treino, y_treino, pesos, vieses, ativ_func)
        loss_valid = calcular_loss(X_validacao, y_validacao, pesos, vieses, ativ_func)

        ativ_treino, _ = forward(X_treino, pesos, vieses, ativ_func)
        acc_treino = acuracia(ativ_treino[-1], y_treino)
        ativ_valid, _ = forward(X_validacao, pesos, vieses, ativ_func)
        acc_valid = acuracia(ativ_valid[-1], y_validacao)

        loss_treino_por_epoca.append(loss_treino)
        loss_valid_por_epoca.append(loss_valid)
        acc_treino_por_epoca.append(acc_treino)
        acc_valid_por_epoca.append(acc_valid)

        if loss_valid < menor_loss_valid:
            menor_loss_valid = loss_valid
            pesos_otimos = [p.copy() for p in pesos]
            vieses_otimos = [v.copy() for v in vieses]
            epocas_sem_melhora = 0
        else:
            epocas_sem_melhora += 1
            if epocas_sem_melhora >= paciencia:
                criterio_parada = 'Early Stopping'
                break

    end_time = time.time()  # finaliza a contagem depois do loop
    tempo_treinamento = end_time - start_time

    # Avaliação no teste para esta configuração
    ativ_teste, _ = forward(X_teste, pesos_otimos, vieses_otimos, ativ_func)
    y_pred = ativ_teste[-1]
    loss_teste = calcular_loss(X_teste, y_teste, pesos_otimos, vieses_otimos, ativ_func)
    acc_teste = acuracia(y_pred, y_teste)

    matriz = matriz_confusao(y_pred, y_teste, output_size)
    precisao_classes = precisao_por_classe(matriz)
    recall_classes = recall_por_classe(matriz)
    f1_classes = f1_score_por_classe(precisao_classes, recall_classes)
    f1_macro = f1_score_macro(f1_classes)


    if acc_teste >= 0.90: # Salvar apenas se a acurácia ficar maior ou igual a 90%
        epoca_menor_loss_treino = np.argmin(loss_treino_por_epoca) + 1

        salvar_experimento(
            idx=idx + comecar_na_epoca,
            config=config,
            pesos=pesos_otimos,
            vieses=vieses_otimos,
            acc=acc_teste,
            epocas=epoch + 1,
            tempo_treinamento=tempo_treinamento,
            matriz=matriz,
            precisao_classes=precisao_classes,
            recall_classes=recall_classes,              # NOVO
            f1_classes=f1_classes,                      # NOVO
            f1_macro=f1_macro,                          # NOVO
            PASTA_RESULTADOS=PASTA_RESULTADOS,
            comecar_na_epoca=comecar_na_epoca,
            criterio_parada=criterio_parada,
            loss_treino_final=loss_treino_por_epoca[-1],
            loss_valid_final=loss_valid_por_epoca[-1],
            loss_teste=loss_teste,
            epoca_menor_loss_treino=epoca_menor_loss_treino,
            resolucao=resolucao,
            batch_size=batch_size
        )


        plotar_graficos_treino(
            loss_treino=loss_treino_por_epoca,
            loss_valid=loss_valid_por_epoca,
            acc_treino=acc_treino_por_epoca,
            acc_valid=acc_valid_por_epoca,
            idx=idx,
            acc_teste=acc_teste,
            PASTA_RESULTADOS=PASTA_RESULTADOS,
            comecar_na_epoca=comecar_na_epoca,
        )


    # Converter matriz para string (linhas separadas por ';', valores separados por ',')
    matriz_str = ";".join([",".join(map(str, linha)) for linha in matriz])

    # Converter precisões para string separada por vírgulas
    precisao_str = ",".join([f"{p:.4f}" for p in precisao_classes])

    # Adicionar no dicionário resultados
    resultados.append({
        'config': config,
        'Parada': criterio_parada,
        'loss_teste': loss_teste,
        'loss_valid': loss_valid_por_epoca[-1],
        'loss_treino': loss_treino_por_epoca[-1],    
        'epocas': epoch + 1,
        'tempo_treinamento': tempo_treinamento,
        'acc_teste': acc_teste,
        'matriz_confusao': matriz_str,
        'precisao_classes': precisao_str,
        'recall_classes': ",".join([f"{r:.4f}" for r in recall_classes]),
        'f1_classes': ",".join([f"{f:.4f}" for f in f1_classes]),
        'f1_macro': f1_macro,
        'paciencia': paciencia,
        'otimizador': 'adam',
        'data_augmentation': data_augmentation,
        'batch_size': batch_size,
        'n_amostras_treino': len(X_treino),
        'n_amostras_teste': len(X_teste),
        'n_amostras_validacao': len(X_validacao),
        'seed': 42,
        'resolucao': resolucao,
    })

# salvar os resultados em um csv....:
salvar_resultados_pandas(resultados, PASTA_RESULTADOS, comecar_na_epoca=comecar_na_epoca)

# Exibição dos resultados (com tempo)
print("\n Resultados de todas as configurações:")
for i, r in enumerate(resultados):
    print(f"Configuração {i+1}:")
    print(f"  - Arquitetura: {r['config']['camadas']}")
    print(f"  - Ativação: {r['config']['ativacao']}")
    print(f"  - Taxa de aprendizado: {round(r['config']['taxa'], 5)}")
    print(f"  - Critério de parada: {r['Parada']}")
    print(f"  - Épocas treinadas: {r['epocas']}")
    print(f"  - Loss validação: {round(r['loss_valid'], 4)}")
    print(f"  - Loss teste: {round(r['loss_teste'], 4)}")
    print(f"  - Acurácia teste: {round(r['acc_teste']*100, 2)}%")
    print(f"  - Tempo de treinamento: {r['tempo_treinamento']:.2f} segundos")
    print("-" * 40)
