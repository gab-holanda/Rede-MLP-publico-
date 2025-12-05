import os
from PIL import Image
import numpy as np
from collections import Counter

def imprimir_distribuicao(y, rotulos_severidade):
    vetor_para_classe = {tuple(v): k for k, v in rotulos_severidade.items()}
    classes = [vetor_para_classe[tuple(vetor)] for vetor in y]
    contagem = Counter(classes)
    for classe, qtd in contagem.items():
        print(f"{classe}: {qtd}")

def carregar_conjunto(nome_conjunto, data_augmentation=False):
    X, y = [], []
    for classe, vetor in rotulos_severidade.items():
        pasta = os.path.join(caminho_base, nome_conjunto, classe)
        if not os.path.exists(pasta): continue
        for arq in os.listdir(pasta):
            if arq.lower().endswith(('.png', '.jpg', '.jpeg')):
                img = Image.open(os.path.join(pasta, arq)).resize((resolucao, resolucao)).convert('L')
                img_array = np.array(img).astype(np.float32) / 255.0
                X.append(img_array.flatten())
                y.append(vetor)

                # Segurança extra: só aplica rotação se for o conjunto de treino
                if data_augmentation and nome_conjunto.lower() == "treino":
                    img_rotacionada = np.rot90(img_array, k=1)  # 90 graus
                    X.append(img_rotacionada.flatten())
                    y.append(vetor)
    return np.array(X), np.array(y)

caminho_base = r"sua_pasta_aqui"

aplicar_data_augmentation = True
resolucao = 64

# Detecta rótulos
pasta_treino = os.path.join(caminho_base, "treino")
pastas = sorted([p for p in os.listdir(pasta_treino) if os.path.isdir(os.path.join(pasta_treino, p))])
rotulos_severidade = {p.lower(): [1 if i == idx else 0 for i in range(len(pastas))] for idx, p in enumerate(pastas)}

# Carrega os conjuntos
X_treino, y_treino = carregar_conjunto("treino", data_augmentation=aplicar_data_augmentation)
X_validacao, y_validacao = carregar_conjunto("validacao")
X_teste, y_teste = carregar_conjunto("teste")

print('Shape X_treino: ', X_treino.shape)
print('Shape X_validacao: ', X_validacao.shape)
print('Shape X_teste: ', X_teste.shape)

# Exibe tamanhos e distribuições
for nome, X, y in [("Treino", X_treino, y_treino), ("Validação", X_validacao, y_validacao), ("Teste", X_teste, y_teste)]:
    print(f"\n{nome}: {X.shape[0]} imagens")
    imprimir_distribuicao(y, rotulos_severidade)
