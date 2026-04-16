import cv2
import os
import numpy as np
from PIL import Image

# 1. Caminhos do seu projeto
path_rostos = 'Rostos'
path_modelo_salvar = 'Modelos/classificadorLBPH.yml'

# 2. TRUQUE INFALÍVEL: Pega o XML direto da instalação do OpenCV!
caminho_xml = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
detector_face = cv2.CascadeClassifier(caminho_xml)

# 3. Inicializa o reconhecedor LBPH
reconhecedor = cv2.face.LBPHFaceRecognizer_create()

def get_imagens_com_id():
    faces = []
    ids = []
    
    # Percorre todas as pastas dentro de 'Rostos'
    for root, dirs, files in os.walk(path_rostos):
        for file in files:
            # Pega apenas arquivos de imagem
            if file.endswith("jpg") or file.endswith("png"):
                caminho_completo = os.path.join(root, file)
                
                # Abre a imagem, converte para escala de cinza e matriz numpy
                imagem_face = Image.open(caminho_completo).convert('L')
                imagem_np = np.array(imagem_face, 'uint8')
                
                # Extrai o ID do nome do arquivo (ex: user.1.15.jpg -> pega o 1)
                try:
                    # O ID é a segunda parte do nome do arquivo, separado por pontos
                    id_extraido = int(file.split('.')[1])
                    
                    # Detecta a face na foto para garantir que estamos treinando apenas o rosto
                    faces_detectadas = detector_face.detectMultiScale(imagem_np)
                    
                    for (x, y, w, h) in faces_detectadas:
                        faces.append(imagem_np[y:y+h, x:x+w])
                        ids.append(id_extraido)
                except Exception as e:
                    print(f"Erro ao processar arquivo {file}: {e}")
                    
    return np.array(ids), faces

print("Iniciando o treinamento. Isso pode levar alguns segundos...")
ids, faces = get_imagens_com_id()

if len(faces) > 0:
    print(f"Foram encontradas {len(faces)} faces para treinamento.")
    reconhecedor.train(faces, ids)
    reconhecedor.write(path_modelo_salvar)
    print(f"Sucesso! Modelo treinado com {len(set(ids))} pessoa(s) e salvo em: {path_modelo_salvar}")
else:
    print("Erro: Nenhuma imagem encontrada para treinamento. Verifique a pasta 'Rostos'.")