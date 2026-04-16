import cv2

# 1. Carrega o detector de faces (Usando o truque infalível novamente)
caminho_xml = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
detector_face = cv2.CascadeClassifier(caminho_xml)

# 2. Carrega o reconhecedor e o seu modelo treinado
reconhecedor = cv2.face.LBPHFaceRecognizer_create()
reconhecedor.read("Modelos/classificadorLBPH.yml")

# 3. Dicionário de nomes (Mapeia o ID que salvamos para o seu nome real)
# Deixei o ID 2 pronto para quando você for fazer com a sua dupla!
nomes = {
    1: "Izak",
    2: "Larissa" 
}

# 4. Inicia a webcam
camera = cv2.VideoCapture(0)
font = cv2.FONT_HERSHEY_COMPLEX_SMALL

print("Iniciando reconhecimento... Pressione 'Q' na janela do vídeo para sair.")

while True:
    sucesso, imagem = camera.read()
    if not sucesso:
        print("Erro: Não consegui acessar a webcam.")
        break

    imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    
    # Detecta os rostos na tela
    faces_detectadas = detector_face.detectMultiScale(imagem_cinza, scaleFactor=1.5, minSize=(100, 100))

    for (x, y, w, h) in faces_detectadas:
        # Pega apenas a região do rosto e tenta adivinhar de quem é
        rosto_capturado = imagem_cinza[y:y + h, x:x + w]
        id_previsto, confianca = reconhecedor.predict(rosto_capturado)
        
        # O algoritmo LBPH calcula a "distância". 
        # Quanto mais próximo de zero, mais parecido com as fotos de treino.
        if confianca < 70: # Ajuste esse valor se estiver muito rigoroso ou muito solto
            nome = nomes.get(id_previsto, "Desconhecido")
            # Convertendo a confiança para uma "porcentagem" para ficar bonito na tela
            precisao = round(100 - confianca) 
            texto = f"{nome} - {precisao}%"
            cor = (0, 255, 0) # Verde se reconhecer
        else:
            nome = "Desconhecido"
            texto = f"{nome}"
            cor = (0, 0, 255) # Vermelho se não reconhecer

        # Desenha o retângulo ao redor do rosto e escreve o nome
        cv2.rectangle(imagem, (x, y), (x + w, y + h), cor, 2)
        cv2.putText(imagem, texto, (x, y + (h + 30)), font, 1.2, cor, 2)

    cv2.imshow("Reconhecimento Facial (Aperte 'Q' para sair)", imagem)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()