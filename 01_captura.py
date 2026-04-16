import cv2
import os

# CONFIGURAÇÃO: Altere aqui para cada pessoa
id_pessoa = 1  # 1 para você (Izak)
nome_pasta = "Izak" # Nome exato da pasta dentro de 'Rostos'
total_fotos = 30 # quantidade de fotos

# TRUQUE INFALÍVEL: Pega o XML direto da instalação do OpenCV!
caminho_xml = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
detector = cv2.CascadeClassifier(caminho_xml)

camera = cv2.VideoCapture(0)
amostra = 1

print(f"Liguei a câmera! Capturando fotos para o ID {id_pessoa} na pasta {nome_pasta}...")

while True:
    sucesso, imagem = camera.read()
    if not sucesso:
        print("Erro: Não consegui acessar a webcam.")
        break

    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(cinza, scaleFactor=1.5, minNeighbors=5)

    for (x, y, w, h) in faces:
        cv2.rectangle(imagem, (x, y), (x + w, y + h), (0, 0, 255), 2)
        
        # Pressione 'C' no teclado para capturar a foto
        if cv2.waitKey(1) & 0xFF == ord('c'):
            face_recortada = cinza[y:y + h, x:x + w]
            face_redimensionada = cv2.resize(face_recortada, (200, 200))
            
            caminho = f"Rostos/{nome_pasta}/user.{id_pessoa}.{amostra}.jpg"
            cv2.imwrite(caminho, face_redimensionada)
            print(f"[Foto {amostra} de {total_fotos}] salva com sucesso!")
            amostra += 1

    cv2.imshow("Captura de Rosto - Pressione 'C' para fotografar ou 'Q' para sair", imagem)

    # Para quando atingir o limite de fotos ou pressionar 'Q'
    if amostra > total_fotos or cv2.waitKey(1) & 0xFF == ord('q'):
        break

print("Captura finalizada!")
camera.release()
cv2.destroyAllWindows()