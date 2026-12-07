from pathlib import Path
from scipy.io import loadmat
import mediapipe as mp
import math
import json

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="models/face_landmarker.task"),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=2,
    output_facial_transformation_matrixes=True,
)

pasta = Path('data/AFLW2000-3D/AFLW2000')
arquivos = sorted(pasta.glob('*.mat'))
LIMITE = None


poses = []
descartadas = 0

with FaceLandmarker.create_from_options(options) as landmarker:
    for arquivo in arquivos[:LIMITE]:
        foto = arquivo.with_suffix('.jpg')
        
        #pose real(.mat); yaw com sinal trocado, conferido no passo 5.8
        mat = loadmat(arquivo)
        pitch_real = math.degrees(mat['Pose_Para'][0][0])
        yaw_real = -math.degrees(mat['Pose_Para'][0][1])
        roll_real = math.degrees(mat['Pose_Para'][0][2])

        # filtro dos artigos (passo 5.12): fora de ±99° a anotação não é confiável
        if abs(pitch_real) > 99 or abs(yaw_real) > 99 or abs(roll_real) > 99:
            descartadas += 1
            continue

        # nariz anotado: ponto 31 do padrão de 68 (posição 30, porque a contagem começa em 0)
        x_ref = mat['pt3d_68'][0][30]
        y_ref = mat['pt3d_68'][1][30]

        #pose medida (MediaPipe), igual ao 02
        mp_image = mp.Image.create_from_file(str(foto))
        result = landmarker.detect(mp_image)

        if result.face_landmarks:
            melhor = None
            menor_dist = None
            for i in range(len(result.face_landmarks)):
                nariz = result.face_landmarks[i][1]
                dist = math.hypot(nariz.x * mp_image.width - x_ref, nariz.y * mp_image.height - y_ref)
                if menor_dist is None or dist < menor_dist:
                    melhor = i
                    menor_dist = dist
            r = result.facial_transformation_matrixes[melhor][:3, :3]
            pitch_medido = -math.degrees(math.atan2(r[2, 1], r[2, 2]))
            yaw_medido = math.degrees(math.atan2(-r[2, 0], math.hypot(r[0, 0], r[1, 0])))
            roll_medido = -math.degrees(math.atan2(r[1, 0], r[0, 0]))

        else:
            pitch_medido = yaw_medido = roll_medido = None
        
        poses.append({
            'nome_arquivo': foto.name,
            'Pitch_real': pitch_real,
            'Yaw_real': yaw_real,
            'Roll_real': roll_real,
            'Pitch_medido': pitch_medido,
            'Yaw_medido': yaw_medido,
            'Roll_medido': roll_medido
        })

output = Path('data/benchmark_aflw2000.json')
with open(output,'w', encoding='utf-8') as f:
    json.dump({'descartadas': descartadas, 'poses': poses}, f, indent=2, ensure_ascii=False)
print(f'{len(poses)} poses salvas em {output}, {descartadas} descartadas')