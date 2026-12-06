from pathlib import Path
from scipy.io import loadmat
import mediapipe as mp
import math

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="models/face_landmarker.task"),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1,
    output_facial_transformation_matrixes=True,
)

pasta = Path('data/AFLW2000-3D/AFLW2000')
arquivos = sorted(pasta.glob('*.mat'))
LIMITE = 20


poses = []


with FaceLandmarker.create_from_options(options) as landmarker:
    for arquivo in arquivos[:LIMITE]:
        foto = arquivo.with_suffix('.jpg')
        
        #pose real(.mat); yaw com sinal trocado, conferido no passo 5.8
        mat = loadmat(arquivo)
        pitch_real = math.degrees(mat['Pose_Para'][0][0])
        yaw_real = -math.degrees(mat['Pose_Para'][0][1])
        roll_real = math.degrees(mat['Pose_Para'][0][2])

        #pose medida (MediaPipe), igual ao 02
        mp_image = mp.Image.create_from_file(str(foto))
        result = landmarker.detect(mp_image)

        if result.face_landmarks:
            r = result.facial_transformation_matrixes[0][:3, :3]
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
print(*poses, sep='\n')
