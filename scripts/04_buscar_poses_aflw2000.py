from pathlib import Path
from scipy.io import loadmat
import math

pasta = Path('data/AFLW2000-3D/AFLW2000')

arquivos = sorted(pasta.glob('*.mat'))


poses = []

for arquivo in arquivos:
    mat = loadmat(arquivo)
    pitch = math.degrees(mat['Pose_Para'][0][0])
    yaw = math.degrees(mat['Pose_Para'][0][1])
    roll = math.degrees(mat['Pose_Para'][0][2])
    pose ={
        'nome_arquivo': arquivo.name,
        'Pitch': pitch,
        'Yaw': yaw,
        'Roll': roll
    }
    poses.append(pose)
# print(*poses[:10], sep='\n') # the first 10 poses for verification


print('Fotos com yaw grande (pitch e roll pequenos):')
for pose in poses:
    if 25 < abs(pose['Yaw']) < 40 and abs(pose['Pitch']) < 10 and abs(pose['Roll']) < 10:
        print(pose)

print('\nFotos com roll grande (pitch e yaw pequenos):')
for pose in poses:
    if 25 < abs(pose['Roll']) < 40 and abs(pose['Pitch']) < 10 and abs(pose['Yaw']) < 10:
        print(pose)