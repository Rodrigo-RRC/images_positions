from pathlib import Path
import json
import math

input_file = Path('data/benchmark_aflw2000.json')
with open(input_file, 'r', encoding='utf-8') as f:
    data = json.load(f)

poses = data['poses']
descartadas = data['descartadas']

detectadas = 0
for pose in poses:
    if pose['Pitch_medido'] is not None:
        detectadas += 1
taxa = detectadas / (len(poses)) * 100

print(f'Fotos avaliadas: {len(poses)} ({descartadas} descartadas pelo filtro de ±99°)')
print(f'Rosto detectado: {detectadas} de {len(poses)} ({taxa:.1f}%)')


# Cálculo do MAE de Yaw
erros_yaw = []
for pose in poses:
    if pose['Yaw_medido'] is not None:
        erros_yaw.append(abs(pose['Yaw_medido'] - pose['Yaw_real']))

# Cálculo do MAE de Pitch
erros_pitch = []
for pose in poses:
    if pose['Pitch_medido'] is not None:
        erros_pitch.append(abs(pose['Pitch_medido'] - pose['Pitch_real']))

# Cálculo do MAE de Roll
erros_roll = []
for pose in poses:
    if pose['Roll_medido'] is not None:
        erros_roll.append(abs(pose['Roll_medido'] - pose['Roll_real']))  

mae_yaw = sum(erros_yaw) / len(erros_yaw)
mae_pitch = sum(erros_pitch) / len(erros_pitch)
mae_roll = sum(erros_roll) / len(erros_roll) 
mae_medio = (mae_yaw + mae_pitch + mae_roll) / 3

print(f'MAE Yaw: {mae_yaw:.2f}°')
print(f'MAE Pitch: {mae_pitch:.2f}°')
print(f'MAE Roll: {mae_roll:.2f}°')
print(f'MAE médio: {mae_medio:.2f}°')


print('_' * 60)
print(' '* 20)
print('_' * 60)


# Cálculo do RMSE de Yaw
soma = 0
for erro in erros_yaw:
    erro_novo = erro ** 2
    soma += erro_novo
rmse_yaw = math.sqrt(soma / len(erros_yaw))

soma = 0
for erro in erros_pitch:
    erro_novo = erro ** 2
    soma += erro_novo
rmse_pitch = math.sqrt(soma / len(erros_pitch))

soma = 0
for erro in erros_roll:
    erro_novo = erro ** 2
    soma += erro_novo
rmse_roll = math.sqrt(soma / len(erros_roll))           

print(f'RMSE Yaw: {rmse_yaw:.2f}°')
print(f'RMSE Pitch: {rmse_pitch:.2f}°')
print(f'RMSE Roll: {rmse_roll:.2f}°')
print(f'RMSE médio: {(rmse_yaw + rmse_pitch + rmse_roll) / 3:.2f}°')