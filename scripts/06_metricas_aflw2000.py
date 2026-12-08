from pathlib import Path
import json
import math
import matplotlib.pyplot as plt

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




# Criação de um dicionário para armazenar os erros por faixa de Yaw
print('_' * 60)
print(' '* 20)
print('_' * 60)
print('Criaçao de um dicionário para armazenar os erros por faixa de Yaw')
erros_por_faixa_yaw = {}
for pose in poses:
    if pose['Yaw_medido'] is None:
        continue
    faixa = int(pose['Yaw_medido'] // 10) * 10
    erro = abs(pose['Yaw_medido'] - pose['Yaw_real'])
    if faixa not in erros_por_faixa_yaw:
        erros_por_faixa_yaw[faixa] = []
    erros_por_faixa_yaw[faixa].append(erro)

for faixa in sorted(erros_por_faixa_yaw):
    erros = erros_por_faixa_yaw[faixa]
    print(f'{faixa:>4} a {faixa + 10:>4}: {len(erros):>4} fotos, MAE: {sum(erros) / len(erros):.2f}°, RMSE: {math.sqrt(sum(e**2 for e in erros) / len(erros)):.2f}°')

# Criação de um dicionário para armazenar os erros por faixa de Pitch
print('_' * 60)
print(' '* 20)
print('_' * 60)
print('Criaçao de um dicionário para armazenar os erros por faixa de Pitch')
erros_por_faixa_pitch = {}
for pose in poses:
    if pose['Pitch_medido'] is None:
        continue
    faixa = int(pose['Pitch_medido'] // 10) * 10
    erro = abs(pose['Pitch_medido'] - pose['Pitch_real'])
    if faixa not in erros_por_faixa_pitch:
        erros_por_faixa_pitch[faixa] = []
    erros_por_faixa_pitch[faixa].append(erro)

for faixa in sorted(erros_por_faixa_pitch):
    erros = erros_por_faixa_pitch[faixa]
    print(f'{faixa:>4} a {faixa + 10:>4}: {len(erros):>4} fotos, MAE: {sum(erros) / len(erros):.2f}°, RMSE: {math.sqrt(sum(e**2 for e in erros) / len(erros)):.2f}°')

# Criação de um dicionário para armazenar os erros por faixa de Roll
print('_' * 60)
print(' '* 20)
print('_' * 60)
print('Criaçao de um dicionário para armazenar os erros por faixa de Roll')
erros_por_faixa_roll = {}
for pose in poses:
    if pose['Roll_medido'] is None:
        continue
    faixa = int(pose['Roll_medido'] // 10) * 10
    erro = abs(pose['Roll_medido'] - pose['Roll_real'])
    if faixa not in erros_por_faixa_roll:
        erros_por_faixa_roll[faixa] = []
    erros_por_faixa_roll[faixa].append(erro)

for faixa in sorted(erros_por_faixa_roll):
    erros = erros_por_faixa_roll[faixa]
    print(f'{faixa:>4} a {faixa + 10:>4}: {len(erros):>4} fotos, MAE: {sum(erros) / len(erros):.2f}°, RMSE: {math.sqrt(sum(e**2 for e in erros) / len(erros)):.2f}°') 
     

# GRÁFICO DO YAW
fig, eixo = plt.subplots(figsize=(7, 7))

reais = []
medidos = []

for pose in poses:
    if pose['Yaw_medido'] is None:
        continue
    reais.append(pose['Yaw_real'])
    medidos.append(pose['Yaw_medido'])

eixo.scatter(reais, medidos, s=5, alpha=0.4)
eixo.plot([-90, 90], [-90, 90], color='gray', linestyle='--')
eixo.plot([-90, 90], [-90 + mae_yaw, 90 + mae_yaw], color='red', linestyle=':', label=f'± MAE ({mae_yaw:.1f}°)')
eixo.plot([-90, 90], [-90 - mae_yaw, 90 - mae_yaw], color='red', linestyle=':')
eixo.plot([-90, 90], [-90 + rmse_yaw, 90 + rmse_yaw], color='orange', linestyle='-.', label=f'± RMSE ({rmse_yaw:.1f}°)')
eixo.plot([-90, 90], [-90 - rmse_yaw, 90 - rmse_yaw], color='orange', linestyle='-.')
eixo.legend()
eixo.set_title('Yaw')
eixo.set_xlabel('yaw real (°)')
eixo.set_ylabel('yaw medido (°)')
eixo.set_aspect('equal')
fig.tight_layout()
fig.savefig('docs/real_x_medido_yaw.png', dpi=150)



# GRÁFICO DO PITCH
fig, eixo = plt.subplots(figsize=(7, 7))

reais = []
medidos = []

for pose in poses:
    if pose['Pitch_medido'] is None:
        continue
    reais.append(pose['Pitch_real'])
    medidos.append(pose['Pitch_medido'])

eixo.scatter(reais, medidos, s=5, alpha=0.4)
eixo.plot([-90, 90], [-90, 90], color='gray', linestyle='--')
eixo.plot([-90, 90], [-90 + mae_pitch, 90 + mae_pitch], color='red', linestyle=':', label=f'± MAE ({mae_pitch:.1f}°)')
eixo.plot([-90, 90], [-90 - mae_pitch, 90 - mae_pitch], color='red', linestyle=':')
eixo.plot([-90, 90], [-90 + rmse_pitch, 90 + rmse_pitch], color='orange', linestyle='-.', label=f'± RMSE ({rmse_pitch:.1f}°)')
eixo.plot([-90, 90], [-90 - rmse_pitch, 90 - rmse_pitch], color='orange', linestyle='-.')
eixo.legend()
eixo.set_title('Pitch')
eixo.set_xlabel('pitch real (°)')
eixo.set_ylabel('pitch medido (°)')
eixo.set_aspect('equal')
fig.tight_layout()
fig.savefig('docs/real_x_medido_pitch.png', dpi=150)



# GRÁFICO DO ROLL
fig, eixo = plt.subplots(figsize=(7, 7))

reais = []
medidos = []

for pose in poses:
    if pose['Roll_medido'] is None:
        continue
    reais.append(pose['Roll_real'])
    medidos.append(pose['Roll_medido'])

eixo.scatter(reais, medidos, s=5, alpha=0.4)
eixo.plot([-90, 90], [-90, 90], color='gray', linestyle='--')
eixo.plot([-90, 90], [-90 + mae_roll, 90 + mae_roll], color='red', linestyle=':', label=f'± MAE ({mae_roll:.1f}°)')
eixo.plot([-90, 90], [-90 - mae_roll, 90 - mae_roll], color='red', linestyle=':')
eixo.plot([-90, 90], [-90 + rmse_roll, 90 + rmse_roll], color='orange', linestyle='-.', label=f'± RMSE ({rmse_roll:.1f}°)')
eixo.plot([-90, 90], [-90 - rmse_roll, 90 - rmse_roll], color='orange', linestyle='-.')
eixo.legend()
eixo.set_title('Roll')
eixo.set_xlabel('roll real (°)')
eixo.set_ylabel('roll medido (°)')
eixo.set_aspect('equal')
fig.tight_layout()
fig.savefig('docs/real_x_medido_roll.png', dpi=150)