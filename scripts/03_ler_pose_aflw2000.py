from scipy.io import loadmat
import math

mat = loadmat('data/AFLW2000-3D/AFLW2000/image00002.mat')
# print(type(mat))
# print(mat.keys())
# print(mat['Pose_Para'])

pitch = math.degrees(mat['Pose_Para'][0][0])
yaw = math.degrees(mat['Pose_Para'][0][1])
roll = math.degrees(mat['Pose_Para'][0][2])
teste = [pitch, yaw, roll]
# print(teste)
print(f'Pitch: {teste[0]}, Yaw: {teste[1]}, Roll: {teste[2]}')
