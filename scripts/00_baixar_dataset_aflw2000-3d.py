import kagglehub

path = kagglehub.dataset_download(
    'mohamedadlyi/aflw2000-3d', 
    output_dir ='data/AFLW2000-3D'
    )

print(f'Dataset downloaded to: {path}')