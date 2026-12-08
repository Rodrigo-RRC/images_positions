# images_positions

Validação de posicionamento de faces em imagens a partir dos ângulos **pitch**, **yaw** e **roll** da cabeça.

> Projeto de portfólio construído passo a passo. Este README registra cada etapa e as decisões tomadas.

## Objetivo

Receber uma imagem com um rosto, calcular a orientação da cabeça e **aprovar ou reprovar** a imagem conforme um limite de tolerância (*threshold*) para cada ângulo, funcionando como um *guardrail* de qualidade facial.

```text
imagem ──► detectar rosto ──► pitch / yaw / roll ──► comparar com limites ──► APROVADA / REPROVADA
```

<p align="center">
  <img src="docs/img/pitch-yaw-roll.svg" alt="Pitch: cabeça para baixo (−) ou para cima (+). Yaw: rosto para a esquerda (−) ou para a direita (+). Roll: cabeça inclinada para a esquerda (−) ou para a direita (+)." width="720">
</p>

Rosto frontal: **pitch = yaw = roll = 0°**.

**Convenção de sinais** (esquerda e direita do ponto de vista de quem olha a imagem):

| Ângulo | Negativo (−) | Positivo (+) |
|--------|--------------|--------------|
| **Pitch** | cabeça para baixo | cabeça para cima |
| **Yaw**   | rosto virado para a esquerda | rosto virado para a direita |
| **Roll**  | cabeça inclinada para a esquerda | cabeça inclinada para a direita |

> Cada biblioteca e cada dataset pode usar uma convenção diferente. Ao comparar resultados, é preciso converter os sinais para esta convenção.

---

## Passo 1: Ambiente

Requer Python 3.10+ (desenvolvido com Python 3.14 no Ubuntu 26.04 via WSL).

### 1.1 Dependência de sistema: `libgles2`

O MediaPipe não é só Python: por baixo, ele carrega uma biblioteca compilada em C++ que usa **OpenGL ES** e depende do arquivo `libGLESv2.so.2` do sistema.
Instalações enxutas do Ubuntu, como a do WSL, não trazem esse pacote, e o `pip` não instala dependências de sistema.

```bash
sudo apt update
sudo apt install -y libgles2
```

Sem ele, o erro aparece ao criar o detector:

```text
OSError: libGLESv2.so.2: cannot open shared object file: No such file or directory
```

> Se o `apt` reclamar de `dpkg was interrupted` ou `Unmet dependencies`, alguma instalação anterior foi interrompida. Resolva antes com:
> `sudo dpkg --configure -a` e depois `sudo apt --fix-broken install -y`.

### 1.2 Ambiente virtual e pacotes Python

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install mediapipe kagglehub scipy matplotlib
```

- `kagglehub` baixa o dataset do benchmark (passo 5.6); `scipy` lê as anotações dele, que vêm em arquivos `.mat` do MATLAB (passo 5.7); `matplotlib` desenha os gráficos do benchmark (passo 5.18). O `matplotlib` já vem como dependência do `mediapipe`, mas fica explícito porque o projeto o usa diretamente.

O `mediapipe` já instala as dependências de que o projeto precisa, entre elas `numpy` e `opencv-contrib-python`.

> ⚠️ **Não instale `opencv-python` separadamente.** Ele disputa o mesmo `import cv2` com o `opencv-contrib-python` trazido pelo MediaPipe e causa conflitos.

## Passo 2: Modelo de detecção facial

Usamos a API **MediaPipe Tasks** (`mediapipe.tasks.vision.FaceLandmarker`).
A API antiga (`mp.solutions.face_mesh`) foi descontinuada e **não existe mais** a partir do MediaPipe 1.x.

A API Tasks exige baixar o modelo separadamente:

```bash
mkdir -p models
wget -O models/face_landmarker.task https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task
```

O arquivo `face_landmarker.task` (3,6 MB) é um *bundle* com três modelos em sequência:

```text
imagem ──► detector de rosto (BlazeFace) ──► 478 pontos 3D do rosto ──► expressões (52 blendshapes) + matriz de pose 4x4
```

**Sobre o link:** a documentação oficial passou a hospedar o modelo no Hugging Face (`litert-community`).
O endereço antigo (`storage.googleapis.com/mediapipe-models/...`), comum em tutoriais, ainda funciona, mas pode sair do ar.
Antes de usar, confira sempre o link na [documentação do Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker).
Os dois endereços entregam o mesmo arquivo:

```text
MD5: b0e7274907a1644404fef66b28dd6d85
```

Verificação: `md5sum models/face_landmarker.task`

## Passo 3: Detectar os pontos do rosto

Script: [`scripts/01_detectar_landmarks.py`](scripts/01_detectar_landmarks.py). Execute **a partir da raiz do projeto**, porque os caminhos são relativos:

```bash
python scripts/01_detectar_landmarks.py
```

Saída:

```text
Rostos encontrados: 1
Pontos no rosto: 478
Ponto 1 (ponta do nariz): NormalizedLandmark(x=0.503, y=0.628, z=-0.121, ...)
```

O resultado (`FaceLandmarkerResult`) organiza os pontos como **lista de rostos → lista de pontos**:

```text
result.face_landmarks          → todos os rostos encontrados
result.face_landmarks[0]       → os 478 pontos do 1º rosto
result.face_landmarks[0][1]    → o ponto de índice 1 (ponta do nariz) do 1º rosto
```

Cada ponto tem coordenadas **normalizadas**:
- `x` e `y` vão de 0 a 1, em proporção à largura e à altura da imagem (`x = 0.5` é o meio da foto);
- `z` é a profundidade relativa: quanto mais negativo, mais perto da câmera.

> As linhas `WARNING`, `W0000` e `INFO` na saída são logs internos do MediaPipe, não erros.

### Imagem sem rosto: primeira regra do guardrail

Se não houver rosto, `result.face_landmarks` vem como lista vazia `[]`, e acessar `[0]` quebraria o programa com `IndexError`.
O script verifica antes e **reprova a imagem com o motivo**:

```python
if not result.face_landmarks:          # lista vazia conta como falso em Python
    print("REPROVADA: nenhum rosto encontrado na imagem.")
```

| Imagem de teste | Resultado |
|-----------------|-----------|
| com um rosto    | 478 pontos detectados |
| sem rosto       | `REPROVADA: nenhum rosto encontrado na imagem.` |

## Passo 4: Calcular pitch, yaw e roll

Script: [`scripts/02_calcular_angulos.py`](scripts/02_calcular_angulos.py). Ele percorre todas as imagens `.jpg` de `data/`:

```bash
python scripts/02_calcular_angulos.py
```

```text
image_01.jpg: pitch=-13.0°  yaw=-1.2°  roll=0.7°
image_02.jpg: pitch=-5.3°  yaw=1.9°  roll=-0.3°
image_03.jpg: pitch=3.4°  yaw=2.7°  roll=-1.4°
sem_rosto.jpg: REPROVADA: nenhum rosto encontrado na imagem.
```

Como ler o resultado da `image_01.jpg`: a cabeça está **13° para baixo**, e yaw e roll ficam em torno de 1°, o que na prática é um rosto de frente (essa variação está dentro da margem de erro do modelo).

### 4.1 Da imagem à matriz de pose

O MediaPipe não devolve os ângulos prontos. Ele devolve uma **matriz de pose 4x4** por rosto, desde que a opção seja ativada no detector:

```python
output_facial_transformation_matrixes=True   # o padrão é False
```

> **Sem essa opção**, o MediaPipe continua encontrando o rosto e os 478 pontos, mas `result.facial_transformation_matrixes` volta como uma **lista vazia**. Acessar `result.facial_transformation_matrixes[0]` dá `IndexError: list index out of range`, e não há como calcular pitch, yaw e roll.

A matriz fica em `result.facial_transformation_matrixes[0]` e diz quanto um rosto 3D padrão (o *canonical face model*) teve que ser **girado** e **deslocado** para coincidir com o rosto da foto:

```text
┌─ rotação (3x3) ─────┐ ┌ translação ┐
[ 1.000   0.007  -0.022 │   0.211 ]   x
[-0.011   0.974  -0.224 │  -1.834 ]   y
[ 0.020   0.225   0.974 │ -34.374 ]   z: ~34 cm da câmera
[ 0       0       0     │   1     ]   linha fixa
```
<sub>Matriz da `image_01.jpg`, impressa pelo script.</sub>

Para a orientação da cabeça interessa só o bloco de **rotação**, que o código separa com um fatiamento do NumPy:

```python
r = result.facial_transformation_matrixes[0][:3, :3]   # 3 primeiras linhas e 3 primeiras colunas
```

> **Por que a matriz do MediaPipe, e não `cv2.solvePnP`?** A abordagem clássica estima a pose com o `solvePnP` do OpenCV, a partir de uns 6 pontos do rosto, de um modelo 3D genérico e de uma câmera estimada. A matriz do MediaPipe já é calculada pelo próprio modelo, usando os 478 pontos, então o código fica menor e não depende de chutar os parâmetros da câmera.

### 4.2 A matriz de rotação, em desenho

👉 **[Abrir a animação interativa](https://claude.ai/artifact/RApU88BF746By99rL7knf4)** (também em [`docs/matriz-rotacao.html`](docs/matriz-rotacao.html): baixe o arquivo e abra no navegador)

Uma cabeça em 3D gira na tela e a matriz muda ao vivo, em 8 passos. A ideia central:

- Três setas ficam presas na cabeça: **vermelha (x)**, no lado; **verde (y)**, no topo da cabeça; e **azul (z)**, no nariz.
- **Cada coluna** da matriz é uma seta. **Cada linha** pergunta quanto essa seta aponta para a direita da imagem, para cima ou para a câmera.
- Em cada giro, **uma seta fica parada** (é o eixo do giro) e as outras duas se inclinam:

| Movimento | Seta parada | Casas que mudam |
|-----------|-------------|-----------------|
| **Pitch** (fazer "sim") | vermelha (x) | [cima, azul (z)] e [câmera, verde (y)] |
| **Yaw** (fazer "não") | verde (y) | [direita, azul (z)] e [câmera, vermelha (x)] |
| **Roll** (orelha no ombro) | azul (z) | [direita, verde (y)] e [cima, vermelha (x)] |

Na `image_01.jpg`, só as casas do pitch fogem de 0 e 1 (−0.224 e 0.225): a cabeça está cerca de 13° para baixo.

### 4.3 Da matriz aos ângulos

No código, cada casa é lida como `r[linha, coluna]`, contando a partir de 0:

| | coluna 0: vermelha (x) | coluna 1: verde (y) | coluna 2: azul (z) |
|---|---|---|---|
| **linha 0: direita** | `r[0, 0]` | `r[0, 1]` | `r[0, 2]` |
| **linha 1: cima** | `r[1, 0]` | `r[1, 1]` | `r[1, 2]` |
| **linha 2: câmera** | `r[2, 0]` | `r[2, 1]` | `r[2, 2]` |

Cada ângulo sai de duas casas: uma faz o papel do **seno** e a outra do **cosseno** do giro. A função `math.atan2(seno, cosseno)` faz a conta ao contrário e devolve o ângulo:

```python
pitch = -math.degrees(math.atan2(r[2, 1], r[2, 2]))
yaw = math.degrees(math.atan2(-r[2, 0], math.hypot(r[0, 0], r[1, 0])))
roll = -math.degrees(math.atan2(r[1, 0], r[0, 0]))
```

| Ângulo | Seno (quanto inclinou) | Cosseno (quanto continua no lugar) |
|--------|------------------------|------------------------------------|
| Pitch | `r[2, 1]`: o topo da cabeça vem para a câmera | `r[2, 2]`: o nariz continua apontando para a câmera |
| Yaw | `-r[2, 0]`: o lado da cabeça se afasta da câmera | `hypot(r[0, 0], r[1, 0])`, ou seja, √(r[0,0]² + r[1,0]²) |
| Roll | `r[1, 0]`: o lado da cabeça sobe ou desce | `r[0, 0]`: o lado continua apontando para a direita |

- **Por que `atan2` e não o seno de uma casa só?** Quando os três giros acontecem juntos, eles se misturam nas casas. Usar duas casas mantém o resultado correto e com o sinal certo em qualquer combinação.
- `math.degrees` converte de radianos (o que o `atan2` devolve) para graus.
- A ordem dos giros é **R = Rz(roll) · Ry(yaw) · Rx(pitch)**, a decomposição mais usada para pose de cabeça.

### 4.4 Ajuste de sinais

O MediaPipe usa os eixos do padrão **OpenGL**: x para a direita da imagem, y para cima e z apontando para a câmera.
Nesse sistema, dois ângulos saem com o sinal oposto ao da [convenção do projeto](#objetivo), por isso levam um `-` no código:

| Ângulo | Sinal "natural" da matriz | Convenção do projeto | No código |
|--------|---------------------------|----------------------|-----------|
| Pitch | + = cabeça para baixo | + = cabeça para cima | inverte (`-`) |
| Yaw | + = rosto para a direita | + = rosto para a direita | mantém |
| Roll | + = inclinada para a esquerda | + = inclinada para a direita | inverte (`-`) |

**Decisão:** manter a convenção do projeto em vez do sinal "natural" da matriz. Ela é mais intuitiva (para cima e para a direita são positivos) e não depende da biblioteca: se o MediaPipe for trocado por outro modelo, os limites do guardrail continuam valendo.
Esquerda e direita são sempre **de quem olha a imagem**, porque é o que o programa enxerga: ele não sabe qual é a direita da pessoa, só onde estão os pixels.

**Como os sinais foram conferidos:**

| Ângulo | Teste |
|--------|-------|
| Roll | As fotos foram giradas em ±20° com o OpenCV. O script devolveu ±20° (erro ≤ 2°). |
| Yaw | As fotos foram espelhadas, o que inverte o yaw. Nos 6 casos (3 fotos × original e espelhada), yaw positivo coincidiu com o nariz mais perto da bochecha direita da imagem. |
| Pitch | Pitch mais negativo coincidiu com o nariz mais perto do queixo (cabeça baixa). A `image_01.jpg`, de queixo levemente abaixado, dá −13°. |

> As três fotos de teste são quase frontais. Ângulos grandes serão avaliados no passo de precisão, contra um dataset com ângulos reais.

### 4.5 Uma imagem ou a pasta inteira

O script processa todas as imagens de `data/` num laço:

```python
for caminho in sorted(Path("data").glob("*.jpg")):
```

- `Path("data").glob("*.jpg")` lista os arquivos `.jpg` da pasta, e `sorted` garante sempre a mesma ordem.
- Se a imagem não tem rosto, o script imprime o motivo e usa `continue` para seguir para a próxima, sem quebrar o laço.

## Passo 5: Benchmark de precisão *(em andamento)*

Antes de definir os limites do guardrail, é preciso saber **quanto o MediaPipe erra**.
Um limite de ±5° só faz sentido se o modelo medir os ângulos com erro bem menor que 5°: se ele erra 4°, uma foto com pitch real de 8° pode ser medida como 4° e aprovada por engano.
Por isso o benchmark vem **antes** do guardrail.

### 5.1 O que o benchmark precisa responder

| Pergunta | Como responder |
|----------|----------------|
| Quanto o MediaPipe erra em cada ângulo? | **MAE** e **RMSE** de pitch, yaw e roll |
| Em que faixa de ângulos ele é confiável? | Gráfico de **erro × ângulo real**. O esperado é errar pouco perto de 0° e mais com a cabeça muito virada. |
| O guardrail decide certo? | Comparar a decisão (aprovar/reprovar) tomada com os ângulos medidos e a tomada com os ângulos reais: quantas fotos foram **aprovadas por engano** e quantas foram **reprovadas por engano** |

A terceira pergunta é a que mais importa para um guardrail: o objetivo final não é medir ângulos, é **decidir certo**.

### 5.2 Métricas

Para cada imagem *i*, o erro é a diferença entre o ângulo medido pelo MediaPipe e o ângulo real anotado no dataset:

$$\text{MAE} = \frac{1}{N}\sum_{i=1}^{N} \left|\,\text{medido}_i - \text{real}_i\,\right| \qquad \text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} \left(\text{medido}_i - \text{real}_i\right)^2}$$

| Métrica | Leitura | Por que usar |
|---------|---------|--------------|
| **MAE** (erro absoluto médio) | "em média, erra X graus" | É a métrica padrão nos artigos de pose de cabeça, então o resultado fica comparável com modelos publicados |
| **RMSE** (raiz do erro quadrático médio) | pesa mais os erros grandes | Se o RMSE for bem maior que o MAE, existem erros grandes ocasionais, que são os que mais prejudicam o guardrail |

> **Por que não usar o erro quadrático total (soma dos quadrados)?** Ele cresce com o número de imagens: 4.000 fotos dariam o dobro do erro de 2.000, mesmo com o modelo igual. MAE e RMSE são médias, então dá para comparar datasets de tamanhos diferentes.

### 5.3 Escolha do dataset

| | **AFLW2000-3D** ✅ escolhido | **BIWI Kinect Head Pose** |
|---|---|---|
| Pessoas diferentes | cerca de 2.000 (fotos variadas da internet) | 20 (gravadas em laboratório) |
| Imagens | 2.000 fotos independentes | cerca de 15.000 quadros de vídeo, muitos quase iguais entre si |
| Origem dos ângulos | modelo 3D ajustado a cada foto | sensor de profundidade (Kinect) |
| Comparável com artigos | sim, é o benchmark mais usado | sim |
| Licença | pesquisa não comercial | pesquisa não comercial |

**Decisão:** começar pelo **AFLW2000-3D**, pela diversidade de pessoas e por ser o benchmark mais citado. O BIWI pode entrar depois como segunda opinião: resultados parecidos nos dois tornam a conclusão mais forte.

**Limitação conhecida:** com a cabeça muito virada (acima de ~60°), as anotações do AFLW2000-3D ficam menos confiáveis. Isso pesa pouco aqui, porque os limites do guardrail ficam entre 5° e 20°.

**Cuidado:** os ângulos do dataset seguem a convenção de sinais dele, e não necessariamente a [convenção do projeto](#objetivo). A conversão será conferida antes de calcular qualquer métrica.

### 5.4 Licenças e uso dos dados

Uma licença de dataset pode restringir duas coisas diferentes:

| Restrição | O que proíbe | AFLW2000-3D e BIWI |
|-----------|--------------|--------------------|
| **Redistribuição** | publicar ou compartilhar cópias das imagens (GitHub, Drive, site) | proibida |
| **Uso comercial** | usar os dados num produto ou serviço pago, inclusive só para testá-lo | proibido: licença só para pesquisa |

Consequências para este projeto:

- **Pode ser publicado:** o código, as métricas, os gráficos e as conclusões, como fazem os artigos científicos.
- **Não pode ser publicado:** as imagens dos datasets, nem prints com rostos delas. Os exemplos visuais do README usam apenas fotos próprias. A pasta `data/` fica fora do Git (`.gitignore`).
- **Uso comercial futuro:** exigiria refazer o benchmark com um dataset de licença comercial ou com fotos próprias tiradas com consentimento. A LGPD classifica dado biométrico como **dado pessoal sensível** (art. 5º, II), o que exige consentimento específico.
- **Código e modelo:** o MediaPipe e o modelo `face_landmarker.task` usam a licença Apache 2.0, que permite uso comercial. A restrição está só nos datasets.
- **Cópia do Kaggle:** a página da cópia usada (passo 5.6) marca a licença como Apache 2.0. Quem faz o upload não pode mudar a licença das fotos, que vêm do AFLW original; por isso o projeto segue a restrição de pesquisa não comercial. A página oficial do AFLW estava fora do ar em dezembro de 2026, então os termos originais não puderam ser relidos; na dúvida, vale a regra mais restritiva.

> Esta seção resume as licenças para orientar o projeto. Não é um parecer jurídico.

### 5.5 Limites de referência para o guardrail

O guardrail terá dois perfis. Os valores de partida vêm de normas e serão revistos com o resultado do benchmark:

| Perfil | Pitch | Yaw | Roll | Referência |
|--------|-------|-----|------|------------|
| **documento** (passaporte, RG) | ±5° | ±5° | ±8° | ISO/IEC 19794-5 (com *corrigendum* que levou o roll a ±8°) e ISO/IEC 39794-5:2019, Anexo D.2, adotadas pela ICAO no Doc 9303 |
| **cadastro** (reconhecimento facial) | ±15° | ±15° | ±20° | rascunho da ISO/IEC 25447, para captura em condições menos controladas (ainda não é norma adotada) |

- Na prática, fornecedores usam valores próprios. A IDEMIA, por exemplo, apresentou limites operacionais de yaw 10,3°, pitch 15° e roll 8°.
- Um documento de trabalho da ICAO de 2017 registra que a tecnologia de controle de qualidade da época **não conseguia confirmar a pose com precisão de ±5°**. É exatamente o que o benchmark vai medir no MediaPipe.

> Os valores das normas vêm de fontes secundárias (NIST e documentos de trabalho da ICAO), porque o texto das normas ISO é pago. As fontes estão em [Referências](#referências).

### 5.6 Download do dataset

O link oficial do zip, na [página do projeto 3DDFA](http://www.cbsr.ia.ac.cn/users/xiangyuzhu/projects/3DDFA/main.htm), retorna **404**. Por isso o script do TensorFlow Datasets para o AFLW2000-3D, que baixa desse link, também não funciona mais.
O download usa uma cópia pública no Kaggle, [`mohamedadlyi/aflw2000-3d`](https://www.kaggle.com/datasets/mohamedadlyi/aflw2000-3d), com a biblioteca oficial `kagglehub`.

Script: [`scripts/00_baixar_dataset_aflw2000-3d.py`](scripts/00_baixar_dataset_aflw2000-3d.py). Execute a partir da raiz do projeto:

```bash
python scripts/00_baixar_dataset_aflw2000-3d.py
```

- **`output_dir='data/AFLW2000-3D'`**: sem esse parâmetro, o `kagglehub` salva num cache oculto (`~/.cache/kagglehub/`). Com ele, os arquivos ficam dentro do projeto, em `data/`, que está no `.gitignore`.
- O `kagglehub` baixa e descompacta. Ao terminar, cria um arquivo vazio, `.complete/.../bundle.complete`, que marca o download como concluído: rodar o script de novo não baixa tudo outra vez.

Estrutura depois do download (o zip já traz a pasta `AFLW2000/`):

```text
data/AFLW2000-3D/AFLW2000/
├── Code/             # código MATLAB dos autores (visualização 3D)
├── image00002.jpg    # foto 450×450, colorida
├── image00002.mat    # anotações da mesma foto
└── ...               # 2.000 pares .jpg + .mat
```

**O que o dataset oferece e o que o projeto usa:** cada `.mat` traz os 68 pontos 3D do rosto (`pt3d_68`), parâmetros do modelo 3D (forma, expressão, textura, luz) e a pose da cabeça (`Pose_Para`). O benchmark usa **só a pose**: os 68 pontos seguem outro padrão de marcação e não correspondem aos 478 pontos do MediaPipe.

**Rostos não detectados:** a descrição do dataset no Kaggle avisa que as poses são muito variadas e que detectores de rosto baseados em redes neurais muitas vezes falham nelas. O detector do MediaPipe foi feito para rostos de frente: a [documentação](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector) diz que ele é *"optimized for front-facing phone camera images at short range"*, e o [model card](https://huggingface.co/litert-community/MediaPipe-FaceDetector-BlazeFace-Short-Range) resume a faixa de projeto em pitch e roll até ±45° e yaw até ±90°.

Sem rosto detectado não existe ângulo medido, então não há erro a calcular. Mesmo assim, essas fotos **não são descartadas sem registro**: o guardrail reprova foto sem rosto (passo 3), e essa também é uma decisão. A pose real do `.mat` define a categoria:

| MediaPipe achou o rosto? | Pose real (do `.mat`) | Categoria | Uso no benchmark |
|---|---|---|---|
| Sim | qualquer | detectada | entra no MAE e no RMSE |
| Não | dentro do limite | não detectada, pose real **dentro** do limite | contagem à parte |
| Não | fora do limite | não detectada, pose real **fora** do limite | contagem à parte: reprovar era a decisão certa |

- **Por que "dentro do limite" não conta como erro:** os limites do guardrail (no máximo ±20°) estão bem dentro da faixa de projeto do detector, então a pose não explica a falha. Sobram duas causas: foto ruim (escura, borrada, rosto coberto, limitações citadas no model card) ou erro do modelo. O AFLW2000-3D anota só a pose, não a qualidade da foto, então o benchmark sozinho não separa os dois casos. Se essa categoria for grande, alguns exemplos serão inspecionados localmente (sem publicar as imagens).
- **"Dentro do limite" depende do perfil:** um yaw real de 10° está dentro no perfil *cadastro* (±15°) e fora no perfil *documento* (±5°). A separação é feita para cada perfil.
- **Métricas:** taxa de detecção (fotos com rosto encontrado ÷ fotos avaliadas, depois do filtro de ±99° do passo 5.12), MAE e RMSE.

### 5.7 Lendo a pose real de uma foto

Script: [`scripts/03_ler_pose_aflw2000.py`](scripts/03_ler_pose_aflw2000.py). Antes de rodar o benchmark nas 2.000 fotos, ele abre **um único** `.mat` para entender o formato.

```bash
python scripts/03_ler_pose_aflw2000.py
```

Saída:

```text
Pitch: -22.874238643575588, Yaw: 1.044306042017331, Roll: 4.908885557905314
```

Conteúdo bruto do `Pose_Para` (`print(mat['Pose_Para'])`, comentado no script):

```text
[[-3.9923078e-01  1.8226579e-02  8.5676216e-02  2.3146532e+02
   2.6206659e+02 -1.0279360e+02  1.5874623e-03]]
```

O `Pose_Para` é uma tabela de **1 linha e 7 colunas** (`.shape` = `(1, 7)`). Por isso o acesso tem dois índices: `mat['Pose_Para'][0][0]` é a linha 0, coluna 0. O significado de cada coluna está comentado no código dos próprios autores, em `Code/main_show_with_BFM.m`:

| Coluna (Python) | Valor | Significado |
|-----------------|-------|-------------|
| 0 | −0,399 | **pitch**, em radianos |
| 1 | 0,018 | **yaw**, em radianos |
| 2 | 0,086 | **roll**, em radianos |
| 3, 4, 5 | 231, 262, −103 | posição da cabeça (translação) |
| 6 | 0,0016 | escala |

- O MATLAB conta a partir de 1 e o Python a partir de 0: o pitch é `Pose_Para(1)` no código dos autores e coluna `0` no script.
- `math.degrees` converte os ângulos para graus, a mesma função usada no passo 4.
### 5.8 Conferência da convenção de sinais

**Por que conferir:** o benchmark subtrai o ângulo real do ângulo medido. Se o dataset chamar de +30° o que o projeto chama de −30°, o erro calculado seria 60° sem o modelo ter errado nada. Os dois lados precisam usar a mesma [convenção do projeto](#objetivo).

**Por que não está na documentação:** o dataset não descreve a convenção em texto. O código dos autores (`Code/RotationMatrix.m`) mostra como a matriz é montada a partir dos três ângulos, mas não diz para onde aponta cada eixo da imagem (por exemplo, se o y aponta para cima ou para baixo). Sem isso, a fórmula não diz qual lado é positivo. Por isso a conferência é feita com fotos, comparando com o MediaPipe, como no [passo 4.4](#44-ajuste-de-sinais).

**Primeira foto (`image00002`):**

| | Real (`.mat`) | MediaPipe | Conclusão |
|---|---|---|---|
| Pitch | −22,9° | −21,4° | mesmo sinal ✅ |
| Yaw | +1,0° | −2,9° | inconclusivo: os dois estão perto de zero, e uma diferença de 3,9° pode ser só erro do modelo |
| Roll | +4,9° | +5,8° | mesmo sinal ✅ |

**Fotos para isolar cada ângulo:** script [`scripts/04_buscar_poses_aflw2000.py`](scripts/04_buscar_poses_aflw2000.py). Ele lê os 2.000 `.mat`, guarda cada pose num dicionário dentro de uma lista e faz duas buscas: **yaw grande** (88 fotos) e **roll grande** (20 fotos). Os ângulos impressos são os do `.mat`, sem correção de sinal. Critérios da busca de yaw (a de roll troca os papéis de yaw e roll):

| Ângulo | Faixa | Por quê |
|---|---|---|
| Yaw | entre 25° e 40°, para os dois lados | longe do zero, para que um erro de poucos graus do modelo não troque o sinal; abaixo de 40° para não forçar o detector, feito para rostos de frente |
| Pitch e roll | abaixo de 10° | isolar o yaw: com a cabeça também inclinada, os três giros se misturam na matriz |

As faixas são escolhas de bom senso, não de norma: o importante é yaw claramente diferente de zero e os outros dois ângulos pequenos.

**Resultado com yaw grande:**

| Foto | Yaw real (`.mat`) | Yaw MediaPipe | Roll real | Roll MediaPipe |
|---|---|---|---|---|
| `image00278` | −35,9° | +32,9° | −0,6° | +2,7° |
| `image00578` | +33,2° | −35,0° | +2,3° | −1,5° |

- **Yaw: sinal invertido nas duas fotos**, com valores próximos em módulo (diferenças de 3,0° e 1,8°). Conclusão: o benchmark multiplica por −1 o yaw lido do `.mat`. O yaw do MediaPipe não muda, porque já segue a convenção do projeto (passo 4.4).
- **Roll: volta a ficar em dúvida.** Nas duas fotos o roll também saiu com sinal oposto, mas os valores são pequenos (abaixo de 3°), assim como na `image00002` (+4,9° e +5,8°). Nenhuma das três fotos é conclusiva. Uma hipótese a testar: se o eixo horizontal do dataset aponta para o lado contrário ao do projeto, yaw e roll se invertem juntos e o pitch não muda, que é o que se viu com as fotos espelhadas no passo 4.
- **Pitch:** confirmado pela `image00002` (−22,9° e −21,4°). Nas duas fotos acima ele é pequeno e não acrescenta informação.

**Resultado com roll grande** (segunda busca do `04`: roll entre 25° e 40°, pitch e yaw abaixo de 10°):

| Foto | Roll real (`.mat`) | Roll MediaPipe |
|---|---|---|
| `image00159` | −33,4° | −34,6° |
| `image03111` | −34,7° | −34,3° |
| `image03705` | +26,1° | +24,3° |

- **Roll: mesmo sinal** para os dois lados, com diferenças de 1,2°, 0,4° e 1,8°. Se estivesse invertido, o MediaPipe daria perto de +34°. O roll não muda, e a hipótese de yaw e roll invertidos juntos foi descartada.

**Conclusão da conferência:**

| Ângulo | Convenção do dataset × projeto | No benchmark |
|---|---|---|
| Pitch | igual | usa como está |
| Yaw | **invertida** | multiplica por −1 o yaw do `.mat` |
| Roll | igual | usa como está |

A confirmação definitiva virá do benchmark completo: no gráfico de ângulo real × ângulo medido, os pontos subindo na diagonal indicam o mesmo sinal, e descendo, sinal invertido.

### 5.9 Pose real × pose medida

Script: [`scripts/05_benchmark_aflw2000.py`](scripts/05_benchmark_aflw2000.py). Ele junta o laço do `04` (pose real) com o cálculo do `02` (pose medida) e guarda, para cada foto, um dicionário numa lista:

```python
{'nome_arquivo': 'image00002.jpg',
 'Pitch_real': -22.9, 'Yaw_real': -1.0, 'Roll_real': 4.9,
 'Pitch_medido': -21.4, 'Yaw_medido': -2.9, 'Roll_medido': 5.8}
```

Decisões:

- **A foto vem do nome do `.mat`** (`arquivo.with_suffix('.jpg')`), não de um segundo `glob` casado por posição. Os nomes do dataset não são sequenciais (`image00002`, `image00004`, ...). Se faltasse uma foto, duas listas casadas por posição deslocariam todos os pares seguintes sem dar erro, e o benchmark compararia a pose de uma pessoa com a foto de outra.
- **O modelo é carregado uma vez**, com o laço dentro do `with`, e não a cada foto.
- **O yaw real é multiplicado por −1**, conforme a conferência do passo 5.8.
- **Rosto não detectado: `None`, não `0`, e a foto continua na lista.** Zero é um ângulo válido (rosto de frente): com `0`, uma foto sem rosto viraria um erro falso no MAE. Com `None`, a subtração gera `TypeError` em vez de um resultado errado sem aviso. A foto não é pulada com `continue` (como no `02`), porque a taxa de detecção e as categorias de não detectadas do passo 5.6 dependem dela.

### 5.10 Fotos com mais de um rosto

**O problema:** nas três primeiras fotos, a `image00006` deu erro de yaw de **59°** (real −50,5°, medido +8,5°). Olhando a foto, há mais de uma pessoa: o rosto principal está bem virado, e há uma moça ao fundo olhando para a câmera.

**A causa:** com `num_faces=1`, o MediaPipe devolve um rosto qualquer entre os que encontra, não necessariamente o principal. Pedindo mais rostos, ele encontra os dois:

| Rosto do MediaPipe | Nariz (px) | Pitch | Yaw | Roll |
|---|---|---|---|---|
| devolvido com `num_faces=1` | (143, 348) | −4,5° | +8,5° | +1,6° |
| o outro | (197, 279) | +0,1° | **−41,7°** | −10,6° |
| **anotação do `.mat`** | **(196, 274)** | −10,6° | −50,5° | −13,6° |

As coordenadas do MediaPipe vêm normalizadas (de 0 a 1) e foram multiplicadas por 450, o tamanho da foto.

**Qual rosto o dataset anota:** cada `.mat` tem **uma** pose e **um** conjunto de 68 pontos (`pt3d_68`), ou seja, um rosto anotado por foto. Na `image00006`, a ponta do nariz anotada (ponto 31 do padrão de 68) está em (196, 274), no rosto principal. O rosto devolvido pelo MediaPipe fica a cerca de 90 px dali, fora da região anotada.

**Decisão:** o critério vem do dataset, e não de uma regra inventada (como "o maior rosto"). O MediaPipe passa a devolver vários rostos, e o benchmark usa **aquele cujo nariz está mais perto do nariz anotado no `.mat`**. Na `image00006`, o erro de yaw cai de 59° para 8,8°: o erro de 59° vinha do rosto errado, não de uma medição ruim.

**Em uma frase:** a foto tem duas pessoas, e o código mede a distância do nariz de cada uma até o nariz anotado no dataset e fica com a mais perto.

**O trecho do código** ([`scripts/05_benchmark_aflw2000.py`](scripts/05_benchmark_aflw2000.py)):

```python
x_ref = mat['pt3d_68'][0][30]       # nariz anotado no .mat, em pixels
y_ref = mat['pt3d_68'][1][30]

melhor = None                       # posição do rosto escolhido (0, 1, ...)
menor_dist = None
for i in range(len(result.face_landmarks)):
    nariz = result.face_landmarks[i][1]          # nariz do rosto i no MediaPipe
    dist = math.hypot(nariz.x * mp_image.width - x_ref,
                      nariz.y * mp_image.height - y_ref)
    if menor_dist is None or dist < menor_dist:
        melhor = i
        menor_dist = dist

r = result.facial_transformation_matrixes[melhor][:3, :3]   # matriz do rosto escolhido
```

| Nome | O que é |
|---|---|
| `result.face_landmarks[i]` | os 478 pontos do rosto `i` encontrados pelo MediaPipe |
| `result.face_landmarks[i][1]` | a ponta do nariz: **ponto 1** no padrão de 478 do MediaPipe |
| `mat['pt3d_68'][0][30]`, `[1][30]` | x e y da ponta do nariz anotada: **ponto 31** no padrão de 68 do dataset (posição 30, porque a contagem começa em 0) |
| `nariz.x * mp_image.width` | o MediaPipe dá a posição como fração da foto (de 0 a 1), e multiplicar pela largura converte para pixels, a mesma unidade do `.mat` |
| `math.hypot(dx, dy)` | distância em linha reta entre os dois narizes |
| `melhor` | a posição do rosto mais perto na lista, usada para pegar a matriz certa |

Com um rosto só na foto, o laço roda uma vez e `melhor` vale 0, então o resultado é o mesmo de antes.

**Quantos rostos pedir (`num_faces`):** o valor foi medido, e não escolhido no chute. Com `num_faces=10`, o MediaPipe encontrou nas 2.000 fotos no máximo **2 rostos** por foto: 1.739 fotos com um rosto, 16 com dois e 245 sem nenhum. Por isso o benchmark usa `num_faces=2`, que cobre todos os casos do dataset.

> **No guardrail a regra é outra:** foto de documento deve ter uma pessoa só. O benchmark escolhe o rosto anotado para medir o erro do modelo, mas o guardrail poderá reprovar fotos com mais de um rosto, assim como reprova fotos sem rosto (passo 3).

### 5.11 Rostos de perfil e *gimbal lock*

Com as 20 primeiras fotos, três ficaram sem rosto detectado (`image00010`, `image00032`, `image00036`). Todas têm pose real fora dos limites dos dois perfis, então reprovar era a decisão certa. A `image00032` chamou atenção pelos ângulos anotados:

| Pitch | Yaw | Roll |
|---|---|---|
| −300,0° | +103,0° | +297,6° |

A foto é um perfil completo, virado para a direita, e o yaw positivo confirma o sinal do passo 5.8. O pitch e o roll parecem absurdos, mas não são erro de anotação. Reescrevendo a mesma matriz (com o `Code/RotationMatrix.m` dos autores) com o yaw dentro de ±90°, sobram pitch −120,0° e roll +117,6°, que **somam −2,4°**: cabeça nivelada, como na foto.

**A causa é o *gimbal lock*.** Com o yaw perto de ±90°, a linha entre as orelhas (eixo do pitch) passa a apontar para a câmera, que é o eixo do roll. Os dois giros viram o mesmo movimento: a matriz só define a combinação dos dois (a soma ou a diferença, conforme a ordem dos giros e o lado do perfil), e não cada um separado. Perto do perfil, pequenos erros trocam muito pitch por roll.

Animação interativa: [`docs/gimbal-lock.html`](docs/gimbal-lock.html). Ela mostra o ângulo entre os dois eixos caindo para 0° à medida que o yaw chega a 90°, a cabeça parada enquanto pitch e roll sobem juntos, e as fórmulas do `02` sem resposta (`atan2(0, 0)`) nesse ponto.

**Consequência para o benchmark:** comparar pitch e roll separados em fotos quase de perfil mede um "erro" que não existe. O 6DRepNet descreve o mesmo problema: com o *gimbal lock*, existem infinitas combinações de ângulos para a mesma aparência da cabeça (passo 5.12). Para o guardrail o efeito é pequeno: com yaw de até 20°, os dois eixos ainda ficam a 70° um do outro.

### 5.12 Protocolo dos artigos no AFLW2000-3D

Antes de calcular as métricas, o benchmark foi comparado com o protocolo de dois artigos de referência em pose de cabeça, lidos no texto original:

| Ponto | Hopenet (Ruiz et al., 2018) | 6DRepNet (Hempel et al., 2022) |
|---|---|---|
| Filtro de ângulos | descarta fotos com algum ângulo fora de ±99°: *"Only 31 images are not used from the 2000 images"* (sobram **1.969**) | mantém só fotos com ângulos entre −99° e 99°, *"for a fair comparison"* com os outros métodos |
| Recorte do rosto | as fotos do AFLW2000 já vêm *"cropped around the face"*, e os detectores rodam na foto inteira | — |
| Métrica | MAE de yaw, pitch e roll, e a média dos três | MAE dos ângulos de Euler, *"the standard evaluation metric"* |
| *Gimbal lock* | — | citado como motivo para não usar ângulos de Euler na saída da rede |

**Referência para o MediaPipe:** o Hopenet também mediu métodos que, como o MediaPipe, calculam a pose a partir de pontos do rosto. MAE médio no AFLW2000: **3DDFA 7,4°**, **FAN 9,1°**, **Dlib 15,8°**, e até os 68 pontos anotados do próprio dataset dão **8,7°**. Um MAE do MediaPipe nessa faixa estaria dentro do esperado para esse tipo de método.

**Como o benchmark se posiciona em relação ao protocolo:**

- **Filtro de ±99°: adotado.** É a convenção dos artigos e deixa o resultado comparável com a tabela acima. As fotos descartadas são contadas e informadas, sem sumir sem registro.
  - **Em uma frase:** o filtro tira as fotos com gabarito quebrado, para elas não estragarem a média. O benchmark compara a resposta do MediaPipe com o gabarito (o ângulo anotado no `.mat`). Se o gabarito diz 894°, um ângulo que nenhuma cabeça faz, a diferença não mede erro do modelo:

    | Foto | Erro do MediaPipe |
    |---|---|
    | A | 5° |
    | B | 5° |
    | `image04157` (pitch anotado 894°, medido ~10°) | 884° |
    | **MAE** | **298°** |

    O modelo errou 5° nas fotos com gabarito bom, mas a média diz 298°.
  - **Por que 99 e não 90:** o número veio do Hopenet (*"since our method bins angles in the ±99° range"*): a rede dele escolhe faixas de ângulo que vão de −99° a +99°. Não há motivo físico. Os artigos seguintes mantiveram o 99 para medir todos no mesmo conjunto de 1.969 fotos, e o projeto faz o mesmo para comparar o MediaPipe com eles.
  - **Por que filtrar, se o MediaPipe já não acha o rosto nessas fotos?** O `None` olha o lado **medido** (o modelo achou um rosto?); o filtro olha o lado **real** (a anotação é confiável?). Das 31 fotos fora de ±99°, o MediaPipe **detecta 5**, e sem o filtro elas entrariam no MAE. A `image04157`, por exemplo, tem pitch anotado de 894° e roll de −951°: uma foto só estragaria a média das 2.000 com um erro da anotação, não do modelo. As outras 26 cairiam na contagem de não detectadas com uma pose real em que não dá para confiar.
  - **No código**, as fotos filtradas são puladas com `continue` (não entram em `poses`) e contadas em `descartadas`. Os arquivos continuam na pasta.
- **MAE por ângulo e a média dos três**, como nos artigos. O **RMSE** não aparece nesses artigos e é um acréscimo deste projeto, pelo motivo do passo 5.2: ele mostra os erros grandes que mais prejudicam o guardrail.
- **Fotos sem rosto detectado:** os artigos não dizem como contam as falhas dos detectores de pontos. O projeto mantém as categorias do passo 5.6 (taxa de detecção e não detectadas dentro ou fora do limite), que são o que interessa para um guardrail.
- **Foto com mais de um rosto:** os artigos não tratam do caso. O critério do passo 5.10 (o nariz mais perto do nariz anotado) continua.

### 5.13 Resultado salvo em JSON

**Em uma frase:** o `05` mede as fotos e grava o resultado num arquivo, e o `06` (próximo passo) lê esse arquivo para calcular as métricas, sem rodar o MediaPipe de novo.

```python
saida = Path('data/benchmark_aflw2000.json')
with open(saida, 'w', encoding='utf-8') as f:
    json.dump({'descartadas': descartadas, 'poses': poses}, f, indent=2, ensure_ascii=False)
```

| Trecho | O que faz |
|---|---|
| `open(saida, 'w', ...)` | abre o arquivo para escrita. O `'w'` apaga o conteúdo anterior, então cada execução substitui o resultado inteiro (com `'a'`, as rodadas antigas se acumulariam e o JSON ficaria inválido) |
| `encoding='utf-8'` | até o Python 3.14, o padrão depende do sistema (no Windows costuma ser `cp1252`). Escrito no código, o arquivo sai igual em qualquer máquina |
| `json.dump(dados, f)` | transforma o dicionário em texto JSON e grava em `f`. O caminho de volta, no `06`, é o `json.load(f)` |
| `indent=2` | uma chave por linha, para dar para ler o arquivo |
| `ensure_ascii=False` | grava `°` e `ç` como são, em vez de `°` |

**Por que separar medição e métricas em dois scripts:** medir as 2.000 fotos é a parte lenta. Com o resultado salvo, dá para recalcular e ajustar as métricas quantas vezes for preciso sem repetir a detecção.

**Por que um dicionário com `descartadas` e `poses`:** o `06` precisa das duas coisas. As poses dão o MAE e o RMSE, e a contagem de descartadas é informada junto, como no protocolo do passo 5.12.

**Rosto não detectado:** o `None` do Python vira `null` no JSON, e o `json.load` converte de volta para `None`. Com as 20 primeiras fotos (`LIMITE = 20`):

```text
19 poses salvas em data/benchmark_aflw2000.json, 1 descartadas
```

A descartada é a `image00032` (pitch −300°, passo 5.11). Entre as 19, a `image00010` e a `image00036` aparecem assim:

```json
{
  "nome_arquivo": "image00010.jpg",
  "Pitch_real": -50.54458148082077,
  "Yaw_real": -68.64054613955508,
  "Roll_real": -59.20797293349743,
  "Pitch_medido": null,
  "Yaw_medido": null,
  "Roll_medido": null
}
```

O arquivo fica em `data/`, que não é versionado: é resultado gerado, e qualquer pessoa o recria rodando `python scripts/05_benchmark_aflw2000.py`.

### 5.14 Taxa de detecção

Script: [`scripts/06_metricas_aflw2000.py`](scripts/06_metricas_aflw2000.py). Ele lê o JSON do `05` com `json.load` e calcula as métricas.

**Em uma frase:** a taxa de detecção é a porcentagem das fotos avaliadas em que o MediaPipe encontrou o rosto.

```python
detectadas = 0
for pose in poses:
    if pose['Pitch_medido'] is not None:
        detectadas += 1
taxa = detectadas / len(poses) * 100
```

Decisões:

- **`is not None`, e não `if pose['Pitch_medido']:`.** Um ângulo medido de `0.0` é um rosto de frente, e o `if` sozinho trataria esse zero como falso, contando o rosto como não detectado. O `is not None` só separa a ausência de medição. Basta olhar um dos três ângulos, porque o `05` põe `None` nos três juntos quando o MediaPipe não acha rosto.
- **As descartadas ficam fora do total.** Elas saem pelo filtro de ±99° (passo 5.12) antes de o MediaPipe rodar: não há medição, então não há acerto nem falha para contar. Somá-las ao total faria cada anotação quebrada pesar como uma falha do modelo. Os artigos também calculam sobre as fotos que sobram depois do filtro.

Saída com as 20 primeiras fotos (`LIMITE = 20` no `05`):

```text
Fotos avaliadas: 19 (1 descartadas pelo filtro de ±99°)
Rosto detectado: 17 de 19 (89.5%)
```

As duas não detectadas são a `image00010` e a `image00036`, rostos de perfil com yaw perto de −68°.

### 5.15 MAE por ângulo

**Em uma frase:** o MAE (erro absoluto médio) diz quantos graus o MediaPipe errou, em média, sem importar se errou para mais ou para menos.

Para cada foto detectada, o erro é `|medido − real|`, e o MAE é a média desses erros. O trecho do yaw (pitch e roll seguem o mesmo padrão):

```python
erros_yaw = []
for pose in poses:
    if pose['Yaw_medido'] is not None:
        erros_yaw.append(abs(pose['Yaw_medido'] - pose['Yaw_real']))

mae_yaw = sum(erros_yaw) / len(erros_yaw)

mae_medio = (mae_yaw + mae_pitch + mae_roll) / 3
```

O **MAE médio** é a média dos três ângulos, o número que os artigos do passo 5.12 usam para comparar métodos (3DDFA 7,4°, FAN 9,1°, Dlib 15,8°).

Decisões:

- **`abs()` em cada erro, antes da média.** Sem ele, erros com sinais opostos se cancelam: um modelo que erra +20° numa foto e −20° em outra sairia com erro médio 0°.
- **Só as fotos detectadas.** Sem medição não há erro para calcular. As fotos sem rosto já estão na taxa de detecção (passo 5.14), e as duas métricas são lidas juntas.

Saída com as 20 primeiras fotos (17 detectadas):

```text
MAE Yaw: 3.14°
MAE Pitch: 5.72°
MAE Roll: 3.89°
MAE médio: 4.25°
```

Com 17 fotos o resultado ainda não permite conclusões. Os números com o dataset inteiro estão no passo 5.17.

### 5.16 RMSE por ângulo

**Em uma frase:** o RMSE também mede o erro médio em graus, mas eleva cada erro ao quadrado antes da média, e por isso os erros grandes pesam muito mais.

A conta: eleva cada erro ao quadrado, tira a média e tira a raiz quadrada (que volta o resultado para graus).

```python
soma = 0
for erro in erros_yaw:
    soma += erro ** 2
rmse_yaw = math.sqrt(soma / len(erros_yaw))
```

**Por que medir os dois:** duas listas de erros podem ter o mesmo MAE e RMSE diferentes:

| Erros | MAE | RMSE |
|---|---|---|
| 3°, 3°, 3°, 3° | 3° | 3° |
| 1°, 1°, 1°, 9° | 3° | 4,58° |

O RMSE é sempre maior ou igual ao MAE, e só é igual quando todos os erros são iguais. Quanto maior a diferença entre os dois, mais erros grandes existem escondidos na média. Para o guardrail isso importa: um erro de 9° numa foto pode aprovar uma pose que deveria ser reprovada.

**Cuidado no código:** o `soma = 0` é zerado antes de cada ângulo. Sem isso, o RMSE do pitch somaria também os quadrados do yaw, e o resultado sairia errado sem nenhuma mensagem de erro.

Saída com as 20 primeiras fotos (17 detectadas):

| Ângulo | MAE | RMSE | Diferença |
|---|---|---|---|
| Yaw | 3,14° | 5,07° | +1,9° |
| Pitch | 5,72° | 7,40° | +1,7° |
| Roll | 3,89° | 7,30° | **+3,4°** |
| Média | 4,25° | 6,59° | |

**O que o RMSE mostrou:** o roll tem a maior diferença. Os dois maiores erros de roll são a `image00004` (22,1°) e a `image00022` (17,7°), e as duas têm yaw real perto de −70°, quase de perfil. É o *gimbal lock* do passo 5.11: perto do perfil, pitch e roll se misturam. O MAE de roll (3,89°) escondia esses dois casos.

### 5.17 Resultado com as 1.969 fotos

Com `LIMITE = None` no `05`, o benchmark roda no dataset inteiro:

```bash
python scripts/05_benchmark_aflw2000.py   # mede e grava o JSON
python scripts/06_metricas_aflw2000.py    # calcula as métricas
```

```text
Fotos avaliadas: 1969 (31 descartadas pelo filtro de ±99°)
Rosto detectado: 1750 de 1969 (88.9%)
```

| Ângulo | MAE | RMSE |
|---|---|---|
| Yaw | 3,82° | 5,88° |
| Pitch | 6,95° | 10,80° |
| Roll | 4,26° | 7,95° |
| **Média** | **5,01°** | **8,21°** |

**As contagens conferem com o protocolo e com as medições anteriores:**

- **1.969 avaliadas e 31 descartadas:** o mesmo número do Hopenet (*"Only 31 images are not used from the 2000 images"*), então o filtro de ±99° está igual ao dos artigos.
- **1.750 detectadas:** a contagem do passo 5.10 deu 1.755 fotos com rosto nas 2.000. Tirando as 5 detectadas que o filtro descarta (passo 5.12), sobram 1.750.

**O pitch é o ângulo com mais erro:** é o maior MAE e o maior RMSE. O RMSE de 10,80°, bem acima do MAE, indica erros grandes em parte das fotos.

**Comparação com os artigos (MAE médio no AFLW2000):**

| Método | MAE médio |
|---|---|
| **MediaPipe (este projeto)** | **5,01°** |
| 3DDFA | 7,4° |
| 68 pontos anotados do dataset | 8,7° |
| FAN | 9,1° |
| Dlib | 15,8° |

**Ressalva:** o MAE do MediaPipe é calculado só sobre as 1.750 fotos em que ele encontrou o rosto. As 219 não detectadas tendem a ser as mais difíceis (rostos de perfil, passo 5.11), e os artigos não dizem como contaram as falhas dos detectores (passo 5.12). Por isso, a comparação indica que o MediaPipe está na faixa dos métodos baseados em pontos do rosto, mas não prova que ele é melhor que eles.

### 5.18 Gráficos: ângulo real × ângulo medido

Esta seção responde à segunda pergunta do passo 5.1: *em que faixa de ângulos o MediaPipe é confiável?*

**Em uma frase:** cada foto detectada vira um ponto (ângulo real, ângulo medido). Se o MediaPipe acertasse tudo, todos os pontos cairiam na diagonal, e a distância de cada ponto até ela é o erro daquela foto.

<p align="center"><img src="docs/real_x_medido_yaw.png" alt="Yaw real × yaw medido, com as faixas de ± MAE e ± RMSE" width="520"></p>
<p align="center"><img src="docs/real_x_medido_pitch.png" alt="Pitch real × pitch medido, com as faixas de ± MAE e ± RMSE" width="520"></p>
<p align="center"><img src="docs/real_x_medido_roll.png" alt="Roll real × roll medido, com as faixas de ± MAE e ± RMSE" width="520"></p>

**Como ler:**

| Elemento | O que mostra |
|---|---|
| ponto azul | uma foto: o ângulo real (`.mat`) no eixo horizontal e o medido (MediaPipe) no vertical |
| diagonal cinza tracejada | medido = real, o acerto perfeito |
| faixa vermelha pontilhada | diagonal ± MAE: o erro típico. Quanto mais "gorda" a nuvem, mais larga a faixa |
| faixa laranja (traço e ponto) | diagonal ± RMSE. Fica sempre por fora da vermelha, e quanto mais por fora, mais erros grandes existem |

**Como as linhas são desenhadas** ([`scripts/06_metricas_aflw2000.py`](scripts/06_metricas_aflw2000.py)), no exemplo do yaw:

```python
fig, eixo = plt.subplots(figsize=(7, 7))
eixo.scatter(reais, medidos, s=5, alpha=0.4)
eixo.plot([-90, 90], [-90, 90], color='gray', linestyle='--')
eixo.plot([-90, 90], [-90 + mae_yaw, 90 + mae_yaw], color='red', linestyle=':', label=f'± MAE ({mae_yaw:.1f}°)')
eixo.plot([-90, 90], [-90 - mae_yaw, 90 - mae_yaw], color='red', linestyle=':')
eixo.plot([-90, 90], [-90 + rmse_yaw, 90 + rmse_yaw], color='orange', linestyle='-.', label=f'± RMSE ({rmse_yaw:.1f}°)')
eixo.plot([-90, 90], [-90 - rmse_yaw, 90 - rmse_yaw], color='orange', linestyle='-.')
eixo.set_aspect('equal')
fig.savefig('docs/real_x_medido_yaw.png', dpi=150)
```

- A linha do MAE é a diagonal deslocada para cima e para baixo: somar o MAE só ao **y** (medido) sobe a linha inteira, que continua paralela.
- `alpha=0.4` deixa os pontos meio transparentes, e onde muitos se sobrepõem a cor fica mais escura.
- `set_aspect('equal')` dá o mesmo tamanho a 1° nos dois eixos. Sem isso, a diagonal não sai a 45°.
- Um gráfico por arquivo, e não os três lado a lado, para cada um ficar grande o bastante para ser lido.

**O que os gráficos mostram:**

| Ângulo | ± MAE | ± RMSE | Fotos dentro de ± MAE | Fotos dentro de ± RMSE |
|---|---|---|---|---|
| Yaw | 3,8° | 5,9° | 65% | 80% |
| Pitch | 7,0° | 10,8° | 68% | 83% |
| Roll | 4,3° | 8,0° | 73% | 86% |

- **Yaw:** a nuvem mais fina, colada na diagonal de −75° a +75°.
- **Pitch:** a nuvem mais "gorda", com a maior parte das fotos entre −25° e +25°. O MediaPipe também não mede inclinações grandes: o pitch medido vai só de −32° a +44°, enquanto o pitch real das mesmas fotos vai de −67° a +70°.
- **Roll:** a nuvem é fina, mas tem pontos soltos longe dela. Por isso o RMSE (8,0°) fica quase no dobro do MAE (4,3°).

**Por que estes gráficos, e não barras com o erro por faixa:** a primeira versão usava barras com o MAE de cada faixa de 10° e retas horizontais nos limites do guardrail. As retas não faziam sentido: o limite de ±5° é um limite do **ângulo da cabeça**, e não do erro, então comparar a altura de uma barra de erro com os 5° só comparava dois números que, por acaso, estão os dois em graus. No gráfico real × medido, os dois eixos são ângulos, e o erro aparece direto, como a distância até a diagonal.

O `06` também imprime no terminal o MAE e o RMSE por faixa de 10° do ângulo medido, como apoio para a leitura dos gráficos.

**Para o guardrail:** a margem de segurança vai usar o **RMSE**, e não o MAE. Com o MAE, cerca de 1 foto em cada 3 erra mais do que a margem. Com o RMSE, ficam de fora de 14% a 20%. O MAE continua servindo para comparar com os artigos (passo 5.17).

### 5.19 O que a documentação do MediaPipe diz sobre a precisão da pose

Antes de tirar conclusões do benchmark, a documentação do MediaPipe foi conferida (dezembro de 2026) para saber o que o Google promete sobre a matriz de pose.

| Ponto | O que a fonte diz | Fonte |
|---|---|---|
| Para que serve a matriz | *"transformation matrices to perform the transformations required for effects rendering"*; usos citados: *"apply facial filters and effects, and create virtual avatars"* | [Face Landmarker: visão geral](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) |
| Para que serve o modelo de pontos | *"The primary intended application is AR entertainment"* (realidade aumentada para entretenimento) | *model card* do Face Mesh V2 |
| O que o *model card* mede | erro dos 478 pontos do rosto: 2,62% da distância entre os olhos, em 1.700 amostras de 17 regiões do mundo. Nada sobre a pose | *model card* do Face Mesh V2 |
| Precisão dos ângulos (pitch, yaw, roll) em graus | **não é informada** na página oficial nem nos três *model cards* | todas as fontes desta tabela |
| Fora do escopo | *"This model is not intended for human life-critical decisions"*; *"Predicted face landmarks do not provide facial recognition or identification"* | *model card* do Face Mesh V2 |
| Fora do escopo | *"Any form of surveillance or identity recognition is explicitly out of scope and not enabled by this technology"* | *model card* do BlazeFace (detector de rosto) |
| Rostos que o modelo não atende | *"looking away from the camera (more than 80°)"*, *"inclined from the vertical orientation (more than 8°)"*, *"only partially visible (less than 50% of the face)"* | *model card* do Face Mesh V2 |

**Sobre as fontes:** a página oficial do Google aponta, na coluna *Model Cards*, para o [repositório do modelo no Hugging Face](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker). Esse repositório guarda os PDFs originais dos *model cards*, assinados por autores do Google. Os trechos acima foram conferidos **no texto dos PDFs** ([Face Mesh V2](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf), de 15/09/2022, e [BlazeFace Short Range](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/MediaPipe%20BlazeFace%20Model%20Card%20%28Short%20Range%29.pdf)), e não só no resumo da página do repositório.

**O que isso muda na leitura do benchmark:**

- O Google apresenta a matriz como ferramenta para **efeitos visuais** e **não publica a precisão dos ângulos**. Usar o MediaPipe para verificar a pose de uma foto de documento é um uso que ele não promete nem valida. Este benchmark mede justamente o que a documentação não informa.
- **O que os dados permitem afirmar:** contra as anotações do AFLW2000-3D, o MediaPipe difere em média 3,8° no yaw, 7,0° no pitch e 4,3° no roll (passo 5.17).
- **O que os dados não permitem afirmar:** que o MediaPipe atende ou não atende aos ±5° do perfil *documento*. As anotações do AFLW2000-3D vêm de um modelo 3D ajustado à foto, e não de um sensor, e também têm erro: os artigos citam 8,7° de erro médio para a pose calculada com os 68 pontos anotados do próprio dataset (passo 5.12). As fotos também não são de documento: são imagens da internet, de 450×450 pixels, com poses e luz quaisquer. Parte da diferença medida pode ser erro do gabarito, e não do MediaPipe.
- **Para uma resposta firme sobre o perfil *documento*:** seria preciso um gabarito medido com mais precisão, como um dataset com pose medida por sensor ou fotos tiradas em ângulos controlados.

---

## Estrutura

```text
images_positions/
├── data/                              # não versionado
│   ├── AFLW2000-3D/                   # dataset do benchmark (passo 5.6)
│   ├── benchmark_aflw2000.json        # resultado do 05, lido pelo 06
│   └── *.jpg                          # imagens de teste
├── docs/
│   ├── img/pitch-yaw-roll.svg         # ilustração dos três ângulos
│   ├── matriz-rotacao.html            # animação: matriz de rotação
│   ├── angulos-com-sinal.html         # animação: sinal dos ângulos
│   ├── gimbal-lock.html               # animação: gimbal lock
│   └── real_x_medido_*.png            # gráficos do benchmark (yaw, pitch, roll)
├── models/                            # não versionado
│   └── face_landmarker.task           # modelo do MediaPipe (passo 2)
└── scripts/
    ├── 00_baixar_dataset_aflw2000-3d.py   # baixa o AFLW2000-3D
    ├── 01_detectar_landmarks.py           # rosto e 478 pontos
    ├── 02_calcular_angulos.py             # pitch, yaw e roll
    ├── 03_ler_pose_aflw2000.py            # lê a pose de um .mat
    ├── 04_buscar_poses_aflw2000.py        # busca fotos com yaw ou roll grande
    ├── 05_benchmark_aflw2000.py           # pose real × medida, grava o JSON
    └── 06_metricas_aflw2000.py            # taxa de detecção, MAE, RMSE e gráficos
```

## Roteiro

- [x] Ambiente Python e dependências
- [x] Download e verificação do modelo
- [x] Detectar o rosto e os pontos faciais (*landmarks*)
- [x] Calcular pitch, yaw e roll
- [ ] Medir a precisão contra dataset com ângulos reais (AFLW2000-3D; MAE / RMSE)
- [ ] Guardrail com perfis *documento* e *cadastro*, limites revistos pelo benchmark
- [ ] Interface para o usuário enviar imagens
- [ ] Suporte a vídeo
- [ ] Testes automatizados

## Referências

- [MediaPipe Face Landmarker: visão geral](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)
- [MediaPipe Face Landmarker: guia Python](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker/python)
- [MediaPipe API Python: `FaceLandmarkerResult`](https://developers.google.com/edge/api/mediapipe/python/mp/tasks/vision/FaceLandmarkerResult)

**Protocolo de avaliação no AFLW2000-3D (passo 5.12):**

- [Ruiz, Chong e Rehg, *Fine-Grained Head Pose Estimation Without Keypoints* (Hopenet), CVPRW 2018](https://arxiv.org/abs/1710.00925)
- [Hempel, Abdelrahman e Al-Hamadi, *6D Rotation Representation for Unconstrained Head Pose Estimation* (6DRepNet), ICIP 2022](https://arxiv.org/abs/2202.12555)

**Documentação do MediaPipe sobre a pose (passo 5.19):**

- [MediaPipe Face Landmarker: visão geral (finalidade da matriz de transformação)](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)
- [Repositório do Face Landmarker no Hugging Face (indicado pela página oficial)](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker)
- [*Model card* do Face Mesh V2 (PDF, Google, 2022)](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf)
- [*Model card* do BlazeFace Short Range (PDF, Google)](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/MediaPipe%20BlazeFace%20Model%20Card%20%28Short%20Range%29.pdf)

**Normas e limites de pose (passo 5.5):**

- [NIST, IFPC 2025: perfis da ISO/IEC 39794-5 e rascunho da ISO/IEC 25447](https://pages.nist.gov/ifpc/2025/presentations/12.pdf)
- [ICAO, TAG/MRTD 18, WP10: *corrigendum* da ISO/IEC 19794-5 (roll ±8°)](https://www.icao.int/Meetings/TAG-MRTD/Documents/Tag-Mrtd-18/TagMrtd18_wp10.pdf)
- [ICAO, TAG/MRTD 17, WP009: limite das ferramentas de controle de qualidade em ±5°](https://www2023.icao.int/Meetings/TAG-MRTD/Documents/Tag-Mrtd-17/TagMrtd17_WP009.pdf)
- [ICAO: perfil de aplicação da ISO/IEC 39794-5](https://icao.int/Security/FAL/TRIP/PublishingImages/Pages/Publications/ICAO%20TR%20-%2039794-5%20eMRTD%20Application%20Profile.pdf)
- [IDEMIA, EAB 2021: limites operacionais de qualidade facial](https://eab.org/files/events/2021-11-16-18_Face_Image_Quality/20211117_10_Stephane_Gentric_IDEMIA.pdf)

## Autor

Rodrigo Ribeiro Carvalho
