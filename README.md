# 🩺 Artificial Intelligence System for Pressure Injury Identification (PI) (BETA)

⚠️ Sensitive Content Notice

This project uses real images of pressure injuries, which may be graphic or uncomfortable for some people. The images are used exclusively for educational, scientific, and research purposes, within a healthcare context.

## 📌 Project Description

This project aims to develop an Artificial Intelligence (AI) system capable of identifying pressure injuries (PI) and automatically classifying their stage from image analysis.

The system is intended to support healthcare students and professionals, especially nursing students and professionals, in the visual recognition of pressure injuries, contributing to:

- Diagnostic support
- Clinical learning
- Standardization of injury assessment
- Reduction of human errors when identifying PI stage

## 🎯 System Objectives

- Explore the classification of images already suspected to show pressure injuries (the model has no healthy-skin class)
- Automatically classify PI stages (e.g., Stages I, II, III, and IV)
- Use Computer Vision and Machine Learning techniques
- Serve as a foundation for academic, scientific, or clinical prototype projects

## 🧠 Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Scikit-learn
- Visual Studio Code
- Git & GitHub

## Run locally

Tested with Python 3.13. From the project root on Windows:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5000. The development server binds to localhost;
debug mode is off unless `FLASK_DEBUG=1` is explicitly set.

The repository includes the models needed for inference: `modelo_lpp_multibase.keras`,
`modelo_lpp_tela.keras`, `classificador_dino.npz`, `ridge_base.npz`,
`dino_small.onnx` and `dino_base_u8.onnx`. The original model and its Stage 3/4
specialist are retained as a fallback. See [THIRD_PARTY.md](THIRD_PARTY.md)
for the DINOv2 weights' provenance and license.

Uploaded photos, caches, external image downloads and intermediate training arrays
are not versioned. Existing original training images remain in `dataset/`.
To reproduce experiments, download the external datasets and generate the
intermediate files in the order described in [EXPERIMENTO_LPP.md](EXPERIMENTO_LPP.md).
`testar_multibase.py` also requires those generated predictions and datasets.

Checks that work with a fresh clone and the installed dependencies:

```powershell
.\.venv\Scripts\python.exe testar_triagem.py
.\.venv\Scripts\python.exe testar_conflito_mapa.py
.\.venv\Scripts\python.exe testar_api.py
```

`auditar_split_pacientes.py` currently reports a missing patient manifest.
File-level splits do not establish independence between patients.

## 📂 Project Structure

- `dataset/` → Images used for training and validation
- `treinar_modelo.py` → Model training script
- `testar_imagem.py` → Script for testing individual images
- `modelo_lesao_lpp.h5` → Trained model
- `teste.jpg` → Test image

## ⚕️ Ethical Note

This system does not replace medical or nursing diagnosis. It is intended for educational and experimental use and must always be supplemented by assessment from a qualified professional.

## Relatório de análise

The default app now combines MobileNetV2 and DINOv2 Small, with an optional
DINOv2 Base verifier for agreeing predictions. Guided triage, image-only mode,
capture-quality checks and an experimental screen-photo mode are available.
The current exploratory comparison is documented in [EXPERIMENTO_LPP.md](EXPERIMENTO_LPP.md).
On its 318-image comparison set, the integrated rule reached 244/318 correct
top predictions and 154/176 correct accepted predictions at the 70% threshold.
These samples informed model selection; they are not an independent clinical test.

### Original model evaluation (historical baseline)

The following numbers describe the original model, not the current default ensemble.

The web app reports the image model and the guided triage separately:

- image confidence: the highest softmax probability from `modelo_lesao_lpp.h5`;
- triage rule: marked as completed when the guided questions select a stage;
- agreement: indicates whether the two methods selected the same stage.

The app uses a 70% image-confidence threshold measured on the local validation set. Predictions below that threshold are shown as `Não conclusivo` instead of forcing a stage. On the current 231-image validation set, the unrestricted accuracy was 77.9%; among predictions accepted at 70% or above, accuracy was 85.9% with 58.4% coverage. These are prototype metrics, not clinical validation results.

To reproduce the balanced evaluation, run `py avaliar_modelo.py`. The generated methodology and results are documented in `relatorio_validacao_100_por_estagio.md`.

To audit exact duplicates and conflicting labels before retraining, run `py auditar_dataset.py`.

Para treinar o classificador auxiliar de Estágio 3 × Estágio 4, depois de
auditar os rótulos, execute `py treinar_estagios34.py`. O arquivo
`modelo_estagios34.keras` é carregado automaticamente pelo app quando existe.
O script remove conflitos e duplicatas entre treino e validação, mas não pode
garantir separação por paciente sem um `paciente_id_anonimizado`; veja
`dataset/ROTULAGEM_NOVAS_CLASSES.md`.

O comando `py auditar_split_pacientes.py` verifica o manifesto e falha se um
paciente aparecer em mais de um split. Sem esse manifesto, ele informa que a
separação por paciente ainda não pode ser comprovada.

A interface também permite registrar `Sem lesão`, `Não classificável` e
`Imagem inadequada` como categorias informativas. Elas não são classes
aprendidas até que existam imagens revisadas por profissional para treinamento
e teste.

O fluxo clínico também contempla `Lesão tissular profunda`, `Relacionada a
dispositivo médico`, `Em membrana mucosa` e `Possível diagnóstico diferencial`, seguindo a atualização de Velozo et
al. (2025), disponível nos [Anais Brasileiros de Dermatologia](https://doi.org/10.1016/j.abdp.2025.501187).
O app aplica ainda um filtro técnico conservador para resolução, brilho,
contraste e detalhes; esse filtro sinaliza captura inadequada, não diagnostica
lesão.

## Retreinamento com fonte externa

O script `baixar_dataset_externo.py` baixa 267 imagens reais do [Pressure Injury
Photograph Dataset](https://doi.org/10.6084/m9.figshare.31389832), publicado com
licença CC BY 4.0 e rótulos por consenso de especialistas. O conjunto é salvo
separadamente em `dataset/externo_figshare`.

`treinar_modelo_externo.py` cria `modelo_lesao_lpp_externo.keras`, mantendo 55
imagens externas como teste intacto. `adaptar_modelo_externo.py` faz uma segunda
tentativa partindo do modelo atual, com taxa de aprendizado baixa. Os modelos
candidatos não substituem automaticamente o modelo ativo: a escolha deve
considerar desempenho interno e externo, não apenas confiança ou cobertura.

Após a captura, o app também exibe uma região de interesse experimental usando
Grad-CAM do classificador (`localizacao_lesao.py`). O recorte e o mapa de
atenção ajudam a conferir onde a rede concentrou a análise. Como o dataset
atual não possui máscaras clínicas, essa saída não é uma segmentação anatômica
validada e não substitui a inspeção da ferida. Quando a ativação cobre a foto
inteira ou fica instável, o app informa que não encontrou um recorte confiável
e mantém a análise sem recorte automático.
