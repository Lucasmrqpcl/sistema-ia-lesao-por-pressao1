# Pressure Injury Staging — Experimental AI Prototype

**Computer vision, guided assessment questions, and transparent model reporting in a local web application.**

This project explores how image classifiers and structured questions can support the study of pressure injury staging. A Flask application combines MobileNetV2 and DINOv2 predictions, checks capture quality, and presents the image result alongside a guided assessment workflow. The repository includes inference models, training and evaluation scripts, dataset audit tools, and experiment reports.

The project is intended for education and research in nursing, healthcare, and applied machine learning. **It is an experimental prototype, not a clinically validated diagnostic system.** Its image classifiers distinguish four stage labels; they cannot establish whether an arbitrary image contains a pressure injury. **The application interface remains in Brazilian Portuguese.**

> **Content notice:** The repository contains real pressure injury photographs that may be graphic.

[Features](#features) · [Model pipeline](#model-pipeline) · [Evaluation](#evaluation) · [Run locally](#run-locally) · [Tests](#tests) · [Limitations](#limitations)

## Features

- **Camera and file input.** Capture a frame or select an image, then review the selected area before analysis. File input remains available when camera access is unavailable.
- **Two analysis modes.** Image-only mode reports model output; the hybrid workflow combines it with up to four guided questions and exposes agreement, uncertainty, or the need for review.
- **Capture-quality checks.** Conservative checks flag insufficient resolution, extreme brightness, low contrast, or limited image detail.
- **Explicit uncertainty.** A 70% image-score threshold separates accepted image predictions from inconclusive ones. The hybrid result can still show a clearly marked provisional stage when its rules permit; a score is not a clinical probability.
- **Experimental screen-photo mode.** A separate combination addresses photographs of screens. Users review the framing and can switch between screen-photo and direct-photo analysis.
- **Conditional visual explanation.** Grad-CAM can show a region of interest from MobileNetV2. The app suppresses maps when the result is inconclusive or the referenced class does not match the displayed stage.
- **Detailed reports.** The interface separates image scores, questionnaire history, model information, quality findings, and agreement between the image and guided answers.

## Model pipeline

The image classifiers output scores for **Stages 1, 2, 3, and 4**. Guided questions can also produce informational outcomes such as no visible lesion, unstageable appearance, mucosal involvement, possible alternative causes, or uncertainty. These outcomes are not additional learned image classes.

| Path | Implemented behavior |
|---|---|
| Direct photo, default | Average the scores from the adapted MobileNetV2 and a kernel ridge classifier over frozen DINOv2 Small features. |
| Additional verifier | When those two models agree, consult the DINOv2 Base classifier. If all three agree, average their score vectors; otherwise retain the two-model result. |
| Screen photo | Combine 25% of the screen-adapted MobileNetV2 scores with 75% of the DINOv2 Small classifier scores. |
| Original-model fallback | Load `modelo_lesao_lpp.h5`, with the optional Stage 3/4 specialist, when original mode is requested or default-model initialization fails. |

The guided workflow asks about location, possible pressure, visible appearance, and a follow-up question adapted to that appearance. Unknown cause, conflicting descriptions, and incomplete assessment can lead to review rather than an accepted hybrid stage. The workflow is an educational adaptation, not a validated assessment instrument. Its implementation notes and references are in [TRIAGEM.md](TRIAGEM.md).

Grad-CAM explains only the MobileNetV2 component. It is neither an anatomical segmentation nor an explanation of the entire ensemble. Its automatically suggested region is not used to reclassify the image.

## Evaluation

The latest recorded direct-photo comparison uses **318 evaluation images** from three sources. It measures the image-classification rule before capture-quality filtering and guided questions.

| Metric | Recorded result |
|---|---:|
| Correct highest-scoring stage, across all images | 244 / 318 — **76.73%** |
| Predictions accepted at the 70% threshold | 176 / 318 — **55.35% coverage** |
| Correct predictions among accepted outputs | 154 / 176 — **87.50%** |
| Incorrect predictions among accepted outputs | 22 |
| Images below the acceptance threshold | 142 |

The 87.50% figure applies only to accepted predictions, not to all images or to the complete hybrid application. The evaluation samples informed model and rule selection, so these figures are exploratory and may overestimate performance on new patients.

Results are recorded in [comparacao_fusao.json](comparacao_fusao.json), under `direta.integrado`. [EXPERIMENTO_LPP.md](EXPERIMENTO_LPP.md) describes the experiments, earlier comparisons, screen-photo simulations, and reproduction steps. Historical baseline results are preserved separately in [relatorio_validacao_100_por_estagio.md](relatorio_validacao_100_por_estagio.md).

### Data used in the multibase experiment

| Source | Training images | Evaluation images |
|---|---:|---:|
| Original PIID-derived collection, after cleaning | 857 | 228 |
| Pressure Injury Photograph Dataset, Figshare | 212 | 55 |
| Selected and filtered Kaggle pressure-ulcer images | 105 | 35 |
| **Total** | **1,174** | **318** |

[manifesto_lpp.csv](manifesto_lpp.csv) records paths, groups, labels, and SHA-256 hashes. The experiment notes document source references and duplicate exclusions. These are file-level partitions: **patient-level separation has not been established** because the required patient manifest is missing.

## Run locally

The application was tested with **Python 3.13 on Windows**. Runtime dependencies are pinned in [requirements.txt](requirements.txt): Flask, TensorFlow/Keras, NumPy, Pillow, ONNX Runtime, and Requests.

```powershell
git clone https://github.com/Lucasmrqpcl/sistema-ia-lesao-por-pressao1.git
cd sistema-ia-lesao-por-pressao1
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open **http://127.0.0.1:5000**. Allow camera access when prompted, or select an image from your computer. Initialization can take time, and the repository is large because it includes inference weights. The Flask development server binds to localhost; debug mode is disabled unless `FLASK_DEBUG=1` is set.

The default app needs no external dataset download for inference. Included artifacts are:

| Purpose | Files |
|---|---|
| Default image classifier | `modelo_lpp_multibase.keras`, `dino_small.onnx`, `classificador_dino.npz` |
| Additional verifier | `dino_base_u8.onnx`, `ridge_base.npz` |
| Screen-photo model | `modelo_lpp_tela.keras` |
| Original-model fallback | `modelo_lesao_lpp.h5`, `modelo_estagios34.keras` |

To select the original model, set `$env:LPP_MODELO='original'` before starting the app. Set it to `'multibase'` and restart to return to the default. Setting `$env:LPP_VERIFICADOR='0'` disables the additional Base verifier.

## Repository guide

| Area | Main files |
|---|---|
| Web application and API | `app.py`, `templates/index.html`, `static/style.css` |
| Guided questions and decision paths | `triagem.py`, `TRIAGEM.md` |
| Score combination and feature extraction | `fusao_lpp.py`, `extrair_dino.py`, `extrair_base.py` |
| Experimental Grad-CAM visualization | `localizacao_lesao.py` |
| Training and evaluation | `treinar_*.py`, `avaliar_*.py`, `comparar_*.py` |
| Dataset auditing | `auditar_dataset.py`, `auditar_split_pacientes.py`, `manifesto_lpp.csv` |
| Experiment records | `EXPERIMENTO_LPP.md`, `comparacao_fusao.json`, `avaliacao_*.json` |
| Third-party model provenance | `THIRD_PARTY.md`, `licenses/DINOv2-LICENSE` |

The repository retains the original dataset already tracked by the project. Uploaded photos, Python caches, downloaded external datasets, intermediate feature/prediction arrays, and unselected candidate models are excluded from version control. This is a runnable application and source repository, not a complete archive of every local experiment artifact.

To reproduce training experiments, obtain the external datasets with the included download scripts, then follow the sequence in [EXPERIMENTO_LPP.md](EXPERIMENTO_LPP.md). The scripts generate intermediate arrays locally. Some experimental checks, including `testar_multibase.py`, require these generated predictions and datasets.

## Tests

From a fresh clone with the dependencies installed:

```powershell
.\.venv\Scripts\python.exe testar_triagem.py
.\.venv\Scripts\python.exe testar_conflito_mapa.py
.\.venv\Scripts\python.exe testar_api.py
```

These checks cover 53 guided decision paths, conflicts between descriptions and image/map outputs, model initialization, page and stylesheet responses, malformed requests, rejection of a low-quality capture, and available analysis modes. They verify software behavior, not clinical accuracy.

Dataset checks are available separately:

```powershell
.\.venv\Scripts\python.exe auditar_dataset.py
.\.venv\Scripts\python.exe auditar_split_pacientes.py
```

The patient-split audit currently exits with a nonzero status because `dataset/manifesto_pacientes.csv` is absent. Requirements for reviewed labels and anonymized patient identifiers are documented in [dataset/ROTULAGEM_NOVAS_CLASSES.md](dataset/ROTULAGEM_NOVAS_CLASSES.md).

## Limitations

- The classifiers have no healthy-skin, non-pressure-wound, or image-unsuitability classes. Capture checks and questionnaire outcomes do not solve this open-set classification problem.
- Stage 3/4 confusion remains a documented weakness. A photograph cannot establish every fact needed for staging.
- Reported scores are not validated probabilities of clinical correctness. The 70% threshold is an experimental operating choice.
- Patient-level independence and performance on a new clinical population remain unverified. Screen-photo simulations are not a clinical evaluation of real screen captures.
- Guided questions depend on user answers; the application cannot verify whether a professional assessment occurred.
- Grad-CAM is experimental and is not a wound boundary, depth measurement, or validated segmentation.

The system does not replace assessment by a qualified healthcare professional and should not be used to make treatment decisions.

## Sources and model attribution

Dataset sources, filtering decisions, and experiment references are documented in [EXPERIMENTO_LPP.md](EXPERIMENTO_LPP.md). [TRIAGEM.md](TRIAGEM.md) records the references used to design the educational questions. These supporting research notes retain their original language.

DINOv2 was developed by Meta / Facebook Research; the bundled ONNX exports were published by Xenova. Exact revisions, checksums, and the included Apache 2.0 license are documented in [THIRD_PARTY.md](THIRD_PARTY.md). Third-party licenses do not automatically apply to every project file or dataset.
