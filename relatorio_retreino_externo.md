# Relatório do retreinamento com imagens externas

## Fonte

Foram baixadas 267 imagens reais do **Pressure Injury Photograph Dataset**
(Figshare DOI `10.6084/m9.figshare.31389832`). A publicação informa coleta
hospitalar, consenso de três especialistas e licença CC BY 4.0. As imagens
foram mantidas separadas do dataset original e 55 foram reservadas para teste
externo.

## Modelos testados

| Modelo | Validação original limpa | Teste externo intacto | Cobertura externa ≥70% | Acurácia externa entre aceitas |
|---|---:|---:|---:|---:|
| Atual `modelo_lesao_lpp.h5` | 77,92% no conjunto original completo | 61,82% (34/55) | 50,91% | 82,14% |
| Candidato treinado com fonte externa | 73,68% (168/228) | **70,91% (39/55)** | **67,27%** | **86,49%** |
| Adaptação incremental do modelo atual | 75,44% (172/228) | 63,64% (35/55) | 49,09% | 85,19% |

O candidato externo generaliza melhor para essa fonte, mas perde desempenho na
validação original. Por isso ele **não foi ativado automaticamente** no app.
A adaptação incremental preservou parte do desempenho original, mas não melhorou
o teste externo o suficiente.

## Decisão

O modelo atual permanece ativo. O estado `Não conclusivo` continua sendo uma
proteção contra uma decisão forçada. Para reduzir esse estado de forma segura,
o próximo passo é coletar imagens capturadas pelo mesmo fluxo da câmera do
projeto, obter rótulos profissionais e criar um teste por paciente. Os 267
arquivos externos são úteis para desenvolvimento e comparação, mas não
representam sozinhos todos os cenários clínicos.

Os JSONs completos estão em `relatorio_retreino_externo.json` e
`relatorio_adaptacao_externa.json`.
