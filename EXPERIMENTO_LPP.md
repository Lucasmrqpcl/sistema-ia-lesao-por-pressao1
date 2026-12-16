# Experimento com três bases de imagens

## Dados e fontes

- [PIID](https://github.com/FU-MedicalAI/PIID), conjunto original do projeto. Foram usadas 857 imagens para treino e 228 para validação após a limpeza.
- [Pressure Injury Photograph Dataset](https://doi.org/10.6084/m9.figshare.31389832), Figshare, CC BY 4.0. Mantida a divisão anterior com 212 imagens de treino e 55 de avaliação.
- [Pressure Ulcer Stages Dataset](https://www.kaggle.com/datasets/sinemgokoz/pressure-ulcers-stages), Sinem Gokoz. A ficha do Kaggle informa Apache 2.0. O arquivo baixado contém 258 imagens. Só os diretórios Stage_I a Stage_IV entram no experimento. As outras 99 imagens não foram convertidas para nenhum estágio.
- A lista de [exclusões publicadas](https://github.com/yis9730/PI_Classification/blob/main/code/data_curation/kaggle_duplicate_exclusions.csv) removeu 18 dos 159 arquivos. O filtro local de semelhança visual (dHash de 256 bits e distância de Hamming de até 22 bits, incluindo reflexões) excluiu Stage_II_006.png. A exclusão é preventiva. Esse método pode perder duplicatas e excluir imagens diferentes.
- Foram separados 105 arquivos Kaggle para treino e 35 para avaliação com semente 42. O manifesto registra os arquivos utilizados e seus hashes. Os rótulos 0 a 3 representam os estágios 1 a 4. O manifesto prevalece sobre a contagem dos diretórios.
- [DINOv2 Small em ONNX](https://huggingface.co/Xenova/dinov2-small), conversão do [modelo da Meta](https://huggingface.co/facebook/dinov2-small). O experimento usa a foto inteira redimensionada para 224 × 224, preservando as bordas do enquadramento escolhido.

## Reprodução

Na raiz do projeto com os dados locais originais e o Figshare instalado, execute em ordem usando Python 3.13 e as dependências do projeto, requests e onnxruntime.

1. py obter_lpp.py
2. py preparar_lpp.py
3. py treinar_multibase.py
4. py comparar_lpp.py
5. py extrair_dino.py
6. py treinar_dino.py
7. py avaliar_dino.py

Ajuste de pesos e escolha de hiperparâmetros usam as linhas de treino. A primeira rede reaproveita os pesos do classificador original e ajusta as camadas finais por 15 épocas. O DINOv2 é congelado e recebe um classificador de regressão ridge com kernel, com regularização e escala escolhidas por validação cruzada interna. A escala não representa calibração clínica.

Os resultados são exploratórios. As amostras de avaliação foram usadas para comparar alternativas e algumas já participaram da avaliação de versões anteriores. Faltam identificadores para garantir separação por paciente e uma coorte independente para confirmar os ganhos. As métricas avaliam a imagem sem as perguntas mestre e sem o filtro de qualidade. Não medem a acurácia clínica do sistema híbrido. As classes não incluem pele sem lesão.

## Versão integrada ao protótipo

A versão padrão calcula a média simples dos quatro escores da MobileNetV2 reajustada e do classificador DINOv2. O especialista binário anterior ficou desativado nessa versão. Com ele, a combinação obteve 237/318 e 54/82 no estágio 4. Sem ele, obteve 244/318 e 67/82 no estágio 4. O mapa Grad-CAM explica somente o componente MobileNetV2 e pode se referir a um estágio diferente do sugerido pela média.

| Amostra | Anterior com especialista | Nova combinação |
|---|---:|---:|
| Validação original | 177/228 | 180/228 |
| Figshare | 33/55 | 41/55 |
| Kaggle | 15/35 | 23/35 |
| Todas as fotos, antes do limite | 225/318 (70,75%) | 244/318 (76,73%) |
| Acertos entre as previsões aceitas | 136/168 (80,95%) | 151/175 (86,29%) |
| Cobertura com limite de 70% | 168/318 (52,83%) | 175/318 (55,03%) |

| Estágio de referência | Anterior | Nova combinação |
|---|---:|---:|
| 1 | 48/57 | 49/57 |
| 2 | 58/79 | 63/79 |
| 3 | 66/100 | 65/100 |
| 4 | 53/82 | 67/82 |

Antes do limite, a nova combinação classificou 21 fotos do estágio 3 como estágio 4 e 15 do estágio 4 como estágio 3. Com o limite, 143 fotos ficaram inconclusivas e houve 24 erros entre as 175 aceitas. Estes dados não validam o uso para diagnóstico. Os testes das duas bases adicionais são partições das mesmas fontes usadas no treino. A comparação de alternativas sobre estas amostras pode superestimar o ganho em fotos futuras.

As matrizes de confusão estão em avaliacao_dino.json. As linhas correspondem aos rótulos e as colunas às previsões dos estágios 1 a 4. Compare atual com multibase_dino. O arquivo resultado_multibase.json avalia apenas o primeiro experimento de reajuste da MobileNetV2 sem especialista.

Para verificar o funcionamento, execute py testar_multibase.py. Esse teste usa um exemplo de alto escore por estágio e verifica a integração com a triagem. Para executar a versão anterior no PowerShell, defina $env:LPP_MODELO='original' antes de executar py app.py. Para voltar à versão nova, defina $env:LPP_MODELO='multibase' e reinicie. Se as dependências novas não carregarem, o aplicativo registra o erro e usa a versão anterior.

## Modo experimental para recapturas de telas

O aplicativo oferece uma seleção de foto de tela nos dois fluxos de análise. Uma faixa escura próxima da borda superior pode ativar a opção e sugerir um recorte. A pessoa precisa conferir o retângulo antes de enviar. Desmarcar a opção restaura a imagem inteira. A detecção não é segmentação e pode errar. O arquivo original é preferível.

A técnica explora variações de iluminação, cor, nitidez, rotação e moldura. Referência de pesquisa sobre robustez a alterações visuais [Hendrycks e colaboradores, AugMix](https://openreview.net/forum?id=S1gmrxHFvB). A simulação local usa transformações simples, sem reproduzir o algoritmo AugMix. Não foram adicionados pacientes ou rótulos clínicos. Cada uma das 1.174 imagens de treino recebeu uma versão simulada, mantendo as divisões por arquivo do manifesto.

A versão para tela combina 25% da MobileNetV2 com camadas finais reajustadas e 75% do DINOv2 com o classificador anterior. O novo classificador DINOv2 foi testado e não foi selecionado. Fotos diretas continuam com a combinação anterior. O limite permanece em 70%.

| Avaliação exploratória | Anterior | Modo tela |
|---|---:|---:|
| Fotos simuladas com maior escore correto | 231/318 | 245/318 |
| Estágio 1 com maior escore correto | 49/57 | 52/57 |
| Estágio 2 com maior escore correto | 45/79 | 58/79 |
| Estágio 3 com maior escore correto | 80/100 | 75/100 |
| Estágio 4 com maior escore correto | 57/82 | 60/82 |
| Respostas corretas entre as aceitas | 75/84 | 91/100 |
| Fotos originais com maior escore correto | 244/318 | 230/318 |

A comparação usa o enquadramento simulado inteiro, sem sugestão de recorte, controle de qualidade ou perguntas. Os mesmos dados foram usados para comparar candidatos. Os resultados não estimam desempenho em uma população independente nem em telas reais. As simulações de treino e avaliação seguem a mesma distribuição de alterações. Arquivos de referência em avaliacao_tela.json, entradas simulada00 e simulada75_1.

Para reproduzir após o experimento anterior, execute py treinar_tela.py, py treinar_mobile_tela.py e py avaliar_tela.py na raiz do projeto. Com o servidor local ativo, py testar_tela.py seguido do caminho da imagem compara os modos e a seleção sugerida. A captura do teste individual ficou fora do treino.

## Verificação adicional nas fotos diretas

A versão atual combina MobileNetV2 e DINOv2 Small. Quando os dois indicam a mesma classe em uma foto direta, consulta também um classificador ridge treinado com as 1.174 fotos de treino e características do [DINOv2 Base em ONNX](https://huggingface.co/Xenova/dinov2-base). Se os três concordarem, calcula a média dos três vetores de escores. Nos demais casos mantém a combinação anterior. A regra altera a decisão de aceitar ou pedir revisão sem trocar a classe mais pontuada. O limiar é 70%. O modo de tela mantém os dois modelos anteriores.

| Métrica nas 318 fotos originais | Antes | Depois |
|---|---:|---:|
| Classe de maior escore correta | 244 | 244 |
| Respostas aceitas | 175 | 176 |
| Acertos aceitos | 151 | 154 |
| Erros aceitos | 24 | 22 |
| Acertos entre aceitas | 86,29% | 87,50% |
| Acertos aceitos do estágio 1 | 38 | 40 |
| Sem conclusão automática | 143 | 142 |

Seis acertos antes inconclusivos passaram do limite. Três acertos e dois erros antes aceitos passaram a inconclusivos. A amostra orientou a escolha da regra depois de comparar variantes. A melhora é exploratória e pequena. O resultado não comprova benefício em pacientes novos. Os exemplos sintéticos de tela são versões das mesmas fotos e não representam novos pacientes. Os números acima avaliam o classificador antes dos filtros de captura e das respostas da triagem.

O aviso sobre bordas parciais sugere que o usuário confira a origem da foto. Não altera o recorte ou o modelo automaticamente. Foi testado com miniaturas de 100 por 100 pixels das 318 fotos originais e da captura de referência.

Para reproduzir após os experimentos anteriores, rode py extrair_base.py, py extrair_base_tela.py, py treinar_fusao.py e py comparar_fusao.py. Veja comparacao_fusao.json, chaves direta e tela, entradas atual e integrado. Para testar com o servidor local ativo, execute py testar_fusao.py. Para desativar a verificação, defina $env:LPP_VERIFICADOR='0' antes de iniciar o servidor.
