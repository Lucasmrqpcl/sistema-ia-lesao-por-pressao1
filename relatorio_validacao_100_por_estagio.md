# Relatório de validação do modelo

Data da execução: 13/12/2026

Modelo: `modelo_lesao_lpp.h5`<br>
Entrada: 224 × 224 pixels<br>
Limiar de aceite: 70% de confiança

## Atualização clínica incorporada

Foi revisada a atualização de Velozo et al. (Anais Brasileiros de Dermatologia,
2025;100(5):501187; DOI
[10.1016/j.abdp.2025.501187](https://doi.org/10.1016/j.abdp.2025.501187)). O
fluxo agora diferencia explicitamente:

- Estágio 1: pele íntegra e eritema não branqueável, considerando que a
  alteração de cor pode ser menos evidente em pele escura;
- Estágio 2: perda parcial da derme, leito rosa/vermelho e ausência de gordura,
  granulação, esfacelo ou escara;
- Estágio 3: perda total, com gordura/granulação/epíbole, sem exposição ou
  palpação de estruturas profundas;
- Estágio 4: perda total com exposição ou palpação de fáscia, músculo, tendão,
  ligamento, cartilagem ou osso;
- `Não classificável`: escara/esfacelo ou necrose cobrem o leito e impedem
  determinar a profundidade;
- `Lesão tissular profunda`: descoloração persistente vermelho-escura, marrom ou
  púrpura ou bolha sanguinolenta;
- `Relacionada a dispositivo médico` e `Em membrana mucosa`: categorias que não
  devem ser forçadas para os Estágios 1–4.
- `Possível diagnóstico diferencial`: saída de segurança para suspeita de
  dermatite associada à incontinência, lesão terminal de Kennedy ou outra causa
  que exija avaliação profissional.

Essas categorias adicionais são triagem informativa no protótipo. O modelo
neural ainda foi treinado apenas nos quatro estágios e não deve ser apresentado
como classificador treinado dessas novas categorias. O artigo também destaca a
importância de pressão, fricção, cisalhamento, umidade, dispositivos e fatores
intrínsecos; por isso a imagem isolada continua insuficiente para fechar um
diagnóstico. O app também rejeita capturas tecnicamente inadequadas por sinais
conservadores de resolução, brilho, contraste e detalhe, sem interpretar esse
filtro como diagnóstico.

## Etapas executadas nesta revisão

- A auditoria encontrou dois pares de arquivos idênticos com rótulos conflitantes. Eles não foram apagados: o treinamento específico os exclui até que um profissional habilitado defina o rótulo correto.
- Foi treinado `modelo_estagios34.keras`, um classificador auxiliar exclusivo para Estágio 3 × Estágio 4.
- A validação desse classificador removeu os dois conflitos e também retirou uma duplicata entre treino e validação. Resultado: 409 imagens de treino e 134 imagens de validação, sem hash repetido entre os dois conjuntos.
- Na mesma validação limpa, o modelo original obteve 73,88% (99/134) e o classificador 3 × 4 obteve 75,37% (101/134), ganho de 1,49 ponto percentual. A matriz do classificador auxiliar foi: Estágio 3 real → 60 Estágio 3 e 12 Estágio 4; Estágio 4 real → 21 Estágio 3 e 41 Estágio 4.
- A aplicação passou a usar o classificador auxiliar quando a previsão original cai entre Estágios 3 e 4, mantendo a exigência de triagem para fechar esses estágios.
- A interface passou a reconhecer `Sem lesão`, `Não classificável` e `Imagem inadequada` como categorias informativas de triagem. Elas ainda não são classes aprendidas, pois não há imagens rotuladas por profissional para treiná-las.

O classificador específico melhora modestamente o resultado, mas não resolve a ambiguidade clínica. O ganho não deve ser apresentado como validação clínica.

## Resultado independente

O conjunto `dataset/validacao` tem 231 imagens reais, mas não possui 100 imagens em cada estágio. Por isso, esta é a medição independente mais honesta disponível no projeto.

| Estágio | Imagens | Acertos | Acurácia | Aceitas ≥70% | Acurácia entre aceitas |
|---|---:|---:|---:|---:|---:|
| Estágio 1 | 38 | 32 | 84,21% | 31 | 87,10% |
| Estágio 2 | 57 | 47 | 82,46% | 43 | 90,70% |
| Estágio 3 | 73 | 54 | 73,97% | 28 | 75,00% |
| Estágio 4 | 63 | 47 | 74,60% | 33 | 87,88% |
| **Total** | **231** | **180** | **77,92%** | **135 (58,44%)** | **85,93%** |

Quando a confiança ficou abaixo de 70%, o sistema marcou a imagem como `Não conclusivo` em vez de forçar um estágio. Isso deixou 96 imagens sem decisão automática.

## Amostra equilibrada com 100 imagens por estágio

Para atender ao pedido de 100 imagens por classe, foram avaliadas 400 imagens. A amostra contém todas as imagens de validação e foi completada com imagens do treino:

- 231 imagens de validação;
- 169 imagens de treino;
- 100 imagens por estágio.

Como parte dessas imagens foi usada no treinamento original, este resultado não é uma validação independente e não deve ser apresentado como desempenho clínico.

| Estágio | Imagens | Acertos | Acurácia | Aceitas ≥70% | Acurácia entre aceitas |
|---|---:|---:|---:|---:|---:|
| Estágio 1 | 100 | 82 | 82,00% | 80 | 87,50% |
| Estágio 2 | 100 | 80 | 80,00% | 71 | 90,14% |
| Estágio 3 | 100 | 73 | 73,00% | 33 | 78,79% |
| Estágio 4 | 100 | 78 | 78,00% | 53 | 92,45% |
| **Total** | **400** | **313** | **78,25%** | **237 (59,25%)** | **88,19%** |

## Matriz de confusão da validação independente

As linhas representam o estágio real e as colunas representam a previsão.

| Real \ Previsto | Estágio 1 | Estágio 2 | Estágio 3 | Estágio 4 |
|---|---:|---:|---:|---:|
| Estágio 1 | 32 | 6 | 0 | 0 |
| Estágio 2 | 5 | 47 | 4 | 1 |
| Estágio 3 | 0 | 2 | 54 | 17 |
| Estágio 4 | 0 | 2 | 14 | 47 |

O principal erro está entre Estágios 3 e 4. A matriz mostra 17 imagens reais de Estágio 3 classificadas como Estágio 4 e 14 imagens reais de Estágio 4 classificadas como Estágio 3.

## Auditoria dos dados

O dataset tem 1.091 imagens e quatro grupos de arquivos exatamente duplicados. Foram encontrados dois conflitos de rótulo relevantes:

- `Treino/estagio4/stage_4_44246.jpg` é exatamente igual a `validacao/estagio3/stage_3_98143.jpg`;
- `Treino/estagio3/stage_3_86929.jpg` é exatamente igual a `Treino/estagio4/stage_4_2650.jpg`.

Esses pares mostram que o mesmo conteúdo visual recebeu rótulos diferentes. Eles precisam ser revisados por um profissional e removidos ou corrigidos antes de um novo treinamento. O script `auditar_dataset.py` repete essa verificação.

## Por que Estágios 3 e 4 são difíceis

Clinicamente, os dois estágios não são separados apenas pela cor ou pelo tamanho visível da ferida. O Estágio 3 tem perda de espessura total, com gordura subcutânea visível, mas sem exposição de fáscia, músculo, tendão, ligamento, cartilagem ou osso. No Estágio 4, uma dessas estruturas profundas está exposta ou pode ser palpada. Se esfacelo ou escara encobrir a profundidade, o caso pode ser não classificável. [NPIAP](https://npiap.com/resource/resmgr/online_store/npiap_pressure_injury_stages.pdf), [AHRQ](https://www.ahrq.gov/patient-safety/settings/hospital/resource/pressureinjury/workshop/slides5.html)

Uma foto 2D muitas vezes não mostra o tecido profundo nem permite palpação. Por isso, imagens com escara, crosta, secreção ou enquadramento parcial podem ter aparência semelhante mesmo quando o rótulo clínico é diferente. Nos erros de maior confiança do modelo, essa sobreposição visual aparece claramente.

## Conclusão

O modelo funciona como protótipo de classificação de quatro estágios. O limiar de 70% aumenta a precisão das respostas aceitas, mas reduz a cobertura: o sistema prefere dizer `Não conclusivo` a forçar um estágio em uma imagem de baixa confiança.

Para aumentar a acurácia real, o próximo passo é obter mais imagens rotuladas por estágio, separar pacientes entre treino e teste, revisar especialmente os exemplos de Estágios 3 e 4 e treinar uma classe adicional para `sem lesão` ou `imagem inadequada`.

O plano técnico recomendado é: (1) revisar os conflitos de rótulo; (2) adicionar `não classificável` e `imagem inadequada`; (3) manter a pergunta clínica sobre exposição de músculo, tendão ou osso como uma etapa obrigatória para Estágio 4; (4) treinar um segundo classificador específico para Estágio 3 versus Estágio 4; e (5) avaliar por paciente, com um conjunto externo rotulado por profissionais.

Como proteção imediata, o app foi atualizado para não fechar Estágio 3 ou 4 somente pela imagem: quando a IA aponta um desses estágios sem triagem concluída, o resultado fica `Triagem necessária`. Com triagem coincidente, o estágio é exibido; com divergência, o resultado fica `Revisão necessária`.

## Teste funcional da aplicação

Além da avaliação estatística, foram enviadas quatro imagens reais de validação
ao endpoint `/analisar`, uma de cada estágio, com a triagem correspondente.
Todas as requisições retornaram HTTP 200 e o filtro de qualidade considerou as
quatro imagens adequadas. Os resultados foram:

| Caso | Resultado da API | Confiança da imagem | Estado |
|---|---|---:|---|
| Estágio 1 | Estágio 1 | 93,2% | Alta |
| Estágio 2 | Revisão necessária | 58,1% | Imagem não conclusiva |
| Estágio 3 | Estágio 3 | 91,4% | Alta |
| Estágio 4 | Revisão necessária | 62,7% | Imagem não conclusiva |

Os dois últimos resultados mostram o comportamento de segurança: uma imagem
abaixo do limiar de 70% não é transformada em um estágio apenas porque a
triagem foi preenchida.

## Localização experimental da lesão

Foi adicionada uma etapa de localização por Grad-CAM, usando a ativação do
classificador atual para sugerir uma caixa e um recorte da região que mais
influenciou a previsão. Nos quatro testes funcionais, a API retornou HTTP 200.
Os exemplos de Estágios 1, 2 e 3 produziram caixas estáveis; no exemplo de
Estágio 4 a ativação ficou ampla/instável e o sistema marcou a localização como
não confirmada. Isso é o comportamento esperado de segurança.

Essa etapa ainda não deve ser chamada de segmentação clínica: o dataset não
possui máscaras desenhadas por profissionais. Para validar ou usar o recorte
na própria classificação, será necessário criar máscaras/caixas de referência,
medir IoU/Dice e comparar o desempenho original versus recortado em um teste
por paciente e em uma fonte externa.

Após um teste visual em que o recorte cobria somente 8,2% da ferida, o algoritmo
foi ajustado para agrupar uma faixa maior de ativação e aplicar expansão mínima
de contexto. Em quatro imagens de validação, as caixas resultantes cobriram
24,8%, 30,9%, 46,0% e 88,4% das respectivas imagens. O valor não é uma medida
de área da ferida: é apenas uma caixa de interesse da rede e deve ser conferido
visualmente.

Este relatório é uma avaliação técnica do protótipo. Não é validação clínica e não substitui avaliação de profissional habilitado.
