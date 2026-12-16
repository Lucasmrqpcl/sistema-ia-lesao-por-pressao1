# Classes adicionais e separação por paciente

O modelo atual foi treinado apenas para `estagio1`, `estagio2`, `estagio3` e
`estagio4`. A interface agora aceita três categorias de rejeição na triagem:

- `sem_lesao`
- `nao_classificavel`
- `imagem_inadequada`
- `lesao_tissular_profunda`
- `relacionada_a_dispositivo_medico`
- `em_membrana_mucosa`
- `possivel_diagnostico_diferencial`

Essas categorias ainda não são uma saída aprendida pelo modelo. Elas são uma
barreira explícita para não transformar uma foto sem lesão, sem profundidade
visível ou com baixa qualidade em um estágio inventado.

`Lesão tissular profunda`, `Relacionada a dispositivo médico` e `Em membrana
mucosa` também não devem ser convertidas automaticamente em Estágios 1–4.
Quando houver suspeita de dermatite associada à incontinência, lesão terminal de
Kennedy ou outra causa, use `possivel_diagnostico_diferencial` e encaminhe para
avaliação profissional.

Antes de treinar essas classes, um profissional deve revisar cada imagem e
registrar pelo menos:

```text
arquivo, paciente_id_anonimizado, rótulo, revisor, data_revisao, observação
```

O `paciente_id_anonimizado` é obrigatório para separar pacientes, não apenas
arquivos. Todas as imagens de um mesmo paciente devem permanecer no mesmo
conjunto (treino, validação ou teste). O conjunto de teste deve ser congelado
antes do treinamento.

Rótulos conflitantes e imagens duplicadas devem ser resolvidos pelo revisor;
até lá, o pipeline `treinar_estagios34.py` os exclui automaticamente e não
apaga os arquivos originais.
