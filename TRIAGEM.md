# Perguntas mestre sobre lesões por pressão

A triagem faz até quatro perguntas. As três primeiras tratam do local, da pressão e da aparência. A quarta muda conforme a pele esteja fechada, com bolha ou ferida rasa, ou com uma ferida funda. O roteiro termina antes quando a resposta já exige revisão ou impede atribuir um estágio.

O roteiro é uma adaptação educacional. A redação, a ordem das perguntas e as saídas de dúvida são decisões do projeto. O roteiro não foi validado como instrumento clínico.

## Referências e aplicação

- [Velozo e colaboradores, Anais Brasileiros de Dermatologia, 2025, Parte I](https://www.anaisdedermatologia.org.br/pt-lesao-por-pressao-atualizacao-sobre-articulo-S2666275225001560). A tabela de classificação e as figuras 4 a 10 orientaram a separação entre pele íntegra, bolhas, ferida aberta, tecido que impede ver o fundo e localização em mucosa.
- [Edsberg e colaboradores, revisão do sistema de classificação, 2016](https://pubmed.ncbi.nlm.nih.gov/27749790/). O roteiro pergunta sobre a possível causa antes de sugerir um estágio. Uma foto isolada não estabelece a origem da ferida. Lesões relacionadas à umidade e ao uso de adesivos precisam de avaliação específica.
- [Guia VA/DoD, 2026, tabela I-1](https://www.healthquality.va.gov/HEALTHQUALITY/guidelines/WRC/PIP/PIP-CPG_2026-Guideline_Final_20261020.pdf#page=126). A distinção entre os estágios 3 e 4 considera a exposição ou identificação direta de estruturas profundas pelo profissional. O roteiro não orienta a pessoa a explorar a ferida. Quando a pressão de um dispositivo afeta a pele, o roteiro segue as perguntas de classificação. Em mucosas não atribui estágios numéricos.

## Limites e testes

Uma resposta sobre profundidade, gordura, cavidade ou túnel, sozinha, não leva ao estágio 4. Para os estágios 3 e 4 a interface pede informações de avaliação profissional. O sistema não consegue verificar se essa avaliação ocorreu. A seleção de uma estrutura específica é uma precaução do protótipo. Se o usuário desconhece a resposta, o resultado pede revisão e não atribui o estágio pela foto isolada.

A rota /analisar recebe a lista respostas com os índices das opções, iniciando em zero. O servidor percorre o mesmo roteiro da interface. Requisições antigas com apenas o campo triagem não geram um estágio híbrido. O histórico é devolvido na resposta para exibição nos detalhes.

Execute py testar_triagem.py para conferir os caminhos do roteiro e py testar_multibase.py para testar um exemplo de integração por estágio. Esses testes verificam o funcionamento do software. A avaliação dos modelos de imagem não mede o desempenho clínico da triagem.

Ao responder “Não sei” sobre pressão, a pessoa continua a descrever a pele. O resultado mantém a causa em aberto e solicita revisão, mesmo com um escore visual alto. A descrição de bolha ou ferida aberta gera um aviso se a imagem favorecer o estágio 1.
