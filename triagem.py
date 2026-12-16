"""Triagem educacional. Fontes e decisões de implementação em TRIAGEM.md."""
INCERTA = 'Não sei avaliar'
OUTRA = 'Possível diagnóstico diferencial'
def pergunta(titulo, ajuda, *opcoes, duvida=INCERTA):
    return dict(titulo=titulo, ajuda=ajuda, opcoes=[*opcoes, ('Não sei', duvida)])

PERGUNTAS = {
    'inicio': pergunta('Onde está a marca ou ferida?',
        'Responda sem tocar na ferida nem retirar o curativo.',
        ('Na pele', 'causa'),
        ('Na parte úmida de dentro da boca, do nariz ou de outra cavidade', 'Em membrana mucosa'),
        ('Não vejo marca nem ferida', 'Sem lesão'),
        ('Não dá para ver na foto', 'Imagem inadequada')),
    'causa': pergunta('Houve pressão nesse local?',
        'Se você só tem a foto, marque “Não sei”. Você ainda poderá descrever a pele.',
        ('Sim, a pessoa ficou apoiada nesse ponto', 'aspecto'),
        ('Sim, uma máscara, tubo ou aparelho pressionou a pele', 'aspecto'),
        ('Não, foi outra causa, como umidade, corte ou queimadura', OUTRA), duvida='aspecto'),
    'aspecto': pergunta('Como está a pele?',
        'Se uma crosta ou camada de tecido esconde o fundo, escolha essa opção.',
        ('Pele fechada, sem bolha, só com uma mancha', 'marca'),
        ('Bolha, pele descascada ou ferida rasa', 'rasa'),
        ('Com uma ferida funda', 'profunda'),
        ('Uma crosta ou camada de tecido esconde a profundidade', 'Não classificável')),
    'marca': pergunta('Como é a mancha?',
        'Em pele escura, a mudança pode ser sutil. Use uma avaliação já feita, sem apertar a pele.',
        ('Roxa, vinho ou vermelho-escura e não desaparece', 'Suspeita de lesão tissular profunda'),
        ('De outra cor, e a equipe confirmou que não clareia à pressão', 'Estágio 1'),
        ('Clareia à pressão ou já sumiu', INCERTA)),
    'rasa': pergunta('O que você vê na bolha ou na ferida rasa?',
        'Se houver gordura, crosta ou tecido em grãos, não escolha as duas primeiras opções.',
        ('Bolha com líquido claro, inteira ou rompida, sem sangue', 'Estágio 2'),
        ('Fundo rosa ou vermelho, úmido e liso', 'Estágio 2'),
        ('Bolha com sangue ou fundo escuro sem tecido profundo visível', 'Suspeita de lesão tissular profunda'),
        ('Vejo outros tecidos', INCERTA)),
    'profunda': pergunta('O que a equipe de saúde encontrou no fundo da ferida?',
        'Considere o que a equipe viu exposto ou sentiu diretamente na ferida. Se não houve avaliação, escolha “Não sei”.',
        ('Atravessou a pele, mas a equipe descartou as estruturas abaixo', 'Estágio 3'),
        ('Osso ou cartilagem', 'Estágio 4'),
        ('Músculo, tendão, ligamento ou a camada que cobre o músculo', 'Estágio 4'),
        ('Só disseram que é funda ou que dá para ver gordura', INCERTA))
}

def interpretar(respostas):
    if not isinstance(respostas, list) or len(respostas)>4:
        raise ValueError('Respostas inválidas')
    etapa='inicio'
    resumo=[]
    for i in respostas:
        if etapa not in PERGUNTAS or type(i) is not int or not 0<=i<len(PERGUNTAS[etapa]['opcoes']):
            raise ValueError('Caminho inválido')
        pergunta_atual=PERGUNTAS[etapa]
        texto,etapa=pergunta_atual['opcoes'][i]
        resumo.append([pergunta_atual['titulo'],texto])
    if etapa in PERGUNTAS:
        raise ValueError('Triagem incompleta')
    if respostas[:2] == [0, 3]:
        # A descrição é útil, mas não estabelece o mecanismo da lesão.
        return 'Pressão não confirmada', resumo
    return etapa,resumo
