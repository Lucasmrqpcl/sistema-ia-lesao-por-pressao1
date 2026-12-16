from triagem import PERGUNTAS, interpretar, INCERTA
from collections import Counter
finais=Counter()
def testar(etapa, caminho):
    assert len(caminho)<=4
    if etapa not in PERGUNTAS:
        saida,h=interpretar(caminho)
        assert len(h)==len(caminho)
        assert saida==('Pressão não confirmada' if caminho[:2]==[0,3] else etapa)
        finais[saida]+=1
        if saida.startswith('Estágio'):
            assert len(caminho)==4 and caminho[0]==0 and caminho[1] in (0,1)
        if saida=='Estágio 4':
            assert caminho[2]==2 and caminho[3] in (1,2)
        return
    assert PERGUNTAS[etapa]['opcoes'][-1][1]==('aspecto' if etapa=='causa' else INCERTA)
    for i,(_,prox) in enumerate(PERGUNTAS[etapa]['opcoes']):
        testar(prox,caminho+[i])
testar('inicio',[])
for caminho in ([0,3],[],[0],[False],[-1],[9],[0,0,2],[0,0,2,0,1],[1,0]):
    try: interpretar(caminho)
    except ValueError: continue
    raise AssertionError(caminho)
for caminho,esperado in [([0,3,1,0],'Pressão não confirmada'),([0,3,1,1],'Pressão não confirmada'),([0,0,2,3],INCERTA),([0,0,2,4],INCERTA),([0,0,3],'Não classificável'),([0,0,2,0],'Estágio 3'),([0,0,2,1],'Estágio 4'),([0,1,0,1],'Estágio 1'),([0,0,1,0],'Estágio 2'),([0,0,1,2],'Suspeita de lesão tissular profunda'),([1],'Em membrana mucosa')]:
    assert interpretar(caminho)[0]==esperado
print(sum(finais.values()),'caminhos OK')
