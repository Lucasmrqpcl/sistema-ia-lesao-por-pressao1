from unittest.mock import patch
import app,base64
from io import BytesIO
from PIL import Image
import numpy as np
buffer = BytesIO()
Image.fromarray(np.random.default_rng(42).integers(40, 210, (224, 224, 3), dtype=np.uint8)).save(buffer, format='PNG')
foto=base64.b64encode(buffer.getvalue()).decode()
c=app.app.test_client()
def rodar(m,d,idx,resp):
    def mapa(*args):
        return dict(disponivel=True,adequada=True,classe_referenciada=idx,_previsoes=m)
    with patch.object(app,'verificador',None),patch.object(app,'localizar_lesao',mapa),patch.object(app,'prever_dino',lambda _:np.array(d)):
        r=c.post('/analisar',json=dict(imagem='data:image/png;base64,'+foto,respostas=resp)).json
        print(r['resultado'],r['compatibilidade'],r['escore_base'],r['classe_mapa'])
        return r
# Valores simulados que reproduzem a média arredondada observada.
a=rodar([.1,.2,.2,.5],[.156,.168,.534,.142],3,[0,3,1,0])
assert a['resultado']=='Revisão necessária' and a['conflito_superficial'] and not a['localizacao_lesao']['disponivel']
assert a['classe_mapa'] is None and [v['valor'] for v in a['escores_inconclusivos']]==[12.8,18.4,36.7,32.1]
for causa in [0,3]:
 b=rodar([.02,.03,.05,.9],[.02,.03,.05,.9],3,[0,causa,1,0])
 assert not b['imagem_conclusiva'] and b['resultado']=='Revisão necessária' and not b['classe_mapa']
p=[.04,.9,.03,.03]
assert rodar(p,p,1,[0,0,1,0])['classe_mapa']=='Estágio 2'
assert rodar(p,p,1,[0,3,1,0])['resultado']=='Revisão necessária'
assert rodar([.01,.45,.02,.52],[.01,.97,.01,.01],3,[0,0,1,0])['classe_mapa'] is None
