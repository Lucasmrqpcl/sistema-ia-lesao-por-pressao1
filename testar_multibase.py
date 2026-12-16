from app import app,prever_dino
import csv,numpy as np,base64
from pathlib import Path
from treinar_dino import prever
assert prever_dino
r=list(csv.DictReader(open('manifesto_lpp.csv')))
z=np.load('predicoes_direta.npz')['integrado']
c=app.test_client()
assert c.get('/').status_code==200
for label in range(4):
 for i in np.argsort(-z[:,label]):
    if int(r[i]['rotulo_0_a_3'])!=label: continue
    t='Estágio '+str(label+1)
    foto=base64.b64encode(Path(r[i]['arquivo']).read_bytes()).decode()
    a=c.post('/analisar',json={'imagem':'data:image/png;base64,'+foto,'respostas':[[0,0,0,1],[0,0,1,1],[0,0,2,0],[0,0,2,1]][label]}).json
    if a['resultado']=='Imagem inadequada':continue
    print(t,a['resultado'],a.get('modelo_visual'),a.get('escore_base'),a.get('compatibilidade'))
    assert a['resultado']==t and abs(a['escore_base']-100*z[i,label])<.1 and not a['modelo_estagios34_ativo']
    break
 else:raise AssertionError(label)
print('OK')
