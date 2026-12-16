import requests,base64,csv,sys
from pathlib import Path
import numpy as np
url='http://127.0.0.1:5000/'
s=requests.get(url,timeout=40).text
assert 'bordaParcial' in s
def testar(p,tela=False):
    foto=base64.b64encode(Path(p).read_bytes()).decode()
    a=requests.post(url+'analisar',json={'imagem':'data:image/png;base64,'+foto,'modo':'ia','foto_tela':tela},timeout=35).json()
    print(a['resultado'],a['principal_imagem'],a['escore_base'],a['verificacao'])
    return a
if len(sys.argv)>1:
    for t in [False,True]:testar(sys.argv[1],t)
r=list(csv.DictReader(open('manifesto_lpp.csv')))
d=np.load('predicoes_direta.npz')
z=d['integrado']
for lab in range(4):
    ids=np.where((z.argmax(1)==lab)&(d['atual'].max(1)<.70)&(z.max(1)>=.70))[0]
    assert len(ids)>0
    i=ids[0]
    a=testar(r[i]['arquivo'])
    assert a['verificacao']=='três modelos' and abs(a['escore_base']-z[i].max()*100)<.1
i=np.where((z.max(1)<.70)&(d['atual'].max(1)>=.70))[0][0]
assert testar(r[i]['arquivo'])['resultado']=='Não conclusivo'
print('OK')
