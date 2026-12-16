from pathlib import Path
import json,requests,os,subprocess,sys,base64,io
from PIL import Image
im=Image.open(sys.argv[1]).convert('RGBA')
url='http://127.0.0.1:5000/'
html=requests.get(url,timeout=30).text
assert 'id="modoTela" hidden' not in html
js=html.split('<script>')[1].split('</script>')[0]
script=js[js.index('function sugerirTela'):js.index('const opcaoTela')]+f"console.log(JSON.stringify(sugerirTela(require('fs').readFileSync(0),{im.width},{im.height})))"
area=json.loads(subprocess.check_output(['node','-e',script],input=im.tobytes()))
print(area)
for tela,crop in [(False,False),(True,False),(True,True)]:
 foto=im
 if crop and area:
    x,y,w,h=[area[k] for k in ('x','y','w','h')]
    foto=im.crop((x,y,x+w,y+h))
 b=io.BytesIO()
 foto.save(b,'PNG')
 d=requests.post(url+'analisar',json=dict(modo='ia',foto_tela=tela,imagem='data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()),timeout=45).json()
 print(tela,crop,d['resultado'],d['principal_imagem'],d['escore_base'],d['escores_inconclusivos'])
 assert d['foto_tela']==tela
