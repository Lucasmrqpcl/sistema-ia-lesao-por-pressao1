from PIL import Image,ImageOps
from pathlib import Path
import csv,subprocess,sys
s=Path('templates/index.html').read_text(encoding='utf8')
js=s[s.index('function bordaParcial'):s.index('let possivelBorda')]
js+="""
const data=require('fs').readFileSync(0);
const sinais=[];
for(let i=0;i<data.length;i+=40000) sinais.push(bordaParcial(data.subarray(i,i+40000)));
console.log('Originais com aviso',sinais.slice(0,318).filter(Boolean).length,'captura',sinais[318]);
"""
rows=list(csv.DictReader(open('manifesto_lpp.csv')))[:318]
paths=[r['arquivo'] for r in rows]+sys.argv[1:2]
def mini(p):
    with Image.open(p) as im:
        return ImageOps.exif_transpose(im).convert('RGBA').resize((100,100),Image.Resampling.BILINEAR).tobytes()
subprocess.run(['node','-e',js],input=b''.join(map(mini,paths)),check=True)
