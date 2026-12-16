from pathlib import Path
import sys
from PIL import Image
from extrair_base import carregar,extrair,entrada
from extrair_dino import session
from treinar_fusao import predicao,prever,np
im=Image.open(sys.argv[1]).convert('RGB')
d=prever(np.load('classificador_dino.npz'),extrair(session(),[entrada(im)]))[0]
v=extrair(carregar(),[entrada(im)])
print('small',d)
if Path('ridge_base.npz').exists():
 b=predicao(np.load('ridge_base.npz'),v)[0]
 print('base',b)
else:
 print('Aguardando o fim do treino.')
