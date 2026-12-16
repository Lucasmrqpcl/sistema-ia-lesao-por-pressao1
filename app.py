# app.py

from flask import Flask, render_template, request, jsonify

from tensorflow.keras.models import load_model

import numpy as np
import os
import base64

from PIL import Image
from io import BytesIO
from localizacao_lesao import localizar_lesao
from triagem import PERGUNTAS, interpretar
from fusao_lpp import combinar, carregar_verificador

app = Flask(__name__)

# Use paths relative to this file, so `py app.py` works even when the
# terminal or VS Code was opened one folder above the project.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# PASTA UPLOADS
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')

if not os.path.exists(UPLOAD_FOLDER):

    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# MODELO IA
def carregar_modelos():
    if os.getenv('LPP_MODELO', 'multibase') != 'original':
        try:
            from extrair_dino import session, entrada, extrair
            from treinar_dino import prever
            rede = load_model(os.path.join(BASE_DIR, 'modelo_lpp_multibase.keras'), compile=False)
            sessao = session()
            with np.load(os.path.join(BASE_DIR, 'classificador_dino.npz'), allow_pickle=False) as dados:
                parametros = dict(dados)
            def dino(foto):
                return prever(parametros, extrair(sessao, [entrada(foto)]))[0]
            return rede, None, dino
        except Exception:
            app.logger.exception('Não foi possível iniciar a versão multibase. Usando o modelo original.')
    rede = load_model(os.path.join(BASE_DIR, 'modelo_lesao_lpp.h5'), compile=False)
    caminho = os.path.join(BASE_DIR, 'modelo_estagios34.keras')
    especialista = load_model(caminho, compile=False) if os.path.exists(caminho) else None
    return rede, especialista, None

modelo, modelo_estagios34, prever_dino = carregar_modelos()

modelo_tela = None
if prever_dino is not None:
    try:
        modelo_tela = load_model(os.path.join(BASE_DIR, 'modelo_lpp_tela.keras'), compile=False)
    except Exception:
        app.logger.exception('Modo de foto de tela indisponível.')

verificador = None
if prever_dino is not None and os.getenv('LPP_VERIFICADOR','1') != '0':
    try:
        verificador = carregar_verificador()
    except Exception:
        app.logger.exception('Verificador indisponível. Mantida a combinação de dois modelos.')

# CLASSES
classes = [
    'Estágio 1',
    'Estágio 2',
    'Estágio 3',
    'Estágio 4'
]

# Escolhido com base no conjunto de validação do projeto: a partir de 70%
# de probabilidade, o modelo teve melhor precisão entre as respostas aceitas.
# Abaixo disso, o sistema assume "Não conclusivo" em vez de forçar um estágio.
IMAGE_CONFIDENCE_THRESHOLD = 0.70
DEEP_STAGE_REQUIRES_TRIAGE = {'Estágio 3', 'Estágio 4'}
STAGE34_THRESHOLD = 0.50
SPECIAL_TRIAGE_CLASSES = {
    'Não classificável',
    'Sem lesão',
    'Imagem inadequada',
    'Lesão tissular profunda',
    'Suspeita de lesão tissular profunda',
    'Relacionada a dispositivo médico',
    'Em membrana mucosa',
    'Possível diagnóstico diferencial',
}

# Limites deliberadamente conservadores: são um filtro de captura, não um
# diagnóstico. Eles não substituem a inspeção clínica da ferida.
MIN_IMAGE_SIDE = 160
MIN_IMAGE_CONTRAST = 5.0
# O conjunto contém fotos válidas de Estágio 1 com pouca textura; o valor não
# pode ser alto a ponto de descartá-las.
MIN_IMAGE_EDGE_VARIANCE = 0.5
MIN_IMAGE_BRIGHTNESS = 15.0
MAX_IMAGE_BRIGHTNESS = 235.0


def avaliar_qualidade_imagem(imagem):
    """Calcula sinais simples para detectar fotos sem utilidade técnica."""
    largura, altura = imagem.size
    cinza = np.asarray(
        imagem.convert('L').resize((224, 224)),
        dtype=np.float32,
    )
    brilho = float(np.mean(cinza))
    contraste = float(np.std(cinza))
    variancia_bordas = float(
        (np.var(np.diff(cinza, axis=0)) + np.var(np.diff(cinza, axis=1))) / 2.0
    )
    sinais = []
    if min(largura, altura) < MIN_IMAGE_SIDE:
        sinais.append('resolução muito baixa')
    if brilho < MIN_IMAGE_BRIGHTNESS:
        sinais.append('imagem muito escura')
    if brilho > MAX_IMAGE_BRIGHTNESS:
        sinais.append('imagem superexposta')
    if contraste < MIN_IMAGE_CONTRAST:
        sinais.append('baixo contraste')
    if variancia_bordas < MIN_IMAGE_EDGE_VARIANCE:
        sinais.append('poucos detalhes ou possível desfoque')
    return {
        'adequada': not sinais,
        'largura': largura,
        'altura': altura,
        'brilho': round(brilho, 1),
        'contraste': round(contraste, 1),
        'detalhe': round(variancia_bordas, 1),
        'sinais': sinais,
    }

# HOME
@app.route('/')
def index():

    return render_template('index.html', min_side=MIN_IMAGE_SIDE, perguntas=PERGUNTAS, tela_disponivel=modelo_tela is not None)

# ANÁLISE
@app.route('/analisar', methods=['POST'])
def analisar():

    try:

        dados = request.get_json(silent=True)
        if not isinstance(dados, dict) or not isinstance(dados.get('imagem'), str):
            return jsonify(resultado='Envie uma imagem em JSON', compatibilidade='Erro'), 400
        if 'respostas' in dados and not isinstance(dados['respostas'], list):
            return jsonify(resultado='Reveja as respostas', compatibilidade='Erro'), 400

        modo = dados.get('modo', 'hibrido')
        if modo not in ('ia', 'hibrido') or (modo == 'ia' and dados.get('respostas')):
            return jsonify(resultado='Modo de análise inválido', compatibilidade='Erro'), 400
        somente_ia = modo == 'ia'
        if somente_ia:
            dados.pop('respostas', None)
        tela = dados.get('foto_tela') is True
        if tela and modelo_tela is None:
            return jsonify(resultado='Modo de tela indisponível', compatibilidade='Erro'), 503
        rede = modelo_tela if tela else modelo
        imagem_base64 = dados['imagem']

        historico = []
        resultado_triagem = None
        if 'respostas' in dados:
            try:
                resultado_triagem, historico = interpretar(dados['respostas'])
            except ValueError:
                return jsonify(resultado='Reveja as respostas', compatibilidade='Erro'), 400

        # REMOVER HEADER BASE64
        try:
            header, imagem_base64 = imagem_base64.split(',', 1)
            if not header.startswith('data:image/') or not header.endswith(';base64'):
                raise ValueError('Formato inválido')
            imagem_bytes = base64.b64decode(imagem_base64, validate=True)
            imagem = Image.open(BytesIO(imagem_bytes))
            imagem.load()
        except (ValueError, OSError):
            return jsonify(resultado='Imagem inválida', compatibilidade='Erro'), 400
        qualidade_imagem = avaliar_qualidade_imagem(imagem)

        # Sem máscaras clínicas no dataset, esta etapa é uma localização
        # experimental da região que influenciou a previsão (Grad-CAM). Ela é
        # exibida para conferência, mas não é apresentada como segmentação
        # anatômica validada.
        if qualidade_imagem['adequada']:
            try:
                localizacao_lesao = localizar_lesao(rede, imagem)
                previsao_localizada = localizacao_lesao.pop('_previsoes', None)
            except Exception as erro_localizacao:
                previsao_localizada = None
                localizacao_lesao = {
                    'disponivel': False,
                    'adequada': False,
                    'metodo': 'Grad-CAM do classificador atual',
                    'observacao': f'Localização experimental indisponível: {erro_localizacao}',
                }
        else:
            previsao_localizada = None
            localizacao_lesao = {
                'disponivel': False,
                'adequada': False,
                'metodo': 'Grad-CAM do classificador atual',
                'observacao': 'A captura não possui qualidade suficiente para localizar a região de interesse.',
            }

        # Mesma interpolação da validação e do Grad-CAM, inclusive se o mapa falhar.
        preparada = imagem.convert("RGB").resize((224, 224))
        img_array = np.asarray(preparada, dtype=np.float32)[None, ...] / 255.0

        # IA
        previsao = (
            np.asarray(previsao_localizada, dtype=np.float32)
            if previsao_localizada is not None and len(previsao_localizada) == len(classes)
            else rede.predict(img_array, verbose=0)[0]
        )

        verificacao = 'não aplicada'
        if prever_dino is not None and qualidade_imagem['adequada']:
            small = prever_dino(imagem)
            base = None
            if not tela and verificador is not None and np.argmax(previsao) == np.argmax(small):
                base = verificador(imagem)
            previsao, usou_base = combinar(previsao, small, tela, base)
            if base is not None:
                verificacao = 'três modelos' if usou_base else 'dois modelos'
        indice = np.argmax(previsao)

        maior_probabilidade = float(np.max(previsao))
        confianca_imagem = round(maior_probabilidade * 100, 1)
        resultado_ia_base = classes[indice]
        resultado_ia_bruto = resultado_ia_base
        confianca_estagios34 = None

        # Quando disponível, o classificador especializado decide somente
        # entre os Estágios 3 e 4. Ele não substitui a triagem profissional.
        if modelo_estagios34 is not None and resultado_ia_base in DEEP_STAGE_REQUIRES_TRIAGE:
            probabilidade_estagio4 = float(modelo_estagios34.predict(img_array, verbose=0)[0][0])
            resultado_ia_bruto = 'Estágio 4' if probabilidade_estagio4 >= STAGE34_THRESHOLD else 'Estágio 3'
            maior_probabilidade = max(probabilidade_estagio4, 1.0 - probabilidade_estagio4)
            confianca_imagem = round(maior_probabilidade * 100, 1)
            confianca_estagios34 = confianca_imagem

        # O especialista 3/4 não deve transformar uma previsão geral incerta em conclusiva.
        imagem_conclusiva = (maior_probabilidade >= IMAGE_CONFIDENCE_THRESHOLD
                              and float(previsao[indice]) >= IMAGE_CONFIDENCE_THRESHOLD)
        resultado_ia = resultado_ia_bruto if imagem_conclusiva else 'Não conclusivo'

        triagem_concluida = resultado_triagem in classes
        triagem_especial = resultado_triagem in SPECIAL_TRIAGE_CLASSES
        concordancia = None
        confianca_triagem = None  # Uma regra respondida não tem probabilidade estimada.
        provisoria = False

        if not qualidade_imagem['adequada']:
            # Uma captura tecnicamente insuficiente não deve gerar um estágio,
            # mesmo que a rede neural retorne uma probabilidade alta.
            resultado_final = 'Imagem inadequada'
            compatibilidade = 'Qualidade insuficiente'
            concordancia = None
            resultado_ia = 'Não aplicável'
            imagem_conclusiva = False
            confianca_imagem = None
            confianca_estagios34 = None
        elif somente_ia:
            resultado_final = resultado_ia
            compatibilidade = 'Somente IA'
        elif triagem_especial:
            # Categorias de rejeição/qualidade informadas pelo usuário não
            # são produzidas pelo modelo de quatro estágios. Elas interrompem
            # a classificação para evitar que uma imagem inadequada seja
            # transformada artificialmente em uma lesão.
            resultado_final = resultado_triagem
            compatibilidade = 'Classificação informativa'
            concordancia = None
            resultado_ia = 'Não aplicável'
            imagem_conclusiva = False
            confianca_imagem = None
            confianca_estagios34 = None
        elif resultado_triagem == 'Pressão não confirmada':
            resultado_final = 'Revisão necessária'
            compatibilidade = 'Causa desconhecida'
        elif resultado_triagem == 'Não sei avaliar':
            resultado_final = 'Revisão necessária'
            compatibilidade = 'Triagem inconclusiva'
        elif not triagem_concluida:
            resultado_final = 'Triagem necessária'
            compatibilidade = 'Triagem necessária'
        elif resultado_triagem != resultado_ia_bruto:
            resultado_final = 'Revisão necessária'
            compatibilidade = 'Divergente' if imagem_conclusiva else 'Imagem não conclusiva'
            concordancia = 0.0 if imagem_conclusiva else None
        elif imagem_conclusiva:
            resultado_final = resultado_triagem
            compatibilidade = 'Concordantes'
            concordancia = 100.0
        elif resultado_triagem == resultado_ia_base:
            resultado_final = resultado_triagem
            compatibilidade = 'Imagem não conclusiva'
            provisoria = True
        else:
            resultado_final = 'Revisão necessária'
            compatibilidade = 'Imagem não conclusiva'

        # Um mapa de um único modelo não explica uma decisão divergente.
        superficie = dados.get('respostas', [])[2:] in ([1, 0], [1, 1])
        conflito_superficie = (superficie and qualidade_imagem['adequada']
                               and resultado_ia_base != 'Estágio 2')
        if conflito_superficie:
            resultado_final = 'Revisão necessária'
            resultado_ia = 'Incompatível com a descrição' if imagem_conclusiva else 'Não conclusivo'
            imagem_conclusiva = False
            provisoria = False
            concordancia = None
            compatibilidade = 'Foto e descrição divergentes'
        mapa_ok = (imagem_conclusiva and (somente_ia or compatibilidade == 'Concordantes')
                   and localizacao_lesao.get('disponivel')
                   and localizacao_lesao.get('classe_referenciada') == classes.index(resultado_final))
        if not mapa_ok:
            localizacao_lesao = {'disponivel': False, 'adequada': False}

        # RETORNO
        return jsonify({

            'modo': modo,
            'resultado': resultado_final,
            'historico': historico,
            'conflito_pele': bool(qualidade_imagem['adequada'] and resultado_ia_base == 'Estágio 1'
                                   and dados.get('respostas', [])[2:3] in ([1], [2], [3])),
            'descricao_superficial': superficie,
            'conflito_superficial': conflito_superficie,
            'provisoria': provisoria,
            'foto_tela': tela,
            'verificacao': verificacao,
            'modelo_visual': ('MobileNetV2 + DINOv2 Small + Base' if verificacao == 'três modelos' else
                              'Foto de tela · MobileNetV2 + DINOv2' if tela else
                              'MobileNetV2 + DINOv2' if prever_dino else 'MobileNetV2 original'),
            'classe_mapa': classes[int(localizacao_lesao['classe_referenciada'])] if localizacao_lesao.get('disponivel') else None,
            'principal_imagem': resultado_ia_base if resultado_ia != 'Não aplicável' else None,
            'escore_base': round(float(previsao[indice])*100, 1) if resultado_ia != 'Não aplicável' else None,
            'compatibilidade': compatibilidade,
            'resultado_ia': resultado_ia,
            'resultado_ia_base': resultado_ia_base,
            'escores_inconclusivos': [
                {'estagio': nome, 'valor': round(float(valor) * 100, 1)}
                for nome, valor in zip(classes, previsao)
            ] if (resultado_ia == 'Não conclusivo' or conflito_superficie) and confianca_estagios34 is None else None,
            'resultado_triagem': resultado_triagem if (triagem_concluida or triagem_especial or resultado_triagem in ("Não sei avaliar", "Pressão não confirmada")) else None,
            'confianca_imagem': confianca_imagem,
            'confianca_estagios34': confianca_estagios34,
            'modelo_estagios34_ativo': modelo_estagios34 is not None,
            'qualidade_imagem': qualidade_imagem,
            'localizacao_lesao': localizacao_lesao,
            'criterio_clinico': 'NPIAP/EPUAP/PPPIA 2025; confirmação profissional necessária',
            'confianca_triagem': confianca_triagem,
            'concordancia': concordancia,
            'limiar_imagem': IMAGE_CONFIDENCE_THRESHOLD * 100,
            'imagem_conclusiva': imagem_conclusiva,
            'triagem_concluida': triagem_concluida

        })

    except Exception as erro:

        app.logger.exception('Falha ao analisar imagem')
        return jsonify(resultado='Não foi possível analisar a imagem', compatibilidade='Erro'), 500

# EXECUTAR
if __name__ == '__main__':

    app.run(debug=os.getenv('FLASK_DEBUG') == '1')
