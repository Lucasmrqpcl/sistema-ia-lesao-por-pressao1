"""Integration checks using bundled models and existing repository images."""
import base64
from io import BytesIO
from pathlib import Path
import re
import unittest

from PIL import Image
import app as sistema


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = sistema.app.test_client()
        cls.root = Path(__file__).resolve().parent
        cls.image = 'data:image/jpeg;base64,' + base64.b64encode(
            (cls.root / 'teste.jpg').read_bytes()).decode()

    def test_models_and_pages(self):
        self.assertIsNotNone(sistema.prever_dino)
        self.assertIsNotNone(sistema.verificador)
        self.assertIsNotNone(sistema.modelo_tela)
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        with self.client.get('/static/style.css') as stylesheet:
            self.assertEqual(stylesheet.status_code, 200)
        # Save rendered JavaScript only to the ignored temporary upload folder.
        scripts = re.findall(r'<script[^>]*>(.*?)</script>', response.text, re.S)
        (self.root / 'uploads' / 'rendered-check.js').write_text('\n'.join(scripts), encoding='utf-8')

    def test_invalid_requests(self):
        for body in (None, [], {}, {'imagem': None}, {'imagem': 'bad'},
                     {'imagem': 'data:image/png;base64,@@@'},
                     {'imagem': self.image, 'respostas': None},
                     {'imagem': self.image, 'respostas': [False]},
                     {'imagem': self.image, 'modo': 'invalid'}):
            with self.subTest(body_type=type(body).__name__):
                self.assertEqual(self.client.post('/analisar', json=body).status_code, 400)

    def test_quality_rejection(self):
        stream = BytesIO()
        Image.new('RGB', (80, 80), 'black').save(stream, format='PNG')
        response = self.client.post('/analisar', json={
            'imagem': 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode()})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json['resultado'], 'Imagem inadequada')
        self.assertIsNone(response.json['confianca_imagem'])

    def test_image_modes(self):
        for options in ({}, {'modo': 'ia'}, {'modo': 'ia', 'foto_tela': True}, {'respostas': [2]}):
            with self.subTest(options=options):
                response = self.client.post('/analisar', json={'imagem': self.image, **options})
                self.assertEqual(response.status_code, 200)
                result = response.json
                self.assertNotEqual(result['compatibilidade'], 'Erro')
                self.assertIn('qualidade_imagem', result)
                self.assertFalse(result['modelo_estagios34_ativo'])
                if options == {'respostas': [2]} and result['qualidade_imagem']['adequada']:
                    self.assertEqual(result['resultado'], 'Sem lesão')
                if options.get('modo') == 'ia':
                    self.assertEqual(result['modo'], 'ia')


if __name__ == '__main__':
    unittest.main(verbosity=2)
