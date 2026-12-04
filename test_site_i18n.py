"""Regression checks for the bilingual atlas's generated page metadata."""
import json
from pathlib import Path
from html.parser import HTMLParser
import unittest

from site_i18n import ZH, localize_model

ROOT = Path(__file__).parent


class LanguageMarkup(HTMLParser):
    def __init__(self):
        super().__init__()
        self.document_lang = None
        self.languages = []
        self.translated = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'html':
            self.document_lang = attrs.get('lang')
        if tag == 'button' and 'data-language' in attrs:
            self.languages.append((attrs['data-language'], attrs.get('aria-pressed')))
        if 'data-zh' in attrs:
            self.translated.append(attrs['data-zh'])


class SiteI18nTests(unittest.TestCase):
    def test_catalog_localized_fields(self):
        models = json.loads((ROOT/'docs/catalog.json').read_text())
        for model in models:
            with self.subTest(model=model['id']):
                expected = localize_model(model)
                for key in ('architecture','scope','runtime_label','state_coverage'):
                    self.assertIn(model[key], ZH)
                    self.assertEqual(model[f'{key}_zh'], expected[f'{key}_zh'])
                self.assertEqual(model['mechanism_text_zh'], expected['mechanism_text_zh'])
                self.assertEqual(model['parameters_zh'], expected['parameters_zh'])

    def test_every_html_page_has_english_default_and_both_languages(self):
        pages = list((ROOT/'docs').rglob('*.html'))
        self.assertEqual(len(pages), len(json.loads((ROOT/'docs/catalog.json').read_text()))+2)
        for path in pages:
            with self.subTest(page=path.relative_to(ROOT)):
                parser=LanguageMarkup();parser.feed(path.read_text())
                self.assertEqual(parser.document_lang, 'en')
                self.assertEqual(parser.languages,[('en','true'),('zh','false')])
                self.assertGreater(len(parser.translated),10)
                self.assertIn('模型对比',parser.translated)


if __name__=='__main__':unittest.main()
