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

    def test_model_preview_and_collapsed_source_references(self):
        class ModelMarkup(HTMLParser):
            def __init__(self):
                super().__init__()
                self.preview=0
                self.inside_source=False
                self.links=[]
                self.groups=0
            def handle_starttag(self,tag,attrs):
                attrs=dict(attrs)
                if tag=='section' and attrs.get('id')=='model-preview':
                    self.preview+=1
                if tag=='details' and attrs.get('class')=='source-references':
                    self.assert_collapsed(attrs)
                    self.inside_source=True
                    self.groups+=1
                if self.inside_source and tag=='a':
                    self.links.append((attrs['title'],attrs['href']))
            def handle_endtag(self,tag):
                if tag=='details':self.inside_source=False
            @staticmethod
            def assert_collapsed(attrs):
                assert 'open' not in attrs
        for path in (ROOT/'docs/models').glob('*/index.html'):
            with self.subTest(model=path.parent.name):
                parser=ModelMarkup();parser.feed(path.read_text())
                self.assertEqual(parser.preview,1)
                spec=json.loads((path.parent/'spec.json').read_text())
                expected=[];groups=0
                for module in spec['modules']+spec.get('learning_scopes',[]):
                    links=[]
                    for item in module.get('evidence',[]):
                        url=item.get('url','')
                        if not url.startswith('https://'):continue
                        if item.get('start') and '#L' not in url:
                            url+=f"#L{item['start']}-L{item.get('end') or item['start']}"
                        pair=(item.get('ref','Source implementation'),url)
                        if pair not in links:links.append(pair)
                    expected.extend(links)
                    groups+=bool(links)
                self.assertCountEqual(parser.links,expected)
                self.assertEqual(parser.groups,groups)

    def test_chapter_navigation_covers_each_view_once(self):
        class ChapterMarkup(HTMLParser):
            def __init__(self):
                super().__init__()
                self.chapter_links=[]
                self.group_count=0
                self.selected=[]
            def handle_starttag(self,tag,attrs):
                attrs=dict(attrs)
                if attrs.get('class')=='contents-group':self.group_count+=1
                if attrs.get('class')=='chapter-link':
                    self.chapter_links.append(attrs['href'])
                    if attrs.get('aria-current')=='location':self.selected.append(attrs['href'])
        for page in (ROOT/'docs/models').glob('*/index.html'):
            with self.subTest(model=page.parent.name):
                parser=ChapterMarkup();parser.feed(page.read_text())
                manifest=json.loads((page.parent/'manifest.json').read_text())
                targets=['#model-preview']
                for group in manifest['views'].values():
                    targets.extend('#'+Path(view['file']).with_suffix('.svg').as_posix().removesuffix('.svg').replace('/','-') for view in group)
                targets.append('#sources')
                self.assertEqual(parser.chapter_links,targets)
                self.assertEqual(parser.selected,['#model-preview'])
                self.assertEqual(parser.group_count,5 if manifest['views'].get('additional scopes') else 4)


if __name__=='__main__':unittest.main()
