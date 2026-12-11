"""Regression checks for the bilingual atlas's generated page metadata."""
import json
from pathlib import Path
from html.parser import HTMLParser
import unittest

from llm_architecture_diagrams.site.i18n import ZH, localize_model

from llm_architecture_diagrams.paths import ROOT, DIST, FIXTURES, architecture_path, config_path, model_directory, source_snapshot
from llm_architecture_diagrams.registry.catalog import read_catalog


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
        models = json.loads((DIST/'catalog.json').read_text())
        for model in models:
            with self.subTest(model=model['id']):
                expected = localize_model(model)
                for key in ('architecture','scope','runtime_label','state_coverage'):
                    if key=='architecture' and model.get('coverage')=='overview':
                        self.assertTrue(model['architecture_zh'])
                    else:
                        self.assertIn(model[key], ZH)
                    self.assertEqual(model[f'{key}_zh'], expected[f'{key}_zh'])
                self.assertEqual(model['mechanism_text_zh'], expected['mechanism_text_zh'])
                self.assertEqual(model['parameters_zh'], expected['parameters_zh'])

    def test_every_html_page_has_english_default_and_both_languages(self):
        pages = list((DIST).rglob('*.html'))
        from llm_architecture_diagrams.reference.composition import publication as composition
        from llm_architecture_diagrams.reference.extended_publication import load, expected_pages
        catalog = json.loads((DIST/'catalog.json').read_text())
        expected = {DIST/'index.html', DIST/'compare.html', DIST/'mechanisms.html'}
        expected |= {DIST/'models'/row['id']/'index.html' for row in catalog}
        expected |= expected_pages(DIST, load())
        expected |= composition.expected_pages(DIST, composition.load())
        self.assertEqual(set(pages), expected)
        for path in pages:
            with self.subTest(page=path.relative_to(ROOT)):
                parser=LanguageMarkup();parser.feed(path.read_text())
                self.assertEqual(parser.document_lang, 'en')
                self.assertEqual(parser.languages,[('en','true'),('zh','false')])
                if path == DIST / composition.DIRECTORY / 'workbench.html':
                    self.assertIn('Dense Attention · 架构与代码',parser.translated)
                    self.assertIn('张量端口与构造参数',parser.translated)
                else:
                    self.assertGreater(len(parser.translated),10)
                    self.assertIn('模型对比',parser.translated)

    def test_model_preview_and_collapsed_source_references(self):
        class ModelMarkup(HTMLParser):
            def __init__(self):
                super().__init__()
                self.preview=0
                self.preview_metrics=0
                self.preview_cards=[]
                self.inside_source=False
                self.links=[]
                self.groups=0
            def handle_starttag(self,tag,attrs):
                attrs=dict(attrs)
                if tag=='section' and attrs.get('id')=='model-preview':
                    self.preview+=1
                if tag=='dl' and attrs.get('class')=='preview-metrics':
                    self.preview_metrics+=1
                if tag=='article' and 'preview-module' in attrs.get('class','').split():
                    self.preview_cards.append(attrs['class'])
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
        for path in (DIST/'models').glob('*/index.html'):
            with self.subTest(model=path.parent.name):
                parser=ModelMarkup();parser.feed(path.read_text())
                self.assertEqual(parser.preview,1)
                self.assertEqual(parser.preview_metrics,1)
                self.assertIn('preview-module preview-module-backbone',parser.preview_cards)
                self.assertIn('preview-module preview-module-attention',parser.preview_cards)
                self.assertIn('preview-module preview-module-ffn',parser.preview_cards)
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

    def test_model_card_preserves_phase_sizes_and_special_mechanisms(self):
        v41=(DIST/'models/deepseek_v4_1_flash/index.html').read_text()
        self.assertIn('8B / 16B',v41)
        self.assertIn('20 Encoder + 20 Decoder',v41)
        self.assertIn('64 Q / 1 KV Heads',v41)
        self.assertIn('384 + 1 Experts',v41)
        self.assertIn('preview-module-memory',v41)
        qwen=(DIST/'models/qwen4_35b_a3b/index.html').read_text()
        self.assertIn('3 GDN + 1 QSA × 10',qwen)
        self.assertIn('preview-module-recurrent',qwen)
        loop=(DIST/'models/sensenova_loop_9b/index.html').read_text()
        self.assertIn('32 parameter layers · 56 execution layers',loop)
        llama=(DIST/'models/llama_3_1_8b/index.html').read_text()
        self.assertNotIn('preview-module-memory',llama)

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
        for page in (DIST/'models').glob('*/index.html'):
            with self.subTest(model=page.parent.name):
                parser=ChapterMarkup();parser.feed(page.read_text())
                manifest=json.loads((page.parent/'manifest.json').read_text())
                targets=['#model-preview']
                for group in manifest['views'].values():
                    targets.extend('#'+Path(view['file']).with_suffix('.svg').as_posix().removesuffix('.svg').replace('/','-') for view in group)
                targets.append('#sources')
                self.assertEqual(parser.chapter_links,targets)
                self.assertEqual(parser.selected,['#model-preview'])
                self.assertEqual(parser.group_count,2+sum(bool(manifest['views'].get(k)) for k in ('mechanisms','additional scopes','execution')))

    def test_overview_evidence_boundary(self):
        published=json.loads((DIST/'catalog.json').read_text())
        source=read_catalog()
        self.assertEqual(len(published),len({r['id'] for r in source}))
        for row in published:
            if row.get('coverage')!='overview':continue
            with self.subTest(model=row['id']):
                folder=DIST/'models'/row['id']
                manifest=json.loads((folder/'manifest.json').read_text())
                spec=json.loads((folder/'spec.json').read_text())
                self.assertEqual(spec['coverage'],'overview')
                self.assertEqual(manifest['coverage'],'overview')
                self.assertIsNone(row['state_mib'])
                self.assertIsNone(row['decode_gflops'])
                self.assertEqual(row['state_coverage'],'unavailable')
                self.assertEqual(row['compute_coverage'],'unavailable')
                self.assertNotIn('execution',manifest['views'])
                self.assertNotIn('comparison',manifest['views'])
                self.assertFalse((folder/'execution.json').is_file())
                self.assertTrue(spec['sources'])

if __name__=='__main__':unittest.main()
