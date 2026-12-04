"""Check all local atlas links, referenced assets, manifests and vector PDF pages."""
import argparse
import json
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote


class PageLinks(HTMLParser):
    def __init__(self):super().__init__();self.links=[];self.ids=set()
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if 'id' in attrs:self.ids.add(attrs['id'])
        for key in ('href','src'):
            if key in attrs:self.links.append(attrs[key])


def verify(root):
    import fitz
    catalog=json.loads((root/'catalog.json').read_text());q=json.loads((root/'quality.json').read_text());total=0
    pages={}
    for path in root.rglob('*.html'):
        parser=PageLinks();parser.feed(path.read_text());pages[path.resolve()]=parser
    for p,parser in pages.items():
        for link in parser.links:
            url=urlsplit(link)
            if url.scheme or url.netloc:continue
            target=(p.parent/unquote(url.path)).resolve() if url.path else p
            if target.is_dir():target=target/'index.html'
            assert target.is_file(),(p,link)
            if url.fragment and target in pages:assert unquote(url.fragment) in pages[target].ids,(p,link)
    for model in catalog:
        folder=root/'models'/model['id'];m=json.loads((folder/'manifest.json').read_text())
        views=[v for group in m['views'].values() for v in group];assert len(views)==model['views']
        assert all((folder/v['file']).is_file() for v in views)
        assert all(x['quality']=='passed' for x in m['reviews'].values())
        with fitz.open(folder/'learning_atlas.pdf') as pdf:
            assert len(pdf)==len(views)
            assert {(p.rect.width,p.rect.height) for p in pdf}=={(1640,1320)}
            for p in pdf:assert p.get_xobjects()
        total+=len(views)
    assert total==q['total_views']
    print(f'{len(catalog)} models, {total} views, {len(pages)} HTML pages, all local links and fixed vector PDF formats valid')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).parent/'docs');verify(p.parse_args().root.resolve())
