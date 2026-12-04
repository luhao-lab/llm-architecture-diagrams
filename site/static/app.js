(() => {
  const languageKey = 'llm-atlas-language';
  const params = new URLSearchParams(location.search);
  const validLanguage = value => value === 'en' || value === 'zh';
  let storedLanguage;
  try { storedLanguage = localStorage.getItem(languageKey); } catch (_) { /* Storage can be disabled. */ }
  let language = validLanguage(params.get('lang')) ? params.get('lang') : validLanguage(storedLanguage) ? storedLanguage : 'en';
  const isChinese = () => language === 'zh';
  const text = (en, zh) => isChinese() ? zh : en;
  const translatedElements = Array.from(document.querySelectorAll('[data-zh]'), element => ({
    element, en: element.textContent, zh: element.dataset.zh,
  }));
  const translatedAttributes = ['aria-label', 'placeholder', 'alt', 'content'].flatMap(attribute =>
    Array.from(document.querySelectorAll(`[data-zh-${attribute}]`), element => ({
      element, attribute, en: element.getAttribute(attribute), zh: element.getAttribute(`data-zh-${attribute}`),
    }))
  );

  function pageURL(href) {
    const url = new URL(href, location.href);
    url.searchParams.set('lang', language);
    return url.href;
  }

  function rememberLanguage() {
    try { localStorage.setItem(languageKey, language); } catch (_) { /* The URL still preserves the choice. */ }
  }

  const search = document.querySelector('#search');
  let filter = () => {};
  if (search) {
    const cards = Array.from(document.querySelectorAll('.card[data-family]'));
    const family = document.querySelector('#family'), mechanism = document.querySelector('#mechanism'), coverage = document.querySelector('#coverage');
    const count = document.querySelector('#count'), empty = document.querySelector('#empty');
    const sort = document.querySelector('#sort'), grid = document.querySelector('.grid');
    filter = () => {
      const terms = search.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
      let shown = 0;
      for (const card of cards) {
        const ok = (!family.value || card.dataset.family === family.value) &&
          (!mechanism.value || card.dataset.mechanisms.split('|').includes(mechanism.value)) &&
          (!coverage || !coverage.value || card.dataset.coverage === coverage.value) &&
          terms.every(term => card.dataset.search.includes(term));
        card.hidden = !ok;
        if (ok) shown++;
      }
      count.textContent = text(`${shown} of ${cards.length} models`, `${shown} / ${cards.length} 个模型`);
      empty.style.display = shown === 0 ? 'block' : 'none';
    };
    search.addEventListener('input', filter);
    [family, mechanism, coverage].filter(Boolean).forEach(element => element.addEventListener('change', filter));
    if (sort) sort.addEventListener('change', () => {
      const ordered = [...cards];
      if (sort.value === 'newest') ordered.sort((a,b) => b.dataset.date.localeCompare(a.dataset.date));
      if (sort.value === 'family') ordered.sort((a,b) => a.dataset.family.localeCompare(b.dataset.family) || a.dataset.name.localeCompare(b.dataset.name));
      grid.append(...ordered);
      filter();
    });
  }

  const compare = document.querySelector('#compare-data');
  let renderComparison = () => {};
  if (compare) {
    const models = JSON.parse(compare.textContent);
    const map = new Map(models.map(model => [model.id, model]));
    const left = document.querySelector('#model-a'), right = document.querySelector('#model-b');
    const body = document.querySelector('#compare-body');
    const previews = document.querySelector('#compare-thumbs');
    for (const [control, name] of [[left,'a'],[right,'b']]) {
      if (map.has(params.get(name))) control.value=params.get(name);
    }
    const rows = [
      ['Model','模型','name'],['Family','模型家族','family'],['Architecture','架构','architecture'],
      ['Configured layers','配置层数','layers'],['Independent parameter layers','独立参数层数','parameter_layers'],
      ['Executed layers','实际执行层数','executed_layers'],['Hidden size','隐藏维度','hidden'],
      ['Configured context','配置上下文长度','context'],['Parameters (published class)','参数规模（公开信息）','parameters'],
      ['Mechanisms','架构机制','mechanism_text'],['Prompt tokens used in estimate','估算时的 Prompt Token 数','comparison_prompt_tokens'],
      ['Modeled logical cache / state (MiB)','已建模逻辑缓存 / 状态（MiB）','state_mib'],
      ['State coverage','状态统计覆盖范围','state_coverage'],
      ['Modeled decode arithmetic (GFLOPs/token)','已建模 Decode 计算项（GFLOPs/Token）','decode_gflops'],
      ['Compute coverage','计算量覆盖范围','compute_coverage'],['Runtime evidence','运行验证证据','runtime_label'],['Scope','分析范围','scope']
    ];
    const displayValue = (model, key) => isChinese() ? (model[`${key}_zh`] ?? model[key]) : model[key];
    renderComparison = () => {
      const a=map.get(left.value), b=map.get(right.value);
      document.querySelector('#head-a').textContent=a.name;
      document.querySelector('#head-b').textContent=b.name;
      body.replaceChildren(); previews.replaceChildren();
      for (const [label, labelZh, key] of rows) {
        const tr=document.createElement('tr');
        for (const value of [text(label,labelZh),displayValue(a,key),displayValue(b,key)]) {
          const td=document.createElement('td');
          td.textContent=value==null||value===''?'—':value;
          tr.appendChild(td);
        }
        body.appendChild(tr);
      }
      for (const model of [a,b]) {
        const link=document.createElement('a'); link.href=pageURL(`models/${model.id}/`);
        const img=document.createElement('img'); img.src=`models/${model.id}/architecture.svg`;
        img.alt=text(`${model.name} model architecture`,`${model.name} 模型架构图`);
        const title=document.createElement('b'); title.textContent=model.name;
        link.append(img,title); previews.appendChild(link);
      }
      const url=new URL(location.href);
      url.searchParams.set('a',a.id); url.searchParams.set('b',b.id);
      history.replaceState(null,'',url);
    };
    left.addEventListener('change',renderComparison);
    right.addEventListener('change',renderComparison);
  }

  const viewer = document.querySelector('#diagram-viewer');
  if (viewer && typeof viewer.showModal === 'function') {
    const image = document.querySelector('#viewer-image');
    const scroller = viewer.querySelector('.viewer-scroll');
    const value = document.querySelector('#zoom-value');
    let scale = 1;
    function zoom(next) {
      scale = Math.max(1, Math.min(4, next));
      image.style.width = `${scale*100}%`;
      value.textContent = `${Math.round(scale*100)}%`;
    }
    for (const link of document.querySelectorAll('.diagram-image')) {
      link.addEventListener('click', event => {
        if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        image.src = link.href;
        image.alt = link.querySelector('img').alt;
        viewer.showModal();
        zoom(scroller.clientWidth < 700 ? 2 : 1);
        scroller.scrollTo(0,0);
      });
    }
    for (const button of viewer.querySelectorAll('[data-zoom]')) {
      button.addEventListener('click', () => zoom(button.dataset.zoom === 'fit' ? 1 : scale + (button.dataset.zoom === 'in' ? .5 : -.5)));
    }
    viewer.querySelector('[data-viewer-close]').addEventListener('click', () => viewer.close());
  }

  const contents = document.querySelector('.contents');
  let updateChapterNavigation = () => {};
  if (contents) {
    const toggle = contents.querySelector('.contents-toggle');
    const current = contents.querySelector('.current-chapter');
    const links = Array.from(contents.querySelectorAll('[data-chapter]'));
    const chapters = links.map(link => ({link, section:document.getElementById(link.dataset.chapter)}))
      .filter(chapter => chapter.section);
    let activeLink = contents.querySelector('[aria-current="location"]');
    let pending = false;
    function setActive(link) {
      if (activeLink !== link) {
        if (activeLink) activeLink.removeAttribute('aria-current');
        link.setAttribute('aria-current','location');
        activeLink = link;
        // Keep the selected chapter visible in an independently scrolling desktop directory.
        if (contents.scrollHeight > contents.clientHeight && window.innerWidth > 780) {
          const outer=contents.getBoundingClientRect(), inner=link.getBoundingClientRect();
          if (inner.top < outer.top) contents.scrollTop -= outer.top-inner.top+12;
          else if (inner.bottom > outer.bottom) contents.scrollTop += inner.bottom-outer.bottom+12;
        }
      }
      current.textContent=link.textContent.trim();
    }
    function setExpanded(expanded) {
      contents.classList.toggle('is-open',expanded);
      toggle.setAttribute('aria-expanded',String(expanded));
      if (expanded && activeLink) {
        const panel = contents.querySelector('.contents-body');
        const outer = panel.getBoundingClientRect(), inner = activeLink.getBoundingClientRect();
        if (inner.top < outer.top) panel.scrollTop -= outer.top-inner.top+12;
        else if (inner.bottom > outer.bottom) panel.scrollTop += inner.bottom-outer.bottom+12;
      }
    }
    function update() {
      pending = false;
      const offset = window.innerWidth <= 780 ? 100 : 120;
      let selected = chapters[0];
      for (const chapter of chapters) {
        if (chapter.section.getBoundingClientRect().top <= offset) selected=chapter;
        else break;
      }
      if (window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 4) {
        selected=chapters[chapters.length-1];
      }
      if (selected) setActive(selected.link);
    }
    function scheduleUpdate() {
      if (!pending) { pending=true; requestAnimationFrame(update); }
    }
    toggle.addEventListener('click',() => setExpanded(toggle.getAttribute('aria-expanded') !== 'true'));
    for (const {link} of chapters) {
      link.addEventListener('click',() => { setActive(link); setExpanded(false); });
    }
    window.addEventListener('scroll',scheduleUpdate,{passive:true});
    window.addEventListener('resize',scheduleUpdate);
    window.addEventListener('load',scheduleUpdate);
    window.addEventListener('hashchange',scheduleUpdate);
    updateChapterNavigation=update;
  }

  const languageButtons = Array.from(document.querySelectorAll('[data-language]'));
  const pageLinks = Array.from(document.querySelectorAll('[data-page-link]'), element => ({element, href:element.getAttribute('href')}));
  const readmeLink = document.querySelector('[data-readme-link]');
  function applyLanguage() {
    document.documentElement.lang = text('en','zh-CN');
    for (const item of translatedElements) item.element.textContent=text(item.en,item.zh);
    for (const item of translatedAttributes) item.element.setAttribute(item.attribute,text(item.en,item.zh));
    for (const {element,href} of pageLinks) element.href=pageURL(href);
    if (readmeLink) readmeLink.href=readmeLink.href.replace(/README(?:\.zh-CN)?\.md$/,text('README.md','README.zh-CN.md'));
    for (const button of languageButtons) button.setAttribute('aria-pressed',String(button.dataset.language===language));
    filter(); renderComparison(); updateChapterNavigation();
  }
  for (const button of languageButtons) {
    button.addEventListener('click', () => {
      language=button.dataset.language;
      rememberLanguage();
      const url=new URL(location.href);
      url.searchParams.set('lang',language);
      history.replaceState(null,'',url);
      applyLanguage();
    });
  }
  if (validLanguage(params.get('lang'))) rememberLanguage();
  applyLanguage();
})();
