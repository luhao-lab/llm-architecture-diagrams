(() => {
  const search = document.querySelector('#search');
  if (search) {
    const cards = Array.from(document.querySelectorAll('.card[data-family]'));
    const family = document.querySelector('#family'), mechanism = document.querySelector('#mechanism');
    const count = document.querySelector('#count'), empty = document.querySelector('#empty');
    function filter() {
      const terms = search.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
      let shown = 0;
      for (const card of cards) {
        const ok = (!family.value || card.dataset.family === family.value) &&
          (!mechanism.value || card.dataset.mechanisms.split('|').includes(mechanism.value)) &&
          terms.every(term => card.dataset.search.includes(term));
        card.hidden = !ok;
        if (ok) shown++;
      }
      count.textContent = `${shown} of ${cards.length} models`;
      empty.style.display = shown === 0 ? 'block' : 'none';
    }
    [search, family, mechanism].forEach(element => element.addEventListener('input', filter));
    filter();
  }
  const compare = document.querySelector('#compare-data');
  if (compare) {
    const models = JSON.parse(compare.textContent);
    const map = new Map(models.map(model => [model.id, model]));
    const left = document.querySelector('#model-a'), right = document.querySelector('#model-b');
    const body = document.querySelector('#compare-body');
    const previews = document.querySelector('#compare-thumbs');
    const params = new URLSearchParams(location.search);
    for (const [control, name] of [[left,'a'],[right,'b']]) {
      if (map.has(params.get(name))) control.value=params.get(name);
    }
    const rows = [
      ['Model','name'],['Family','family'],['Architecture','architecture'],['Configured layers','layers'],
      ['Hidden size','hidden'],['Configured context','context'],['Parameters (published class)','parameters'],
      ['Mechanisms','mechanism_text'],['Logical cache / state (MiB)','state_mib'],
      ['Modeled decode (GFLOPs/token)','decode_gflops'],['State coverage','state_coverage'],
      ['Runtime evidence','runtime_label'],['Scope','scope']
    ];
    function render() {
      const a=map.get(left.value),b=map.get(right.value);
      document.querySelector('#head-a').textContent=a.name;document.querySelector('#head-b').textContent=b.name;
      body.replaceChildren();previews.replaceChildren();
      for (const [label,key] of rows) {
        const tr=document.createElement('tr');
        for (const val of [label,a[key],b[key]]) {const td=document.createElement('td');td.textContent=val===undefined||val===''?'—':val;tr.appendChild(td);}
        body.appendChild(tr);
      }
      for (const model of [a,b]) {
        const link=document.createElement('a');link.href=`models/${model.id}/`;
        const img=document.createElement('img');img.src=`models/${model.id}/architecture.svg`;img.alt=`${model.name} model architecture`;
        const title=document.createElement('b');title.textContent=model.name;link.append(img,title);previews.appendChild(link);
      }
      const url=new URL(location.href);url.searchParams.set('a',a.id);url.searchParams.set('b',b.id);history.replaceState(null,'',url);
    }
    left.addEventListener('change',render);right.addEventListener('change',render);render();
  }
})();
