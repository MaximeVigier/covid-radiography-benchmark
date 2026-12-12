(() => {
"use strict";
const D = window.DATA;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const C = {ink:css('--ink'),muted:css('--muted'),faint:css('--faint'),line:css('--line'),line2:css('--line2'),acc:css('--acc'),amber:css('--amber'),sky:css('--sky'),bg:css('--bg'),bg2:css('--bg2'),bg3:css('--bg3')};
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
const L = d3.formatLocale({decimal:",",thousands:"\u202f",grouping:[3],currency:["","\u00a0€"]});
const f0 = L.format(",.0f"), f2 = L.format(".2f"), f3 = L.format(".3f"), pct = L.format(".0%");

const CLS = D.classes;
const CLAB = {"COVID":"COVID-19","Lung_Opacity":"Opacité pulmonaire","Normal":"Sain","Viral Pneumonia":"Pneumonie virale"};
const CCOL = {"COVID":css('--c-covid'),"Lung_Opacity":css('--c-opa'),"Normal":css('--c-norm'),"Viral Pneumonia":css('--c-vir')};
const SRC = Object.fromEntries(D.sources.map(s=>[s.k,s]));
const FAM = {tl:{n:"Transfer learning",c:C.amber},cnn:{n:"CNN maison",c:C.acc},ml:{n:"ML classique",c:C.sky},ref:{n:"Référence",c:C.faint}};
const dot = c => `<span class="sw" style="background:${CCOL[c]}"></span>`;

// infobulle
const tip = document.getElementById('tip');
function showTip(html, ev){ tip.innerHTML = html; tip.classList.add('on'); moveTip(ev); }
function moveTip(ev){ const w=tip.offsetWidth,h=tip.offsetHeight; let x=ev.clientX+16,y=ev.clientY+16;
  if(x+w>innerWidth-8) x=ev.clientX-w-16; if(y+h>innerHeight-8) y=ev.clientY-h-16; tip.style.left=x+'px'; tip.style.top=y+'px'; }
function hideTip(){ tip.classList.remove('on'); }

function seg(el, items, cur, on){
  const s = d3.select(el);
  s.selectAll('button').data(items).join('button').attr('type','button')
    .html(d=>(d.c?`<span class="dot" style="background:${d.c}"></span>`:'')+d.n)
    .classed('on',d=>d.k===cur).on('click',(ev,d)=>{ s.selectAll('button').classed('on',x=>x.k===d.k); on(d.k); });
}
const charts = [];
const register = (id, draw) => charts.push({el:document.getElementById(id), draw, seen:false});
const state = {model:'densenet', fam:null, norm:true, src:'bimcv', stage:'masked'};

// ======================================================================
// HERO : mur d'images
// ======================================================================
(function wall(){
  const el = document.getElementById('wall');
  const order = ['bimcv','cxnet','eurorad','mlwg','ieee','sirm','rsna','gz'];
  const cells = [];
  order.forEach(k=>D.gallery[k].forEach(g=>cells.push({...g,s:k})));
  // 8 sources × 6 = 48 images, mélangées par paires de lignes pour la grille de 12
  const sel = d3.select(el).selectAll('div.cell').data(cells).join('div').attr('class','cell')
    .style('--cc',d=>CCOL[d.c]);
  sel.append('img').attr('src',d=>'img/'+d.f).attr('alt',d=>CLAB[d.c]).attr('loading','eager')
    .style('transition-delay',(d,i)=>REDUCED?'0s':`${(i%16)*30+Math.floor(i/16)*60}ms`);
  sel.on('pointerenter',(ev,d)=>{ el.classList.add('dim'); sel.classed('hl',x=>x.s===d.s);
      showTip(`<div class="t">${SRC[d.s].n}</div>${SRC[d.s].d}<br>${dot(d.c)}<b>${CLAB[d.c]}</b>`,ev); })
    .on('pointermove',moveTip).on('pointerleave',()=>{ el.classList.remove('dim'); sel.classed('hl',false); hideTip(); });
  document.getElementById('f-n').textContent = f0(D.n_total);
  document.getElementById('f-f1').textContent = f3(D.models.densenet.f1);
})();

// ======================================================================
// 01 : Sankey sources -> classes
// ======================================================================
function sankeyChart(el, first){
  const W = el.clientWidth, H = W<600?520:440, m={t:10,r:W<600?96:170,b:10,l:W<600?92:200};
  const sn = s => W<600?({ieee:'ieee8023',mlwg:'ml-workgroup',bimcv:'BIMCV',rsna:'RSNA'}[s]||SRC[s].n):SRC[s].n;
  const cn = c => W<600?({"Lung_Opacity":"Opacité","Viral Pneumonia":"Pn. virale"}[c]||CLAB[c]):CLAB[c];
  const svg = d3.select(el).html('').append('svg').attr('width',W).attr('height',H);
  const srcOrder = ['bimcv','cxnet','eurorad','mlwg','ieee','sirm','rsna','gz'];
  const tot = d3.sum(D.flux_all,d=>d.n);
  const gap = 10, colH = H-m.t-m.b;
  const k = (colH - gap*7)/tot;
  // positions des sources
  let y0 = m.t; const sp = {};
  srcOrder.forEach(s=>{ const n=d3.sum(D.flux_all.filter(f=>f.s===s),d=>d.n); sp[s]={y:y0,h:n*k,n,off:0}; y0+=n*k+gap; });
  const gapC = (colH - tot*k)/3; let yc = m.t; const cp = {};
  CLS.forEach(c=>{ const n=d3.sum(D.flux_all.filter(f=>f.c===c),d=>d.n); cp[c]={y:yc,h:n*k,n,off:0}; yc+=n*k+gapC; });
  const x0 = m.l, x1 = W-m.r, nw = 8;
  const flows = [];
  srcOrder.forEach(s=>CLS.forEach(c=>{ const f=D.flux_all.find(d=>d.s===s&&d.c===c); if(!f) return;
    const h=f.n*k; flows.push({s,c,n:f.n,ys:sp[s].y+sp[s].off+h/2,yc:cp[c].y+cp[c].off+h/2,h}); sp[s].off+=h; cp[c].off+=h; }));
  const link = d3.linkHorizontal().x(d=>d[0]).y(d=>d[1]);
  const fl = svg.append('g').selectAll('path').data(flows).join('path')
    .attr('d',d=>link({source:[x0+nw,d.ys],target:[x1-nw,d.yc]})).attr('fill','none')
    .attr('stroke',d=>CCOL[d.c]).attr('stroke-opacity',.32).attr('stroke-width',d=>Math.max(1,d.h));
  if(first && !REDUCED){ fl.attr('stroke-dasharray',function(){const l=this.getTotalLength();return `${l} ${l}`;}).attr('stroke-dashoffset',function(){return this.getTotalLength();})
      .transition().delay((d,i)=>i*90).duration(1100).ease(d3.easeCubicInOut).attr('stroke-dashoffset',0).on('end',function(){d3.select(this).attr('stroke-dasharray',null);}); }
  fl.on('pointerenter',function(ev,d){ fl.attr('stroke-opacity',x=>x===d?.75:.1);
      showTip(`<div class="t">${SRC[d.s].n} → ${CLAB[d.c]}</div><b>${f0(d.n)}</b> images<br>${SRC[d.s].d}`,ev); })
    .on('pointermove',moveTip).on('pointerleave',()=>{ fl.attr('stroke-opacity',.32); hideTip(); });
  // nœuds
  const ns = svg.append('g').selectAll('g').data(srcOrder).join('g');
  ns.append('rect').attr('x',x0).attr('y',s=>sp[s].y).attr('width',nw).attr('height',s=>Math.max(2,sp[s].h)).attr('fill',C.ink).attr('rx',1.5);
  ns.append('text').attr('class','lbl').attr('x',x0-10).attr('y',s=>sp[s].y+sp[s].h/2+4).attr('text-anchor','end').attr('fill',C.ink).text(sn);
  if(W>=600) ns.append('text').attr('class','lbl-faint').attr('x',x0-10).attr('y',s=>sp[s].y+sp[s].h/2+19).attr('text-anchor','end').text(s=>f0(sp[s].n)).filter(s=>sp[s].h<26).remove();
  const nc = svg.append('g').selectAll('g').data(CLS).join('g');
  nc.append('rect').attr('x',x1-nw).attr('y',c=>cp[c].y).attr('width',nw).attr('height',c=>cp[c].h).attr('fill',c=>CCOL[c]).attr('rx',1.5);
  nc.append('text').attr('class','lbl').attr('x',x1+10).attr('y',c=>cp[c].y+cp[c].h/2).attr('fill',C.ink).text(cn);
  nc.append('text').attr('class','lbl-faint').attr('x',x1+10).attr('y',c=>cp[c].y+cp[c].h/2+15).text(c=>W<600?f0(cp[c].n):`${f0(cp[c].n)} images`);
}

// ======================================================================
// 02 : pipeline
// ======================================================================
(function pipeline(){
  const el = d3.select('#pipe');
  const fig = el.selectAll('figure').data(D.pipe).join('figure');
  const ph = fig.append('div').attr('class','ph');
  ['raw','mask','masked'].forEach(s=>ph.append('img').attr('class','st-'+s).attr('src',d=>'img/'+d[s]).attr('alt',d=>CLAB[d.c]));
  fig.append('figcaption').html(d=>dot(d.c)+CLAB[d.c]);
  const show = s => { ['raw','mask','masked'].forEach(x=>ph.selectAll('img.st-'+x).style('opacity',x===s?1:0)); };
  seg('#stage-seg',[{k:'raw',n:'1 · Brute'},{k:'mask',n:'2 · Masque'},{k:'masked',n:'3 · Poumons isolés'}],'masked',k=>show(k));
  show('masked');
  // répartition des splits
  const sp = D.split, tot = sp.train+sp.validation+sp.test;
  const bar = d3.select('#splitbar');
  bar.append('div').attr('class','bar').selectAll('div').data([['Entraînement',sp.train,C.ink],['Validation',sp.validation,C.muted],['Test',sp.test,C.acc]]).join('div')
    .style('flex',d=>d[1]).style('background',d=>d[2]).text(d=>`${d[0]} · ${f0(d[1])}`);
  bar.append('div').attr('class','lg').html(`<span>${f0(tot)} images après nettoyage (sur ${f0(D.n_total)}), découpage stratifié 80 / 10 / 10</span><span>doublons, flous et outliers retirés</span>`);
})();

// ======================================================================
// 03 : benchmark
// ======================================================================
function benchChart(el, first){
  const data = D.bench, W = el.clientWidth, rh = 21, m={t:26,r:56,b:30,l:W<600?150:260};
  const H = m.t+m.b+data.length*rh;
  const svg = d3.select(el).html('').append('svg').attr('width',W).attr('height',H);
  const x = d3.scaleLinear().domain([0,1]).range([m.l,W-m.r]);
  svg.append('g').attr('class','gridline').attr('transform',`translate(0,${H-m.b})`).call(d3.axisBottom(x).ticks(5).tickSize(-(H-m.t-m.b)).tickFormat(f2))
    .call(s=>s.selectAll('text').attr('class','lbl-faint').attr('dy',14)).call(s=>s.select('.domain').remove());
  svg.append('text').attr('class','lbl-faint').attr('x',W-m.r).attr('y',m.t-12).attr('text-anchor','end').text('F1 macro · test');
  const rows = svg.selectAll('g.r').data(data).join('g').attr('class','r').attr('transform',(d,i)=>`translate(0,${m.t+i*rh+rh/2})`);
  const op = d => !state.fam || d.fam===state.fam ? 1 : .18;
  rows.append('text').attr('class','lbl').attr('x',m.l-14).attr('y',4).attr('text-anchor','end')
    .attr('fill',d=>d.fam==='ref'?C.faint:C.muted).text(d=>W<600&&d.name.length>22?d.name.slice(0,21)+'…':d.name);
  rows.append('line').attr('x1',x(0)).attr('x2',x(0)).attr('stroke',d=>FAM[d.fam].c).attr('stroke-opacity',.35).attr('stroke-width',1)
    .transition().duration(first&&!REDUCED?900:0).delay((d,i)=>first?i*18:0).attr('x2',d=>x(d.f1));
  rows.filter(d=>d.ci).append('line').attr('x1',d=>x(d.ci[0])).attr('x2',d=>x(d.ci[1])).attr('stroke',d=>FAM[d.fam].c).attr('stroke-width',5).attr('stroke-opacity',.35).attr('stroke-linecap','round');
  rows.append('circle').attr('cx',x(0)).attr('r',4.5).attr('fill',d=>d.archived?FAM[d.fam].c:C.bg).attr('stroke',d=>FAM[d.fam].c).attr('stroke-width',1.5)
    .transition().duration(first&&!REDUCED?900:0).delay((d,i)=>first?i*18:0).attr('cx',d=>x(d.f1));
  rows.append('text').attr('class','lbl-faint').attr('x',d=>x(d.ci?d.ci[1]:d.f1)+10).attr('y',4).text(d=>f3(d.f1));
  rows.append('rect').attr('x',0).attr('y',-rh/2).attr('width',W).attr('height',rh).attr('fill','transparent')
    .on('pointerenter',(ev,d)=>showTip(`<div class="t">${d.name}</div>${FAM[d.fam].n}<br>F1 macro <b>${f3(d.f1)}</b>${d.ci?`<br>IC 95 % [${f3(d.ci[0])} ; ${f3(d.ci[1])}]`:'<br>prédictions non archivées'}`,ev))
    .on('pointermove',moveTip).on('pointerleave',hideTip);
  rows.style('opacity',op);
  // seuil du hasard
  const dm = data.find(d=>d.name.includes('stratified'));
  if(dm){ svg.append('line').attr('x1',x(dm.f1)).attr('x2',x(dm.f1)).attr('y1',m.t-4).attr('y2',H-m.b).attr('stroke',C.faint).attr('stroke-dasharray','2 3');
    svg.append('text').attr('class','lbl-faint').attr('x',x(dm.f1)+6).attr('y',m.t-12).text('hasard'); }
}
seg('#fam-seg',[{k:null,n:'Toutes'},...['cnn','tl','ml'].map(k=>({k,n:FAM[k].n,c:FAM[k].c}))],null,k=>{
  state.fam=k; d3.select('#bench').selectAll('g.r').transition().duration(300).style('opacity',d=>!k||d.fam===k?1:.18); });

// ======================================================================
// 04 : ablation
// ======================================================================
function ablationChart(el, first){
  const ks = [1,2,3,4,5,6].map(n=>({n, m:D.models[`cnn_${n}_niveaux`]}));
  const W = el.clientWidth, H = 340, m={t:20,r:20,b:40,l:44};
  const svg = d3.select(el).html('').append('svg').attr('width',W).attr('height',H);
  const x = d3.scalePoint().domain(ks.map(d=>d.n)).range([m.l,W-m.r]).padding(.3);
  const y = d3.scaleLinear().domain([.6,.95]).range([H-m.b,m.t]);
  svg.append('g').attr('class','gridline').attr('transform',`translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(W-m.l-m.r)).tickFormat(f2))
    .call(s=>s.selectAll('text').attr('class','lbl-faint').attr('x',-8)).call(s=>s.select('.domain').remove());
  svg.append('g').attr('class','axis').attr('transform',`translate(0,${H-m.b})`).call(d3.axisBottom(x).tickSize(0).tickPadding(12).tickFormat(d=>`${d} bloc${d>1?'s':''}`)).call(s=>s.select('.domain').attr('stroke',C.line2));
  const dn = D.models.densenet;
  svg.append('rect').attr('x',m.l).attr('width',W-m.l-m.r).attr('y',y(dn.f1_ci[1])).attr('height',y(dn.f1_ci[0])-y(dn.f1_ci[1])).attr('fill',C.amber).attr('fill-opacity',.1);
  svg.append('line').attr('x1',m.l).attr('x2',W-m.r).attr('y1',y(dn.f1)).attr('y2',y(dn.f1)).attr('stroke',C.amber).attr('stroke-dasharray','5 4');
  svg.append('text').attr('class','lbl').attr('x',m.l+8).attr('y',y(dn.f1_ci[1])-8).attr('fill',C.amber).text(`DenseNet pré-entraîné · ${f3(dn.f1)}`);
  svg.append('path').datum(ks).attr('fill',C.acc).attr('fill-opacity',.12)
    .attr('d',d3.area().x(d=>x(d.n)).y0(d=>y(d.m.f1_ci[0])).y1(d=>y(d.m.f1_ci[1])).curve(d3.curveMonotoneX));
  const ln = svg.append('path').datum(ks).attr('fill','none').attr('stroke',C.acc).attr('stroke-width',2)
    .attr('d',d3.line().x(d=>x(d.n)).y(d=>y(d.m.f1)).curve(d3.curveMonotoneX));
  if(first && !REDUCED){ const l=ln.node().getTotalLength(); ln.attr('stroke-dasharray',`${l} ${l}`).attr('stroke-dashoffset',l).transition().duration(1400).attr('stroke-dashoffset',0); }
  svg.selectAll('circle.p').data(ks).join('circle').attr('class','p').attr('cx',d=>x(d.n)).attr('cy',d=>y(d.m.f1)).attr('r',4.5).attr('fill',C.bg).attr('stroke',C.acc).attr('stroke-width',2)
    .on('pointerenter',(ev,d)=>showTip(`<div class="t">CNN maison · ${d.n} bloc${d.n>1?'s':''}</div>F1 <b>${f3(d.m.f1)}</b><br>IC 95 % [${f3(d.m.f1_ci[0])} ; ${f3(d.m.f1_ci[1])}]<br>rappel COVID <b>${f2(d.m.rec[0])}</b>`,ev))
    .on('pointermove',moveTip).on('pointerleave',hideTip);
  svg.selectAll('text.v').data(ks).join('text').attr('class','lbl-faint halo').attr('x',d=>x(d.n)).attr('y',d=>y(d.m.f1)+20).attr('text-anchor','middle').text(d=>f3(d.m.f1));
}
(function pairs(){
  const p = D.pairs['densenet-cnn_5_niveaux'], q = D.pairs['densenet-cnn_3_niveaux'];
  document.getElementById('pair-callout').innerHTML = `Entre DenseNet et le CNN maison à 5 blocs, l'écart de F1 est compris entre <em>${f3(p[0])} et +${f3(p[1])}</em>&nbsp;: aucune différence mesurable.`;
  document.getElementById('pair-note').innerHTML = `Bootstrap apparié, 1&nbsp;000 tirages sur les 2&nbsp;084 images du test. Même conclusion contre le CNN à 3 blocs (écart entre ${f3(q[0])} et +${f3(q[1])}). <b>Le transfer learning n'apporte rien de mesurable ici</b>, pour un modèle beaucoup plus lourd.`;
})();

// ======================================================================
// 05 : confusion + rappel + erreurs
// ======================================================================
const MODSEL = [{k:'densenet',n:'DenseNet'},{k:'cnn_5_niveaux',n:'CNN 5 blocs'},{k:'vgg16',n:'VGG16'},{k:'rforrest',n:'Random Forest'}];
function cmDraw(){
  const md = D.models[state.model], cm = md.cm, el = d3.select('#cm').html('');
  const SH = {"COVID":"COVID","Lung_Opacity":"Opacité","Normal":"Sain","Viral Pneumonia":"Pneum. vir."};
  el.append('div');
  CLS.forEach(c=>el.append('div').attr('class','h').text('→ '+SH[c]));
  CLS.forEach((c,i)=>{ const rs=d3.sum(cm[i]);
    el.append('div').attr('class','r').html(dot(c)+SH[c]);
    cm[i].forEach((v,j)=>{ const p=v/rs, val=state.norm?p:v/600;
      el.append('div').attr('class','c'+(i===j?' diag':''))
        .style('background',i===j?`color-mix(in srgb, ${C.acc} ${Math.round(Math.min(1,val)*85)}%, ${C.bg2})`:`color-mix(in srgb, ${C.ink} ${Math.round(Math.min(1,val)*70)}%, ${C.bg2})`)
        .style('color',(i!==j&&p>.4)?C.bg:C.ink)
        .text(state.norm?pct(p):f0(v))
        .on('pointerenter',ev=>showTip(`<div class="t">${CLAB[c]} → ${CLAB[CLS[j]]}</div><b>${f0(v)}</b> images sur ${f0(rs)} (${pct(p)})`,ev)).on('pointermove',moveTip).on('pointerleave',hideTip);
    }); });
}
function recallChart(el){
  const md = D.models[state.model], W = el.clientWidth, H = 230, m={t:6,r:46,b:6,l:130};
  const svg = d3.select(el).html('').append('svg').attr('width',W).attr('height',H);
  const x = d3.scaleLinear().domain([0,1]).range([m.l,W-m.r]);
  const y = d3.scaleBand().domain(CLS).range([m.t,H-m.b]).padding(.42);
  CLS.forEach((c,i)=>{
    svg.append('text').attr('class','lbl').attr('x',m.l-12).attr('y',y(c)+y.bandwidth()/2+4).attr('text-anchor','end').text(CLAB[c]);
    svg.append('rect').attr('x',x(0)).attr('y',y(c)).attr('width',x(1)-x(0)).attr('height',y.bandwidth()).attr('fill',C.bg2).attr('rx',3);
    svg.append('rect').attr('x',x(0)).attr('y',y(c)).attr('height',y.bandwidth()).attr('fill',CCOL[c]).attr('rx',3).attr('width',0)
      .transition().duration(REDUCED?0:700).attr('width',x(md.rec[i])-x(0));
    svg.append('text').attr('class','lbl').attr('fill',C.ink).attr('x',x(md.rec[i])+8).attr('y',y(c)+y.bandwidth()/2+4).text(f2(md.rec[i]));
  });
  if(state.model!=='rforrest'){ const ci = md.rec_covid_ci;
    svg.append('line').attr('x1',x(ci[0])).attr('x2',x(ci[1])).attr('y1',y('COVID')-5).attr('y2',y('COVID')-5).attr('stroke',C.ink).attr('stroke-opacity',.6); }
}
function missDraw(){
  const n = D.n_miss;
  document.getElementById('miss-title').textContent = `Cas COVID manqués par DenseNet · ${n} sur ${f0(D.models.densenet.cm[0].reduce((a,b)=>a+b))}`;
  d3.select('#miss').selectAll('figure').data(D.errors).join(enter=>{ const f=enter.append('figure'); f.append('img'); f.append('figcaption'); return f; })
    .call(f=>f.select('img').attr('src',d=>'img/'+d.f).attr('alt','radio COVID mal classée'))
    .call(f=>f.select('figcaption').html(d=>`prédit <b>${CLAB[d.p]}</b><br>${SRC[d.s].n}`));
}

// ======================================================================
// 06 : par source
// ======================================================================
const ROWS = [['COVID','bimcv'],['COVID','cxnet'],['COVID','eurorad'],['COVID','mlwg'],['COVID','ieee'],['COVID','sirm'],
              ['Lung_Opacity','rsna'],['Normal','rsna'],['Normal','gz'],['Viral Pneumonia','gz']];
function bySrcChart(el, first){
  const md = D.models[state.model], W = el.clientWidth, rh = 34, m={t:22,r:50,b:8,l:W<600?124:190};
  const SN = {ieee:'ieee8023',mlwg:'ml-workgroup'}, SC = {"COVID":"COVID","Lung_Opacity":"Opacité","Normal":"Sain","Viral Pneumonia":"Pn. virale"};
  const H = m.t+m.b+ROWS.length*rh;
  const svg = d3.select(el).html('').append('svg').attr('width',W).attr('height',H);
  const x = d3.scaleLinear().domain([0,1]).range([m.l,W-m.r]);
  svg.append('text').attr('class','lbl-faint').attr('x',m.l).attr('y',10).text(W<600?'part bien classée':'part bien classée, couleur = classe prédite');
  ROWS.forEach(([c,s],i)=>{
    const cnt = md.src[`${c}|${s}`]; const n = d3.sum(Object.values(cnt)); const ok = cnt[c]/n; const y0 = m.t+i*rh;
    const g = svg.append('g').attr('class','src-row').attr('transform',`translate(0,${y0})`)
      .on('click',()=>{ state.src=s; srcView(); bySrcChart(el,false); })
      .on('pointerenter',ev=>showTip(`<div class="t">${SRC[s].n} · ${CLAB[c]}</div>${CLS.map(p=>`${dot(p)}${CLAB[p]} : <b>${cnt[p]}</b>`).join('<br>')}`,ev)).on('pointermove',moveTip).on('pointerleave',hideTip);
    g.append('rect').attr('width',W).attr('height',rh).attr('fill',s===state.src?C.bg2:'transparent').attr('rx',4);
    g.append('text').attr('class','lbl').attr('x',m.l-12).attr('y',rh/2-2).attr('text-anchor','end').attr('fill',s===state.src?C.ink:C.muted).text(W<600?(SN[s]||SRC[s].n):SRC[s].n);
    g.append('text').attr('class','lbl-faint').attr('x',m.l-12).attr('y',rh/2+12).attr('text-anchor','end').text(`${W<600?SC[c]:CLAB[c]} · n=${n}`);
    // barre empilée par prédiction
    let x0 = 0; const segs = [c,...CLS.filter(p=>p!==c)];
    segs.forEach(p=>{ const w = cnt[p]/n; if(!w) return;
      g.append('rect').attr('x',x(x0)).attr('y',rh/2-7).attr('height',14).attr('fill',CCOL[p]).attr('fill-opacity',p===c?.9:.55)
        .attr('width',first&&!REDUCED?0:Math.max(0,x(x0+w)-x(x0)-1)).transition().duration(first&&!REDUCED?700:0).delay(i*50).attr('width',Math.max(0,x(x0+w)-x(x0)-1));
      x0+=w; });
    g.append('text').attr('class','lbl').attr('fill',C.ink).attr('x',W-m.r+10).attr('y',rh/2+4).text(pct(ok));
  });
}
function srcView(){
  const s = SRC[state.src];
  document.getElementById('src-name').textContent = s.n;
  const n = D.flux_all.filter(f=>f.s===state.src);
  document.getElementById('src-desc').innerHTML = `${s.d}<br>${n.map(f=>`${dot(f.c)}${CLAB[f.c]} · ${f0(f.n)}`).join(' &nbsp; ')}`;
  d3.select('#src-thumbs').selectAll('figure').data(D.gallery[state.src]).join(enter=>{ const f=enter.append('figure'); f.append('img'); return f; })
    .select('img').attr('src',d=>'img/'+d.f).attr('alt',s.n);
}
(function evidence(){
  const sc = D.shortcut['4desc'];
  document.getElementById('ev-short').innerHTML = `Avec seulement <b>4 moyennes globales</b> par image (luminosité dans et hors du masque, surface pulmonaire, netteté), une forêt aléatoire retrouve <b>${pct(sc.rec[3])} des pneumonies virales</b>. Aucune forme n'est analysée&nbsp;: la taille de la cage thoracique et le style de l'image suffisent en bonne partie.`;
})();

// contrôles partagés « modèle »
function setModel(k){ state.model=k; d3.selectAll('.model-seg').selectAll('button').classed('on',d=>d.k===k);
  cmDraw(); recallChart(document.getElementById('recall')); const e=document.getElementById('bysrc'); if(charts.find(c=>c.el===e).seen) bySrcChart(e,false); }
document.querySelectorAll('.model-seg').forEach(el=>seg(el,MODSEL,state.model,setModel));
seg('#norm-seg',[{k:true,n:'%'},{k:false,n:'effectifs'}],true,k=>{ state.norm=k; cmDraw(); });

// ======================================================================
// orchestration
// ======================================================================
register('sankey', sankeyChart);
register('bench', benchChart);
register('ablation', ablationChart);
register('recall', (el)=>{ cmDraw(); recallChart(el); missDraw(); });
register('bysrc', bySrcChart);
srcView();

const io = new IntersectionObserver(es=>es.forEach(e=>{
  if(!e.isIntersecting) return;
  const c = charts.find(c=>c.el===e.target);
  if(c && !c.seen){ c.seen=true; c.draw(c.el,true); }
  if(e.target.classList.contains('rv')) { e.target.classList.add('in'); io.unobserve(e.target); }
}),{rootMargin:'0px 0px -12% 0px'});
charts.forEach(c=>io.observe(c.el));
document.querySelectorAll('.rv').forEach(el=>io.observe(el));
let rt; addEventListener('resize',()=>{ clearTimeout(rt); rt=setTimeout(()=>charts.forEach(c=>{ if(c.seen) c.draw(c.el,false); }),160); });

const top = document.getElementById('top'), prog = document.getElementById('progress');
const links = [...document.querySelectorAll('#nav a')], secs = links.map(a=>document.querySelector(a.getAttribute('href')));
addEventListener('scroll',()=>{
  const h = document.documentElement; const p = h.scrollTop/(h.scrollHeight-h.clientHeight);
  prog.style.width = (p*100)+'%'; top.classList.toggle('scrolled', h.scrollTop>20);
  let cur=-1; secs.forEach((s,i)=>{ if(s.getBoundingClientRect().top < innerHeight*0.4) cur=i; });
  links.forEach((a,i)=>a.classList.toggle('on',i===cur));
},{passive:true});
})();
