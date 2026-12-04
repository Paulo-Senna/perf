"""Relatório HTML interativo e autocontido (polígono com um vértice por módulo analisado)."""
from __future__ import annotations

import json
import logging

from .config import Config
from .score import score

log = logging.getLogger("polyprobe")

NOMES = {"linguagem": "Linguagem", "producao": "Produção", "conhecimento": "Conhecimento",
         "raciocinio": "Raciocínio", "codigo": "Código", "memoria": "Memória e atenção"}

# habilidade → (benchmark de origem, métrica do trabalho original, acerto esperado ao acaso)
INFO = {
    "linguagem.compreensao": ["Belebele", "acurácia, 4 alternativas", 0.25],
    "linguagem.traducao": ["FLORES+", "juiz c/ referência ≥ 7/10", None],
    "linguagem.sintese": ["CNN/DailyMail", "juiz c/ referência ≥ 7/10", None],
    "linguagem.extracao": ["SQuAD", "F1 de tokens ≥ 0,8", 0.0],
    "linguagem.classificacao": ["AG News", "acurácia, 4 rótulos", 0.25],
    "producao.argumentativa": ["Anthropic/persuasion", "juiz ≥ 7/10", None],
    "producao.criativa": ["WildBench", "juiz + checklist ≥ 7/10", None],
    "producao.revisao": ["WildBench", "juiz + checklist ≥ 7/10", None],
    "conhecimento.geral": ["MMLU-Pro", "acurácia, 10 alternativas", 0.10],
    "conhecimento.especializado": ["MMLU-Pro", "acurácia, 10 alternativas", 0.10],
    "conhecimento.senso_comum": ["HellaSwag", "acurácia, 4 alternativas", 0.25],
    "raciocinio.logico": ["BBH", "exact match (CoT)", 0.33],
    "raciocinio.causal": ["BBH causal_judgement", "exact match (CoT)", 0.50],
    "raciocinio.abstrato": ["BBH", "exact match (CoT)", 0.10],
    "raciocinio.matematico": ["MATH", "exact match do \\boxed{} (math-verify)", 0.0],
    "raciocinio.quantitativo": ["GSM8K", "exact match do número final", 0.0],
    "codigo.geracao": ["HumanEval+", "pass@1 (testes)", 0.0],
    "codigo.compreensao": ["CRUXEval", "acerto da saída prevista", 0.0],
    "codigo.depuracao": ["HumanEvalPack", "pass@1 (testes)", 0.0],
    "memoria.recuperacao": ["RULER (NIAH)", "string match", 0.0],
    "memoria.associativa": ["NoLiMa", "string match + comprimento efetivo", 0.0],
    "memoria.multi_hop": ["RULER (variable tracking)", "todas as variáveis", 0.0],
    "memoria.distratores": ["RULER (multi-key)", "string match", 0.0],
}

HTML = r"""<!doctype html>
<html lang="pt-br"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Perfil polyprobe</title>
<style>
:root{--bg:#faf9f5;--card:#fff;--tx:#1f1e1d;--tx2:#5f5e5a;--bd:#e3e1d9;--ac:#7F77DD;--ac2:#534AB7;--acbg:rgba(127,119,221,.22);--ok:#3B6D11;--okbg:#EAF3DE;--bad:#A32D2D;--badbg:#FCEBEB;--ref:#888780;--hl:rgba(239,159,39,.13);--hls:#EF9F27}
@media (prefers-color-scheme:dark){:root{--bg:#1a1a19;--card:#232322;--tx:#ecebe6;--tx2:#a8a69e;--bd:#3a3936;--acbg:rgba(127,119,221,.3);--ok:#97C459;--okbg:#27500A;--bad:#F09595;--badbg:#501313}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:15px/1.6 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:860px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:22px;font-weight:500;margin:0}h2{font-size:17px;font-weight:500;margin:0}
.card{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:16px 20px;margin:12px 0}
.mut{color:var(--tx2);font-size:13px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.kpi{background:var(--bg);border-radius:8px;padding:10px 12px}.kpi b{display:block;font-size:20px;font-weight:500}
svg text{font-family:inherit}.w{cursor:pointer}.w .f{fill:transparent}.w .e{stroke:var(--bd);stroke-width:1.2}.w .s{stroke:var(--bd);stroke-width:.8}
.w.on .f{fill:var(--hl)}.w.on .e,.w.on .s{stroke:var(--hls);stroke-width:2.5}
.halo{paint-order:stroke;stroke:var(--card);stroke-width:4px;stroke-linejoin:round}.w .lb{font-size:13px;fill:var(--tx2)}.w.on .lb{fill:var(--tx);font-weight:500}
table{width:100%;border-collapse:collapse;font-size:13px}th{font-weight:500;text-align:left;color:var(--tx2)}td,th{padding:6px 4px;border-top:1px solid var(--bd);vertical-align:middle}
.tag{font-size:12px;padding:2px 8px;border-radius:6px}.up{background:var(--okbg);color:var(--ok)}.down{background:var(--badbg);color:var(--bad)}
.bars{display:flex;gap:3px;align-items:flex-end;height:26px}.bars div{width:12px;background:var(--ac);border-radius:2px 2px 0 0}
.bars div.na{background:var(--bd);height:2px!important}
</style></head><body><main>
<div class="card" style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;align-items:center">
<div><h1 id="alvo"></h1><div class="mut" id="sub"></div></div><span class="mut" id="data"></span></div>
<div class="grid" id="kpis"></div>
<div class="card"><svg id="poly" viewBox="0 0 680 460" width="100%"></svg>
<div class="mut" style="display:flex;gap:18px;flex-wrap:wrap"><span>▬ alvo</span><span id="leg-ref" style="display:none">- - - referência: <span id="refname"></span></span><span>▲▼ nota do módulo vs. média do próprio modelo (±10)</span></div></div>
<div class="card" id="det"></div>
<div class="card mut" id="val"></div>
<p class="mut">Gerado pelo polyprobe. Nível = dificuldade (escala ADeLe 0–5) em que o modelo acerta 50%; 6 = acertou tudo. Memória: comprimento efetivo = maior contexto com acurácia ≥ 85% da base (regra do NoLiMa).</p>
</main>
<script>
const P=__DATA__, NOMES=__NOMES__, INFO=__INFO__;
const mods=Object.keys(P.modulos), N=mods.length;
document.getElementById('alvo').textContent=P.alvo;
document.getElementById('sub').textContent=`juiz: ${P.juiz} · anotador: ${P.anotador} · ${P.config.samples} amostras/item · temperatura ${P.config.temperatura}`;
document.getElementById('data').textContent=P.data;
const k=[["Módulos",N],["Respostas avaliadas",P.chamadas_alvo],["Tokens de prompt",P.tokens_prompt_total.toLocaleString('pt-BR')],["Validadas por humano",Object.values(P.validacao_humana).reduce((a,v)=>a+v.n,0)]];
document.getElementById('kpis').innerHTML=k.map(x=>`<div class="kpi"><span class="mut">${x[0]}</span><b>${x[1]}</b></div>`).join('');
const cx=340,cy=230,R=165,NS="http://www.w3.org/2000/svg",svg=document.getElementById('poly');
const A=i=>-Math.PI/2+i*2*Math.PI/N, pt=(a,r)=>[cx+r*Math.cos(a),cy+r*Math.sin(a)], mid=i=>A(i)+Math.PI/N;
const E=(t,o,p)=>{const e=document.createElementNS(NS,t);for(const a in o)e.setAttribute(a,o[a]);(p||svg).appendChild(e);return e};
[.25,.5,.75].forEach(f=>E('polygon',{points:mods.map((_,i)=>pt(A(i),R*f).join(',')).join(' '),fill:'none',stroke:'var(--bd)','stroke-width':.6}));
const W=mods.map((m,i)=>{const a=pt(A(i),R),b=pt(A(i+1),R),g=E('g',{class:'w'});
 E('path',{class:'f',d:`M${cx} ${cy}L${a} L${b}Z`},g);E('line',{class:'s',x1:cx,y1:cy,x2:a[0],y2:a[1]},g);E('line',{class:'s',x1:cx,y1:cy,x2:b[0],y2:b[1]},g);
 E('line',{class:'e',x1:a[0],y1:a[1],x2:b[0],y2:b[1]},g);
 const l=pt(mid(i),R+24),c=Math.cos(mid(i)),M=P.modulos[m];
 E('text',{class:'lb',x:l[0],y:l[1],'dominant-baseline':'central','text-anchor':c>.25?'start':c<-.25?'end':'middle'},g).textContent=`${NOMES[m]||m} · ${M.nota} ${M.sinal}`;
 g.onmouseenter=()=>show(i);g.onmouseleave=()=>show(sel);g.onclick=()=>{sel=i;show(i)};return g});
if(P.referencia){document.getElementById('leg-ref').style.display='';document.getElementById('refname').textContent=P.referencia.alvo;
 E('polygon',{points:mods.map((m,i)=>pt(mid(i),R*(P.referencia.notas[m]||0)/100).join(',')).join(' '),fill:'none',stroke:'var(--ref)','stroke-width':1.5,'stroke-dasharray':'5 4','pointer-events':'none'});}
E('polygon',{points:mods.map((m,i)=>pt(mid(i),R*P.modulos[m].nota/100).join(',')).join(' '),fill:'var(--acbg)',stroke:'var(--ac)','stroke-width':2,'pointer-events':'none'});
mods.forEach((m,i)=>{const p=pt(mid(i),R*P.modulos[m].nota/100);E('circle',{cx:p[0],cy:p[1],r:3.5,fill:'var(--ac2)','pointer-events':'none'})});
const c1=E('text',{class:'halo',x:cx,y:cy-8,'text-anchor':'middle',style:'font-size:14px;font-weight:500;fill:var(--tx);pointer-events:none'}),c2=E('text',{class:'halo',x:cx,y:cy+12,'text-anchor':'middle',style:'font-size:12px;fill:var(--tx2);pointer-events:none'});
let sel=0;
function bars(pl){let h='<div class="bars">';for(let l=1;l<=5;l++){const v=pl[l];h+=v?`<div title="nível ${l}: ${Math.round(v.acc*100)}% (n=${v.n})" style="height:${Math.max(2,v.acc*26)}px"></div>`:'<div class="na" title="sem itens"></div>'}return h+'</div>'}
function curve(sk){const ls=[...new Set(Object.values(sk).flatMap(s=>Object.keys(s.curva||{})))].map(Number).sort((a,b)=>a-b);if(!ls.length)return'';
 const w=600,h=180,px=i=>50+i*(w-80)/Math.max(1,ls.length-1),py=v=>h-30-v*(h-50),cols=['#7F77DD','#1D9E75','#D85A30','#378ADD'];
 let s=`<svg viewBox="0 0 ${w} ${h}" width="100%" style="margin-top:8px">`;[0,.5,1].forEach(v=>s+=`<line x1="50" x2="${w-30}" y1="${py(v)}" y2="${py(v)}" stroke="var(--bd)"/><text x="44" y="${py(v)+4}" text-anchor="end" font-size="11" fill="var(--tx2)">${v*100}%</text>`);
 ls.forEach((l,i)=>s+=`<text x="${px(i)}" y="${h-10}" text-anchor="middle" font-size="11" fill="var(--tx2)">${l>=1000?l/1000+'k':l}</text>`);
 Object.entries(sk).forEach(([n,v],j)=>{const pts=ls.map((l,i)=>v.curva[l]!=null?`${px(i)},${py(v.curva[l])}`:null).filter(Boolean).join(' ');s+=`<polyline points="${pts}" fill="none" stroke="${cols[j%4]}" stroke-width="2"/><text x="${w-28}" y="${18+j*14}" text-anchor="end" font-size="11" fill="${cols[j%4]}">${n}</text>`});
 return s+'</svg><div class="mut">acurácia × tamanho do contexto (tokens estimados)</div>'}
function show(i){W.forEach(w=>w.classList.remove('on'));W[i].classList.add('on');svg.insertBefore(W[i],W[W.length-1].nextSibling);
 const m=mods[i],M=P.modulos[m];c1.textContent=NOMES[m]||m;c2.textContent=`nota ${M.nota}`;
 const tag=M.sinal=='▲'?'<span class="tag up">▲ acima da média do modelo</span>':M.sinal=='▼'?'<span class="tag down">▼ abaixo da média do modelo</span>':'';
 const mem=m==='memoria';let h=`<div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;align-items:baseline"><h2>${NOMES[m]||m}</h2><div>${tag} <b style="font-size:20px;font-weight:500">${M.nota}</b>${P.referencia&&P.referencia.notas[m]!=null?` <span class="mut">ref. ${P.referencia.notas[m]}</span>`:''}</div></div><div class="mut">${M.metrica}${mem&&M.comprimento_efetivo?` · comprimento efetivo: ${M.comprimento_efetivo} tokens`:''}</div>`;
 h+=`<table style="margin-top:8px"><tr><th>Habilidade</th><th>Itens</th><th>Acurácia [IC95]</th><th>Acaso</th><th>${mem?'Efetivo':'Nível'}</th><th>Por nível 1–5</th></tr>`;
 Object.entries(M.habilidades).forEach(([n,s])=>{const inf=INFO[m+'.'+n]||['','',null];h+=`<tr><td>${n}<div class="mut" style="font-size:12px">${inf[0]}${inf[1]?' · '+inf[1]:''}</div></td><td>${s.n_itens}</td><td>${Math.round(s.acc*100)}% <span class="mut">[${Math.round(s.ic95[0]*100)}–${Math.round(s.ic95[1]*100)}]</span></td><td class="mut">${inf[2]==null?'—':Math.round(inf[2]*100)+'%'}</td><td>${mem?(s.comprimento_efetivo??'<1º tamanho'):(s.nivel>=6?'≥5':s.nivel)}</td><td>${bars(s.por_nivel)}</td></tr>`});
 h+='</table>';if(mem)h+=curve(M.habilidades);document.getElementById('det').innerHTML=h}
show(0);
const V=Object.entries(P.validacao_humana);
document.getElementById('val').innerHTML=V.length?'<b style="font-weight:500;color:var(--tx)">Validação humana</b><br>'+V.map(([g,v])=>`${g}: ${v.n} respostas · concordância ${Math.round(v.concordancia*100)}% · kappa ${v.kappa}`).join('<br>'):'Sem validação humana ainda: preencha a coluna validacao_humana (1/0) em validacao.csv e rode <code>polyprobe report</code> de novo.';
</script></body></html>"""


def report(cfg: Config) -> None:
    profile = score(cfg)
    if not profile:
        return
    html = HTML.replace("__DATA__", json.dumps(profile, ensure_ascii=False)).replace(
        "__NOMES__", json.dumps(NOMES, ensure_ascii=False)).replace("__INFO__", json.dumps(INFO, ensure_ascii=False))
    path = cfg.out / "perfil.html"
    path.write_text(html, "utf-8")
    log.info(f"relatório: {path}")
