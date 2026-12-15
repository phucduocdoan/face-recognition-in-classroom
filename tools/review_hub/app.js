const $=s=>document.querySelector(s);
const el=(t,a={},...k)=>{const e=document.createElement(t);for(const[x,v]of Object.entries(a)){if(x==='class')e.className=v;else if(x==='html')e.innerHTML=v;else if(x.startsWith('on'))e[x]=v;else e.setAttribute(x,v)}k.flat().forEach(c=>e.append(c));return e};
const api=async(url,opt)=>{const r=await fetch(url,opt);const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j};
const send=(url,method,body)=>api(url,{method,headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
const img=p=>'/img/'+p.split('/').map(encodeURIComponent).join('/');
function flash(t,bad){const s=$('#saved');s.textContent=bad?t:'✓ '+t+' lúc '+new Date().toLocaleTimeString('vi-VN');s.className=bad?'bad':'';if(bad)s.textContent='⚠ '+t}
function zoom(src){$('#zoomimg').src=src;$('#zoom').hidden=false}
$('#zoom').onclick=()=>$('#zoom').hidden=true;

/* tabs */
function tab(n){for(const[k,p]of[['Q','paneQ'],['L','paneL'],['D','paneD']]){$('#'+p).hidden=k!==n;$('#tab'+k).classList.toggle('on',k===n)}
  location.hash=n==='Q'?'':n==='L'?'#label':'#det';if(n==='L')loadLabel();if(n==='D')detOpen()}
$('#tabQ').onclick=()=>tab('Q');$('#tabL').onclick=()=>tab('L');$('#tabD').onclick=()=>tab('D');
const labelOn=()=>!$('#paneL').hidden;

/* questions */
let QS=[],ANS={};
async function loadQ(){
  [QS,ANS]=await Promise.all([api('/api/questions'),api('/api/answers')]);renderQ();
}
function renderQ(){
  const box=$('#qlist');box.innerHTML='';
  const only=$('#onlyOpen').checked;let last=null,n=0;
  for(const q of QS){
    const a=ANS[q.id]||{};if(a.answer)n++;
    if(only&&a.answer)continue;
    if(q.group!==last){box.append(el('h3',{class:'grp'},q.group||'Câu hỏi'));last=q.group}
    const card=el('div',{class:'card'+(a.answer?' answered':''),id:'q-'+q.id});
    card.append(el('h4',{},q.text));
    const imgs=el('div',{class:'imgs'});
    for(const i of q.images||[]){const im=el('img',{src:img(i.src),loading:'lazy',alt:i.caption||''});im.onclick=()=>zoom(im.src);
      imgs.append(el('figure',{},im,i.caption?el('figcaption',{},i.caption):''))}
    card.append(imgs);
    const opts=el('div',{class:'opts'});
    for(const o of q.options){
      const r=el('input',{type:'radio',name:'r-'+q.id,value:o.value});r.checked=a.answer===o.value;
      r.onchange=()=>{ANS[q.id]={...(ANS[q.id]||{}),answer:o.value};card.classList.add('answered');saveA(q.id);count()};
      opts.append(el('label',{},r,o.label));
    }
    card.append(opts);
    const note=el('textarea',{class:'note',rows:1,placeholder:'Ghi chú (không bắt buộc)'});note.value=a.note||'';
    let t;note.oninput=()=>{ANS[q.id]={...(ANS[q.id]||{}),note:note.value};clearTimeout(t);t=setTimeout(()=>saveA(q.id),500)};
    note.onblur=()=>saveA(q.id);
    card.append(note);box.append(card);
  }
  $('#qcount').textContent='Đã trả lời '+n+'/'+QS.length;
  if(!QS.length)box.append(el('div',{class:'empty'},'Chưa có câu hỏi. Chạy scripts/make_review_questions.py.'));
}
function count(){$('#qcount').textContent='Đã trả lời '+QS.filter(q=>(ANS[q.id]||{}).answer).length+'/'+QS.length}
async function saveA(id){
  const a=ANS[id]||{};
  try{await send('/api/answer','PUT',{id,answer:a.answer||'',note:a.note||''});flash('Đã lưu')}
  catch(e){flash('LỖI, chưa lưu: '+e.message,true)}
}
$('#onlyOpen').onchange=renderQ;

/* labelling */
let V=null,MIX=false,SEL=new Set();
const tkey=t=>t.log_dir+'|'+t.camera+'|'+t.track_id;
async function loadLabel(cluster){
  const cl=await api('/api/label/classes');const s=$('#cls');
  if(!s.options.length){cl.forEach(c=>s.append(el('option',{value:c},c)));s.onchange=()=>loadLabel()}
  if(!cl.length){$('#lbody').innerHTML='';$('#lbody').append(el('div',{class:'empty'},'Chưa có lớp nào để gán nhãn.'));return}
  V=await api('/api/label/next?cls='+s.value+(cluster?'&cluster='+cluster:''));
  MIX=false;SEL.clear();renderL();
  try{if(localStorage.getItem('lhelp'))$('#lhelp').open=false}catch(_){}
}
function renderL(){
  const b=$('#lbody');b.innerHTML='';
  $('#progtxt').textContent='Đã xong '+V.done+'/'+V.total+' nhóm, còn '+V.left+' nhóm (đã gán '+V.tracks_done+'/'+V.tracks_total+' lượt)';
  $('#progfill').style.width=(V.total?100*V.done/V.total:0)+'%';
  $('#lbtns').hidden=MIX||!V.cluster;$('#mixbar').hidden=!MIX;
  if(!V.cluster){b.append(el('div',{class:'empty'},'Đã xong tất cả các nhóm của lớp này. Cảm ơn bạn!'));return}
  const ts=V.cluster.tracks,n=ts.length,sz=n<=12?190:n<=30?150:130;
  b.style.setProperty('--sz',sz+'px');
  const nses=new Set(ts.map(t=>t.log_dir)).size;
  b.append(el('div',{class:'ask'},
    el('div',{class:'step'},'Nhóm '+(V.done+1)+' trên '+V.total+' ('+n+' lượt xuất hiện, '+nses+' buổi học)'),
    el('div',{class:'q'},MIX?'Bấm vào các ô KHÔNG phải cùng người với đa số, rồi bấm "Tách các ô đã chọn ra".'
      :'Các khuôn mặt dưới đây có phải CÙNG MỘT NGƯỜI không?'),
    el('div',{class:'sub'},MIX?'':'Nếu đúng: bấm "Cùng một người" bên dưới. Nếu có lẫn người khác: bấm "Có lẫn người khác". Bấm vào ảnh để phóng to.')));
  const by={};ts.forEach(t=>(by[t.log_dir]=by[t.log_dir]||[]).push(t));
  for(const[ses,list]of Object.entries(by)){
    b.append(el('div',{class:'ses'},'Buổi '+ses+' ('+list.length+' lượt)'));
    const w=el('div',{class:'trs'});
    for(const t of list){
      const d=el('div',{class:'tr'+(MIX?' mix':'')+(SEL.has(tkey(t))?' sel':'')},
        el('div',{class:'crops'},t.crops.map(c=>{const i=el('img',{src:img(c),loading:'lazy'});if(!MIX)i.onclick=()=>zoom(i.src);return i})),
        el('small',{},t.camera.split('__')[0]+' · lượt '+t.track_id+' · '+t.n_faces+' ảnh'));
      d.onclick=()=>{if(!MIX)return;const k=tkey(t);SEL.has(k)?SEL.delete(k):SEL.add(k);d.classList.toggle('sel');$('#mixtxt').textContent=mixTxt()};
      w.append(d);
    }
    b.append(w);
  }
  if(MIX)$('#mixtxt').textContent=mixTxt();
}
const mixTxt=()=>'Đã chọn '+SEL.size+' ô để tách ra';
async function doAct(action,extra={}){
  try{
    const r=await send('/api/label/act','POST',{cls:$('#cls').value,action,cluster:V.cluster.id,...extra});
    flash('Đã lưu'+(r.identity?' ('+r.identity+')':''));try{localStorage.setItem('lhelp','1')}catch(_){}
    await loadLabel(action==='split'?V.cluster.id:null);
  }catch(e){flash('LỖI, chưa lưu: '+e.message,true)}
}
async function doBack(){
  try{const r=await send('/api/label/back','POST',{cls:$('#cls').value});
    if(!r.cluster){flash('Không còn gì để hoàn tác',true);return}
    flash('Đã hoàn tác');await loadLabel(r.cluster)}catch(e){flash('LỖI: '+e.message,true)}
}
function openPick(){
  const g=$('#pickgrid');g.innerHTML='';
  if(!V.ids.length)g.append(el('p',{},'Chưa có ai được gán. Hãy đóng cửa sổ này và bấm "Cùng một người, người mới".'));
  for(const p of V.ids){const d=el('div',{class:'pk'},el('img',{src:img(p.crop)}),el('b',{},p.id),el('small',{},' ('+p.tracks+' lượt)'));
    d.onclick=()=>{closePick();doAct('same',{identity:p.id})};g.append(d)}
  $('#pick').hidden=false;
}
function closePick(){$('#pick').hidden=true}
$('#pickclose').onclick=closePick;
function startMix(){MIX=true;SEL.clear();renderL()}
function mixGo(){
  if(!SEL.size){flash('Hãy chọn ít nhất 1 ô để tách',true);return}
  doAct('split',{tracks:[...SEL].map(k=>k.split('|'))});
}
$('#mixgo').onclick=mixGo;$('#mixcancel').onclick=()=>{MIX=false;SEL.clear();renderL()};
document.querySelectorAll('#lbtns button').forEach(b=>b.onclick=()=>press(b.dataset.a));
function press(a){
  if(!V||!V.cluster&&a!=='back')return;
  if(a==='new')doAct('new');else if(a==='same')openPick();else if(a==='mix')startMix();
  else if(a==='notstudent'||a==='skip')doAct(a);else if(a==='back')doBack();
}
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'){if(!$('#zoom').hidden)$('#zoom').hidden=true;else if(!$('#pick').hidden)closePick();else if(MIX){MIX=false;SEL.clear();renderL()}return}
  if(!labelOn()||e.ctrlKey||e.metaKey||e.altKey||/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)||!$('#pick').hidden)return;
  const k=e.key.toLowerCase();
  if(MIX){if(e.key==='Enter')mixGo();return}
  const m={n:'new',s:'same',m:'mix',g:'notstudent',b:'skip',z:'back',backspace:'back'}[k];
  if(m){e.preventDefault();press(m)}
});
if(location.hash==='#label')tab('L');else if(location.hash==='#det')addEventListener('load',()=>tab('D'));
loadQ().catch(e=>flash('LỖI: '+e.message,true));
