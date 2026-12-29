const $=s=>document.querySelector(s);
const el=(t,a={},...k)=>{const e=document.createElement(t);for(const[x,v]of Object.entries(a)){if(x==='class')e.className=v;else if(x==='html')e.innerHTML=v;else if(x.startsWith('on'))e[x]=v;else e.setAttribute(x,v)}k.flat().forEach(c=>e.append(c));return e};
const api=async(url,opt)=>{const r=await fetch(url,opt);const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j};
const send=(url,method,body)=>api(url,{method,headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
const img=p=>'/img/'+p.split('/').map(encodeURIComponent).join('/');
function flash(t,bad){const s=$('#saved');s.textContent=bad?t:'✓ '+t+' lúc '+new Date().toLocaleTimeString('vi-VN');s.className=bad?'bad':'';if(bad)s.textContent='⚠ '+t}
function zoom(src){$('#zoomimg').src=src;$('#zoom').hidden=false}
$('#zoom').onclick=()=>$('#zoom').hidden=true;

/* tabs */
function tab(n){for(const[k,p]of[['Q','paneQ'],['L','paneL'],['D','paneD'],['C','paneC']]){$('#'+p).hidden=k!==n;$('#tab'+k).classList.toggle('on',k===n)}
  location.hash={Q:'',L:'#label',D:'#det',C:'#lop'}[n];if(n==='L')loadLabel().then(refreshSub);if(n==='D')detOpen();if(n==='C')loadClasses()}
$('#tabQ').onclick=()=>tab('Q');$('#tabL').onclick=()=>tab('L');$('#tabD').onclick=()=>tab('D');$('#tabC').onclick=()=>tab('C');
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
let TOOLS=false,FLS={};
let AUTO=null,NOAUTO=false,BUSY=false,MSKIP=[],MQ=null,PSKIP=[],PUNDO=0;
let V=null,MIX=false,SEL=new Set(),SKIP=[],HIST=[],FWD=[],CUR=null,SUB='flow',AID=null;
const TOD={morning:'sáng',afternoon:'chiều',evening:'tối',night:'tối'};
function sesInfo(ld){const m=/^(\d{4})-(\d{2})-(\d{2})(?:_(.*))?$/.exec(ld);
  if(!m)return{key:ld,label:ld};const t=m[4]||'';
  return{key:m[1]+m[2]+m[3]+String(['morning','afternoon','evening','night'].indexOf(t)).padStart(2,'0'),label:m[3]+'/'+m[2]+(TOD[t]?' '+TOD[t]:t?' '+t:'')}}
const tkey=t=>t.log_dir+'|'+t.camera+'|'+t.track_id;
/* one undo stack per class on the server: each view names the kinds of step it may undo */
const UNDO={flow:['new','same','split','notstudent','skip','unlabel'],done:['person_unlabel','person_merge','person_unsure'],
  merge:['group','pair_yes','pair_no','pair_unsure'],prop:['proposal'],link:['link','link_none','link_unsure','link_later']};
const sendBack=(view,cls)=>send('/api/label/back','POST',{cls,expect:UNDO[view]});
async function loadLabel(cluster,nav){
  const cl=await api('/api/label/classes');const s=$('#cls');
  if(!s.options.length){cl.forEach(c=>s.append(el('option',{value:c},c)));s.onchange=()=>{SKIP=[];MSKIP=[];PSKIP=[];PUNDO=0;KUNDO=0;KQ=null;HIST=[];FWD=[];CUR=null;AID=null;AUTO=null;loadLabel().then(refreshSub)}}
  if(!cl.length){$('#lbody').innerHTML='';$('#lbody').append(el('div',{class:'empty'},'Chưa có lớp nào để gán nhãn.'));return}
  V=await api('/api/label/next?cls='+s.value+(cluster?'&cluster='+cluster:'')+(SKIP.length?'&skip='+SKIP.join(','):''));
  const nid=V.cluster?V.cluster.id:null;
  if(CUR&&nid!==CUR){
    if(nav==='prev')FWD.push(CUR);
    else{if(HIST[HIST.length-1]!==CUR)HIST.push(CUR);if(nav!=='next')FWD=[]}
  }
  CUR=nid;
  MIX=false;SEL.clear();renderL();
  try{if(localStorage.getItem('lhelp'))$('#lhelp').open=false}catch(_){}
  if(!NOAUTO&&!BUSY&&!MIX&&V.cluster&&!V.cluster.done&&flowState().ph==='auto')await autoNew();
}
/* Similarity word for a suggestion (cosine of the cluster's mean ArcFace embedding to the ID's mean).
   Cut points 0.75 / 0.55 from X, Y, Z clusters (analysis.track_cluster, 143/201/136 clusters, clusters of >= 6 tracks):
   - same person, two halves of one cluster split across sessions: median 0.84-0.90, 25th percentile 0.77-0.81, 5th 0.63-0.65;
   - different clusters (mostly different people): median 0.20-0.25, 95th 0.42-0.49, 99th 0.54-0.59.
   So >= 0.75 is above almost every different-person pair and inside the same-person bulk ("rất giống"); 0.55-0.75 overlaps
   both (a weak match, look closely: "hơi giống"); < 0.55 is where different people live ("ít giống").
   The nearest other cluster of a cluster is often the same person split in two, so these are not error rates. */
const simWord=s=>s>=0.75?['rất giống','hi']:s>=0.55?['hơi giống','mid']:['ít giống','lo'];
/* Similarity word cut points: see simWord above. */
const STX={unsure:'Không chắc',not_student:'Không phải sinh viên'};
function renderL(){
  const b=$('#lbody');b.innerHTML='';
  $('#progtxt').textContent='Đã xong '+V.done+'/'+V.total+' nhóm, còn '+V.left+' nhóm (đã gán '+V.tracks_done+'/'+V.tracks_total+' lượt)';
  $('#progfill').style.width=(V.total?100*V.done/V.total:0)+'%';
  if(V.small)$('#progtxt').textContent+=', bỏ qua '+V.small+' nhóm nhỏ dưới 3 lượt';
  const has=!!V.cluster,RES=has&&!MIX&&V.cluster.done;
  $('#navpos').textContent=has?'Nhóm '+V.pos+' / '+V.order.length:'Đã hết nhóm cần hỏi ('+V.order.length+' nhóm)';
  $('#navprev').disabled=!(HIST.length||(has?V.pos>1:V.order.length));
  $('#navnext').disabled=!has||!(FWD.length||V.queue.some(c=>c!==CUR));
  $('#lbtns').hidden=MIX||!has;$('#mixbar').hidden=!MIX;
  document.querySelectorAll('#lbtns [data-a="later"],#toolsbtn').forEach(x=>x.hidden=RES);
  $('#tools').hidden=RES||!TOOLS;
  if(!has){$('#flowbtns').innerHTML='';b.append(el('div',{class:'empty'},'Đã xong tất cả các nhóm cần hỏi của lớp này.'+(V.small?' ('+V.small+' nhóm nhỏ dưới 3 lượt không hỏi.)':'')+' Cảm ơn bạn!'));return}
  const ts=V.cluster.tracks,n=ts.length,sz=n<=12?190:n<=30?150:130;
  b.style.setProperty('--sz',sz+'px');
  const nses=new Set(ts.map(t=>t.log_dir)).size;
  const rows=rowsOf(),st=MIX||RES?null:flowState(rows),f=st?fl(rows):null;
  const lit=!!st;
  const ids=[...new Set(ts.map(t=>t.identity).filter(Boolean))],sts=[...new Set(ts.filter(t=>!t.identity&&t.status).map(t=>STX[t.status]||t.status))];
  const Q={ref:['Các ảnh ở hàng này là cùng một người?','Đây là hàng mốc (buổi sớm nhất). Bấm Có nếu các ảnh trong hàng là một người.'],
    row:['Hàng này có phải CÙNG NGƯỜI với hàng mốc?','Hàng '+(st&&st.idx)+'/'+(rows.length-1)+' so với hàng mốc. Bấm vào ảnh để phóng to.'],
    auto:['Đang gán người mới…','']};
  const head=MIX?['Bấm vào các ô KHÔNG phải cùng người với đa số, rồi bấm "Tách các ô đã chọn ra".','']:
    RES?['Đã gán: '+(ids.concat(sts).join(', ')||'?'),'Nhóm này đã có nhãn. Bấm "Gán lại" để hỏi lại từ đầu (hoàn tác được bằng Z).']:Q[st.ph];
  b.append(el('div',{class:'ask'+(RES?' res':'')},
    el('div',{class:'step'},n+' lượt xuất hiện, '+nses+' buổi học'),
    el('div',{class:'q'},head[0]),el('div',{class:'sub'},head[1])));
  if(RES){const bx=$('#flowbtns');bx.innerHTML='';const g=el('button',{class:'big'},'Gán lại ',el('kbd',{},'R'));g.onclick=()=>{g.blur();regive()};bx.append(g)}
  else if(!MIX)flowButtons(st);
  for(const{ses,info,list}of rows){
    const isRef=!!st&&ses===rows[0].ses,isCur=!!st&&st.cur&&ses===st.cur.ses;
    const row=el('div',{class:'srow'+((isRef||isCur)&&lit?' hl':'')+(lit&&!isRef&&!isCur?' dim':'')});
    const hd=el('div',{class:'shead'},el('b',{},info.label),el('small',{},list.length+' lượt'));
    if(isRef)hd.append(el('span',{class:'tag'},'hàng mốc'));
    else if(f&&f.ok.includes(ses))hd.append(el('span',{class:'tag'},'✓ cùng người'));
    if(!MIX&&!RES&&TOOLS){const sb=el('button',{class:'amber splitses'},'Tách buổi này ra');
      if(rows.length<2){sb.disabled=true;sb.title='Nhóm chỉ có một buổi'}
      sb.onclick=()=>splitSession(ses);hd.append(sb)}
    row.append(hd);
    const w=el('div',{class:'trs'});
    const hide=isRef&&st&&st.ph==='row'&&list.length>5;  // keep the asked row on screen: show only the 5 biggest reference tracks
    for(const t of hide?list.slice(0,5):list){
      const d=el('div',{class:'tr'+(MIX?' mix':'')+(SEL.has(tkey(t))?' sel':'')},
        el('div',{class:'crops'},t.crops.map(c=>{const i=el('img',{src:img(c),loading:'lazy'});if(!MIX)i.onclick=()=>zoom(i.src);return i})),
        el('small',{},t.camera.split('__')[0]+' · lượt '+t.track_id+' · '+t.n_faces+' ảnh'+(RES?' · '+(t.identity||STX[t.status]||''):'')));
      d.onclick=()=>{if(!MIX)return;const k=tkey(t);SEL.has(k)?SEL.delete(k):SEL.add(k);d.classList.toggle('sel');$('#mixtxt').textContent=mixTxt()};
      w.append(d);
    }
    if(hide)w.append(el('small',{class:'tag'},'… và '+(list.length-5)+' lượt khác của hàng mốc'));
    row.append(w);b.append(row);
  }
  if(MIX)$('#mixtxt').textContent=mixTxt();
}
/* yes/no flow. State per cluster (FLS, key class|cluster), kept only in this page: refOk = the reference row is one
   person, ok = rows confirmed as the same person, steps = answers given (for Z). When the reference row and every
   later row are answered, the rest of the cluster becomes a NEW identity at once (autoNew, the "new" action) and the
   page goes to the next cluster; a cluster with one session is assigned right after the reference row. AUTO keeps the
   flow state of that auto-assignment: Z undoes the assignment and the last row question (a "Có" or a split) is asked
   again. A fully labelled cluster has no flow: it shows its result view ("Gán lại" clears its labels on the server,
   then the flow starts fresh). "Có" is only remembered in this page; "Không" / "Không rõ" on a row are saved at once
   as split (+ skip) actions. */
function rowsOf(){const by={};V.cluster.tracks.forEach(t=>(by[t.log_dir]=by[t.log_dir]||[]).push(t));
  return Object.entries(by).map(([ses,list])=>({ses,info:sesInfo(ses),list:list.slice().sort((a,b)=>b.n_faces-a.n_faces)}))
    .sort((a,b)=>a.info.key<b.info.key?-1:a.info.key>b.info.key?1:0)}
function fl(rows=rowsOf()){const k=$('#cls').value+'|'+V.cluster.id;let f=FLS[k];
  if(f&&f.ref!==rows[0].ses)f=null;  // the reference row changed (a session was split off, or an undo): start again
  if(!f)f=FLS[k]={ref:rows[0].ses,refOk:false,ok:[],steps:[]};
  f.ok=f.ok.filter(s=>s!==f.ref&&rows.some(r=>r.ses===s));
  return f}
function flowState(rows=rowsOf()){const f=fl(rows);
  if(!f.refOk)return{ph:'ref',cur:rows[0]};
  const pend=rows.slice(1).filter(r=>!f.ok.includes(r.ses));
  return pend.length?{ph:'row',cur:pend[0],idx:rows.length-pend.length}:{ph:'auto'}}
function flowButtons(st){
  const box=$('#flowbtns');box.innerHTML='';
  const B=(cls,txt,k,fn)=>{const b=el('button',{class:cls},txt+' ',k?el('kbd',{},k):'');b.onclick=()=>{b.blur();fn()};box.append(b)};
  if(st.ph==='auto')return;  // being assigned
  B('yes','Có','Y',yes);if(st.ph==='row')B('no','Không','N',()=>rowOut(false));B('unsure','Không rõ','U',()=>st.ph==='ref'?doAct('skip'):rowOut(true))
}
function yes(){if(BUSY)return;const st=flowState(),f=fl();AUTO=null;
  if(st.ph==='ref'){f.refOk=true;f.steps.push({k:'yes',ref:true})}
  else if(st.ph==='row'){f.ok.push(st.cur.ses);f.steps.push({k:'yes',ses:st.cur.ses})}
  else return;
  if(flowState().ph==='auto')autoNew();else{flash('Đã ghi nhận');renderL()}}
/* every row answered: the rest of the cluster is a new person (existing "new" action), then the next cluster */
async function autoNew(){
  if(BUSY||NOAUTO||!V.cluster||V.cluster.done)return;BUSY=true;
  try{const cls=$('#cls').value,cid=V.cluster.id,snap=JSON.parse(JSON.stringify(fl()));
    if(await doAct('new'))AUTO={cls,cid,key:cls+'|'+cid,f:snap}}
  finally{BUSY=false}}
async function rowOut(unsure){
  const st=flowState();if(st.ph!=='row'||BUSY)return;AUTO=null;
  const f=fl(),cid=V.cluster.id,cls=$('#cls').value;
  try{
    const r=await send('/api/label/act','POST',{cls,action:'split',cluster:cid,tracks:st.cur.list.map(t=>[t.log_dir,t.camera,String(t.track_id)])});
    let n=1;
    if(unsure){await send('/api/label/act','POST',{cls,action:'skip',cluster:r.new_cluster});n=2}
    f.steps.push({k:'srv',n,nc:r.new_cluster});flash(unsure?'Đã tách hàng này và đánh dấu không chắc':'Đã tách hàng này ra nhóm mới');
    await loadLabel(cid);
  }catch(e){flash('LỖI, chưa lưu: '+e.message,true)}
}
async function undoStep(){
  if(AUTO&&AUTO.cls===$('#cls').value)return undoAuto();
  if(!V.cluster||V.cluster.done){doBack();return}
  const f=fl(),s=f.steps.pop();
  if(!s){doBack();return}
  if(s.k==='yes'){if(s.ref)f.refOk=false;else f.ok=f.ok.filter(x=>x!==s.ses);flash('Đã hoàn tác');renderL();return}
  try{let c;for(let i=0;i<s.n;i++)c=(await sendBack('flow',$('#cls').value)).cluster;
    delete FLS[$('#cls').value+'|'+s.nc];flash('Đã hoàn tác');await loadLabel(c)}catch(e){flash('LỖI: '+e.message,true)}
}
/* Z right after the auto-assignment: undo the "new" action, put the flow state back, then undo its last answer
   (a "Có": asked again; a "Không"/"Không rõ": the split is undone too), so the last row question is shown again. */
async function undoAuto(){
  const a=AUTO;AUTO=null;
  try{const r=await sendBack('flow',a.cls);
    if(!r.cluster){flash('Không còn gì để hoàn tác',true);return}
    if(r.action!=='new'||r.cluster!==a.cid){flash('Đã hoàn tác');await loadLabel(r.cluster);return}
    FLS[a.key]=a.f;NOAUTO=true;
    try{await loadLabel(a.cid);await undoStep()}finally{NOAUTO=false}
  }catch(e){flash('LỖI: '+e.message,true)}
}
function splitSession(ses){
  const tr=V.cluster.tracks.filter(t=>t.log_dir===ses);
  if(!tr.length||tr.length>=V.cluster.tracks.length)return;
  doAct('split',{tracks:tr.map(t=>[t.log_dir,t.camera,String(t.track_id)])});
}
function later(){if(!V.cluster)return;SKIP.push(V.cluster.id);flash('Để sau, chưa lưu gì');loadLabel()}
/* navigation: HIST = clusters seen before, FWD = clusters left with "Nhóm trước" (back/forward like a browser);
   beyond HIST "trước" walks the ordered list of all clusters (V.order, biggest first), "sau" goes to the next one
   of the queue (V.queue) in that order. */
function prevCluster(){let id;while((id=HIST.pop())&&id===CUR);
  if(!id&&V)id=V.cluster?(V.pos>1?V.order[V.pos-2]:null):V.order[V.order.length-1];
  if(!id){flash('Chưa có nhóm trước đó',true);return}loadLabel(id,'prev')}
function nextCluster(){if(!V||!V.cluster)return;let id;while((id=FWD.pop())&&id===CUR);
  if(!id){const q=V.queue.filter(c=>c!==CUR);id=q.find(c=>V.order.indexOf(c)>=V.pos)||q[0]}
  if(!id){flash('Không còn nhóm nào khác',true);return}loadLabel(id,'next')}
async function regive(){
  if(!V.cluster)return;AUTO=null;const cls=$('#cls').value,cid=V.cluster.id;
  try{await send('/api/label/act','POST',{cls,action:'unlabel',cluster:cid});delete FLS[cls+'|'+cid];
    flash('Đã bỏ nhãn nhóm này, hỏi lại từ đầu (Z để hoàn tác)');await loadLabel(cid)}catch(e){flash('LỖI, chưa lưu: '+e.message,true)}
}
const mixTxt=()=>'Đã chọn '+SEL.size+' ô để tách ra';
async function doAct(action,extra={}){
  AUTO=null;
  try{
    const cls=$('#cls').value,cid=V.cluster.id;
    const r=await send('/api/label/act','POST',{cls,action,cluster:cid,...extra});
    if(action!=='split')delete FLS[cls+'|'+cid];
    flash('Đã lưu'+(r.identity?' ('+r.identity+')':''));try{localStorage.setItem('lhelp','1')}catch(_){}
    await loadLabel(action==='split'?cid:null);return true
  }catch(e){flash('LỖI, chưa lưu: '+e.message,true);return false}
}
async function doBack(){
  try{const r=await sendBack('flow',$('#cls').value);
    if(!r.cluster){flash('Không còn gì để hoàn tác',true);return}
    flash('Đã hoàn tác');await loadLabel(r.cluster)}catch(e){flash('LỖI: '+e.message,true)}
}
/* ID picker (flow "Giống người đã gán…" and the merge in "Đã gán"): list sorted by similarity when the server could
   rank it (score), the 8 closest first, "Xem thêm" for the rest (still sorted). cb(id) runs on a click. */
const PICK_N=8;
function openPick(cb,ids){
  cb=cb||(id=>doAct('same',{identity:id}));ids=ids||V.ids;
  const g=$('#pickgrid');g.innerHTML='';
  if(!ids.length)g.append(el('p',{},'Chưa có ai khác được gán. Hãy đóng cửa sổ này và chọn "Người mới".'));
  const card=p=>{const d=el('div',{class:'pk'},el('img',{src:img(p.crop),loading:'lazy'}),el('b',{},p.id),el('small',{},' ('+p.tracks+' lượt)'));
    if(p.score!=null){const[w,c]=simWord(p.score);d.append(el('div',{},el('span',{class:'sw '+c,title:'độ giống '+p.score.toFixed(2)},w)))}
    d.onclick=()=>{closePick();cb(p.id)};return d};
  ids.slice(0,PICK_N).forEach(p=>g.append(card(p)));
  const rest=ids.slice(PICK_N);
  if(rest.length){const more=el('button',{class:'ghost more'},'Xem thêm ('+rest.length+')');
    more.onclick=()=>{more.remove();rest.forEach(p=>g.append(card(p)))};g.append(more)}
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
document.querySelectorAll('#lbtns button[data-a]').forEach(b=>b.onclick=()=>press(b.dataset.a));
$('#toolsbtn').onclick=()=>{TOOLS=!TOOLS;$('#tools').hidden=!TOOLS;if(V&&V.cluster)renderL()};
function press(a){
  if(!V||!V.cluster&&a!=='back'&&a!=='prev')return;
  if(V.cluster&&V.cluster.done&&!['back','prev','regive'].includes(a))return;  // a labelled cluster only shows its result
  if(a==='regive')regive();else if(a==='new')doAct('new');else if(a==='same')openPick();else if(a==='mix')startMix();
  else if(a==='notstudent'||a==='skip')doAct(a);else if(a==='back')undoStep();
  else if(a==='later')later();else if(a==='prev')prevCluster();
}
/* "Đã gán": review what was labelled. List of IDs and of unsure / not-student clusters; one ID shows its tracks, one
   row per session, with: remove a track / a whole session from the ID (back to unlabelled, asked again), merge into
   another ID (picker), mark unsure. Every change is one undo step (Z). */
function sub(n){SUB=n;$('#lflow').hidden=n!=='flow';$('#lassigned').hidden=n!=='done';$('#lmerge').hidden=n!=='merge';$('#lprop').hidden=n!=='prop';$('#llink').hidden=n!=='link';
  const full=n==='merge'||n==='prop'||n==='link';$('#prog').hidden=$('#progtxt').hidden=full;if(full)$('#lhelp').open=false;
  for(const[k,id]of[['flow','#subFlow'],['done','#subDone'],['merge','#subMerge'],['prop','#subProp'],['link','#subLink']])$(id).classList.toggle('on',n===k);
  if(n==='done')showAssigned(AID);else if(n==='merge')showMerge();else if(n==='prop')showProp();else if(n==='link')showLink();else loadLabel(CUR||undefined)}
const refreshSub=()=>{if(SUB==='done')showAssigned(AID);else if(SUB==='merge')showMerge();else if(SUB==='prop')showProp();else if(SUB==='link')showLink()};
const sesList=l=>l.map(sesInfo).sort((a,b)=>a.key<b.key?-1:1).map(x=>x.label).join(', ');
async function showAssigned(id){
  const cls=$('#cls').value,box=$('#lassigned');if(!cls)return;
  try{
    if(id){const P=await api('/api/label/person?cls='+cls+'&id='+encodeURIComponent(id));
      if(P.tracks.length){AID=id;renderPerson(P);return}}
    AID=null;renderAssigned(await api('/api/label/assigned?cls='+cls));
  }catch(e){flash('LỖI: '+e.message,true)}
}
function undoBtn(){const b=el('button',{class:'ghost'},'Hoàn tác ',el('kbd',{},'Z'));b.onclick=undoAssigned;return b}
async function undoAssigned(){
  try{const r=await sendBack('done',$('#cls').value);
    if(!r.cluster){flash('Không còn gì để hoàn tác',true);return}
    flash('Đã hoàn tác');await showAssigned(AID)}catch(e){flash('LỖI: '+e.message,true)}
}
function renderAssigned(A){
  const box=$('#lassigned');box.innerHTML='';
  box.append(el('div',{class:'bar'},el('b',{},'Đã gán '+A.people.length+' người'),undoBtn(),
    el('span',{class:'hint'},'Bấm vào một mã để xem và sửa các lượt của người đó.')));
  const g=el('div',{class:'pgrid'});
  for(const p of A.people){
    const c=el('div',{class:'pcard'},p.crop?el('img',{src:img(p.crop),loading:'lazy'}):el('div',{class:'noimg'}),
      el('b',{},p.id),el('small',{},p.tracks+' lượt, '+p.sessions.length+' buổi'),el('small',{class:'ses'},sesList(p.sessions)));
    c.onclick=()=>showAssigned(p.id);g.append(c)}
  if(!A.people.length)g.append(el('div',{class:'empty'},'Chưa gán ai.'));
  box.append(g);
  box.append(el('h3',{class:'grp'},'Không chắc / không phải sinh viên ('+A.flagged.length+' nhóm)'));
  const f=el('div',{class:'pgrid'});
  for(const p of A.flagged){
    const c=el('div',{class:'pcard flag'},p.crop?el('img',{src:img(p.crop),loading:'lazy'}):el('div',{class:'noimg'}),
      el('b',{},STX[p.status]||p.status),el('small',{},'nhóm '+p.cluster+', '+p.tracks+' lượt'),el('small',{class:'ses'},sesList(p.sessions)));
    c.onclick=()=>{sub('flow');loadLabel(p.cluster)};f.append(c)}
  box.append(f);
}
function renderPerson(P){
  const box=$('#lassigned');box.innerHTML='';
  const back=el('button',{class:'ghost'},'← Danh sách');back.onclick=()=>showAssigned();
  const mg=el('button',{class:'amber'},'Đổi ID / gộp với ID khác…');mg.onclick=()=>openPick(t=>personOp('merge',{target:t},t),P.ids);
  const un=el('button',{class:'gray'},'Đánh dấu không chắc');un.onclick=()=>personOp('unsure');
  box.append(el('div',{class:'bar'},back,el('b',{class:'pid'},P.id),el('span',{},P.tracks.length+' lượt'),mg,un,undoBtn()));
  box.append(el('p',{class:'hint'},'Bỏ một lượt hoặc cả buổi: lượt đó về chưa gán và được hỏi lại sau. Bấm Z để hoàn tác.'));
  const by={};P.tracks.forEach(t=>(by[t.log_dir]=by[t.log_dir]||[]).push(t));
  const sz=P.tracks.length<=12?150:110;box.style.setProperty('--sz',sz+'px');
  for(const[ses,list]of Object.entries(by).sort((a,b)=>sesInfo(a[0]).key<sesInfo(b[0]).key?-1:1)){
    const row=el('div',{class:'srow'});
    const hd=el('div',{class:'shead'},el('b',{},sesInfo(ses).label),el('small',{},list.length+' lượt'));
    const rb=el('button',{class:'amber splitses'},'Bỏ cả buổi này khỏi '+P.id);rb.onclick=()=>personOp('unlabel',{tracks:list.map(tk4)});hd.append(rb);
    row.append(hd);const w=el('div',{class:'trs'});
    for(const t of list){
      const d=el('div',{class:'tr'},el('div',{class:'crops'},t.crops.map(c=>{const i=el('img',{src:img(c),loading:'lazy'});i.onclick=()=>zoom(i.src);return i})),
        el('small',{},t.camera.split('__')[0]+' · lượt '+t.track_id+' · '+t.n_faces+' ảnh'));
      const x=el('button',{class:'tiny'},'Bỏ lượt này');x.onclick=()=>personOp('unlabel',{tracks:[tk4(t)]});d.append(x);w.append(d)}
    row.append(w);box.append(row);
  }
}
const tk4=t=>[t.log_dir,t.camera,String(t.track_id)];
async function personOp(op,extra={},show){
  AUTO=null;
  try{await send('/api/label/person','POST',{cls:$('#cls').value,op,identity:AID,...extra});
    flash({unlabel:'Đã bỏ khỏi '+AID+' (Z để hoàn tác)',merge:'Đã gộp '+AID+' vào '+extra.target,unsure:'Đã đánh dấu '+AID+' không chắc'}[op]);
    await showAssigned(op==='unlabel'?AID:show)}catch(e){flash('LỖI, chưa lưu: '+e.message,true)}
}
/* "Gộp người": one anchor ID per step with ALL its candidates (server: cosine of the identity means >= 0.55, answered
   pairs left out, same-clip clash candidates last and not selectable). Tick the candidates that are the same person
   as the anchor, Enter = confirm: the ticked IDs are merged into the ID with most tracks (answers "có"), the other
   shown candidates are recorded "không". N = none is the same, U = unsure for all, L = later (nothing saved),
   Z = undo the last whole group confirmed in this page. */
let MUNDO=0,MBUSY=false,MSEL=new Set(),MTHR='0.55';
const mThrQ=()=>'&thr='+MTHR;
async function showMerge(){
  const cls=$('#cls').value;if(!cls)return;
  try{MQ=await api('/api/label/merge_group?cls='+cls+mThrQ()+(MSKIP.length?'&skip='+MSKIP.map(encodeURIComponent).join(','):''));MSEL=new Set();renderMerge()}
  catch(e){flash('LỖI: '+e.message,true)}
}
const mSessions=(sessions,box)=>{
  for(const s of sessions.slice().sort((a,b)=>sesInfo(a.log_dir).key<sesInfo(b.log_dir).key?-1:1))
    box.append(el('div',{class:'crow'},el('div',{class:'mses'},el('b',{},sesInfo(s.log_dir).label),el('small',{},s.tracks+' lượt')),
      el('div',{class:'scr mscr'},s.crops.map(p=>{const m=el('img',{src:img(p),loading:'lazy'});m.onclick=()=>zoom(m.src);return m}))));
  return box};
const mKeep=ids=>{const n=Object.fromEntries([[MQ.group.anchor.id,MQ.group.anchor.tracks],...MQ.group.cands.map(c=>[c.id,c.tracks])]);
  return ids.slice().sort((a,b)=>n[b]-n[a]||(a<b?-1:1))[0]};
const mRel=(x,y)=>(MQ.group.rel.find(r=>(r.a===x&&r.b===y)||(r.a===y&&r.b===x)));
function renderMerge(){
  const box=$('#lmerge'),M=MQ,G=M.group;box.innerHTML='';
  /* progress strip: sticky at the top, always shown (also when the list is finished) */
  const done=!G,turn=MUNDO+(G?1:0);
  const bar=el('div',{class:'bar mtop'},el('b',{id:'mprog'},(done&&M.answered?'Xong: hết cặp ≥ '+MTHR+'. ':'')+'Còn '+M.anchors_left+' người mốc · '+M.pairs_left+' cặp · hiện có '+M.ids_now+' mã'),
    el('span',{class:'mturn'},'Lượt '+turn));
  if(M.skipped)bar.append(el('small',{class:'hint'},M.skipped+' người để sau'));
  const ts=el('select',{id:'mthr',title:'Ngưỡng độ giống để hiện cặp; các câu đã trả lời vẫn giữ'});
  ['0.55','0.50','0.45','0.40'].forEach(v=>ts.append(el('option',{value:v},v)));
  if(![...ts.options].some(o=>o.value===MTHR))ts.append(el('option',{value:MTHR},MTHR));
  ts.value=MTHR;ts.onchange=()=>{MTHR=ts.value;MSKIP=[];ts.blur();showMerge()};
  bar.append(el('label',{class:'mthr'},'Ngưỡng giống ≥ ',ts));
  box.append(bar);
  const btns=el('div',{class:'btns',id:'mbtns'});
  const B=(cls,txt,k,fn,off)=>{const b=el('button',{class:cls},txt+' ',k?el('kbd',{},k):'');b.disabled=!!off;b.onclick=()=>{b.blur();fn()};btns.append(b);return b};
  if(!G){
    box.append(el('div',{class:'empty'},M.answered?'Đã hết cặp cần xem (độ giống từ '+MTHR+' trở lên). Hạ ngưỡng ở ô bên trên nếu muốn xem thêm.':'Chưa có cặp nào để xem: cần ít nhất 2 người đã gán và có vector khuôn mặt (track_emb.npz).'));
  }else{
    box.append(el('div',{class:'ask'},
      el('div',{class:'step'},'Người đang xét: '+G.anchor.id+' · '+G.cands.length+' ứng viên giống từ '+MTHR+' trở lên'),
      el('div',{class:'q'},'Ai trong số này là CÙNG MỘT NGƯỜI với '+G.anchor.id+'?'),
      el('div',{class:'sub'},'Tick những ID cùng một người (phím số 1-9), rồi Enter. Không tick = hai người khác nhau. Bấm vào ảnh để phóng to.')));
    const anc=el('div',{class:'mcol manchor'},el('div',{class:'mhd'},el('b',{class:'pid'},G.anchor.id),el('small',{},G.anchor.tracks+' lượt, '+G.anchor.sessions.length+' buổi'),el('span',{class:'tag'},'người đang xét')));
    box.append(mSessions(G.anchor.sessions,anc));
    const grid=el('div',{class:'mgrid'});
    G.cands.forEach((c,n)=>{
      const [w,cl]=simWord(c.cosine);
      const card=el('div',{class:'mcol mcand'+(c.clash?' clash':''),'data-id':c.id});
      const cb=el('input',{type:'checkbox'});cb.disabled=c.clash;cb.onchange=()=>mToggle(c.id,cb);
      card.append(el('div',{class:'mhd'},c.clash?'':cb,n<9?el('kbd',{class:'num'},String(n+1)):'',el('b',{class:'pid'},c.id),el('small',{},c.tracks+' lượt, '+c.sessions.length+' buổi'),
        el('span',{class:'sw '+cl,title:'độ giống '+c.cosine.toFixed(2)},c.cosine.toFixed(2)+' · '+w)));
      if(c.clash)card.append(el('div',{class:'clashmark'},'Cùng buổi, cùng lúc — không thể là một người'));
      const notes=G.rel.filter(r=>r.a===c.id||r.b===c.id).map(r=>{const o=r.a===c.id?r.b:r.a;
        return r.clash?el('span',{class:'rel bad'},'cùng buổi, cùng lúc với '+o+': không chọn cùng nhau')
          :el('span',{class:'rel'},'cũng giống '+o+' ('+r.cosine.toFixed(2)+')')});
      if(notes.length)card.append(el('div',{class:'rels'},notes));
      mSessions(c.sessions,card);
      card.onclick=e=>{if(e.target.tagName==='IMG'||e.target.tagName==='INPUT'||c.clash)return;mToggle(c.id,cb)};
      grid.append(card)});
    box.append(el('div',{class:'mwrap'},anc,grid));
    box.append(el('div',{id:'msum',class:'hint'}));
    B('yes','Xác nhận','Enter',mergeConfirm);B('no','Không ai trùng','N',()=>mergeConfirm(true));B('unsure','Không rõ cả nhóm','U',mergeUnsure);
    B('gray','Để sau','L',mergeLater);
    syncMerge();
  }
  B('ghost','Hoàn tác','Z',mergeUndo,!MUNDO);
  box.append(btns);
}
function syncMerge(){
  const G=MQ&&MQ.group;if(!G)return;
  document.querySelectorAll('#lmerge .mcand').forEach(card=>{const s=MSEL.has(card.dataset.id);card.classList.toggle('sel',s);const cb=card.querySelector('input');if(cb)cb.checked=s});
  const s=$('#msum'),ids=[...MSEL];
  if(s)s.textContent=ids.length?'Đã chọn '+ids.join(', ')+': gộp cùng '+G.anchor.id+' thành một người, giữ ID '+mKeep([G.anchor.id,...ids])+' (nhiều lượt nhất). Các ứng viên không chọn được ghi là "không".'
    :'Chưa chọn ai. N nếu không ai trùng, Enter chỉ xác nhận khi đã chọn.';
}
function mToggle(id,cb){
  if(MBUSY||SUB!=='merge'||!MQ||!MQ.group)return;
  const c=MQ.group.cands.find(x=>x.id===id);if(!c)return;
  if(c.clash){flash(id+' cùng buổi, cùng lúc với '+MQ.group.anchor.id+': không thể là một người',true);if(cb)cb.checked=false;return}
  if(MSEL.has(id)){MSEL.delete(id)}
  else{
    const bad=[...MSEL].find(o=>{const r=mRel(id,o);return r&&r.clash});
    if(bad){flash(id+' và '+bad+' cùng buổi, cùng lúc: không thể cùng một người, không chọn cả hai được',true);if(cb)cb.checked=false;return}
    MSEL.add(id)}
  syncMerge()}
async function mergePost(body,msg){
  if(!MQ||!MQ.group||MBUSY||SUB!=='merge')return;MBUSY=true;
  try{const r=await send('/api/label/merge_group','POST',{cls:$('#cls').value,anchor:MQ.group.anchor.id,shown:MQ.group.cands.map(c=>c.id),thr:MTHR,...body});MUNDO++;
    flash(msg(r));await showMerge()}
  catch(e){flash('LỖI, chưa lưu: '+e.message,true)}finally{MBUSY=false}
}
function mergeConfirm(none){
  if(!MQ||!MQ.group)return;
  if(!MSEL.size&&none!==true){flash('Chưa chọn ai. Bấm N nếu không ai trùng.',true);return}
  mergePost({same:[...MSEL],mode:'confirm'},r=>r.dropped.length?'Đã gộp '+r.dropped.join(', ')+' vào '+r.keep+'; ghi '+r.yes+' có, '+r.no+' không (Z để hoàn tác)':'Đã ghi '+r.no+' cặp "không" (Z để hoàn tác)')}
const mergeUnsure=()=>mergePost({same:[],mode:'unsure'},r=>'Đã ghi "không rõ" cho '+r.unsure+' cặp (Z để hoàn tác)');
function mergeLater(){const G=MQ&&MQ.group;if(!G)return;MSKIP.push(G.anchor.id);flash('Để sau, chưa lưu gì');showMerge()}
async function mergeUndo(){
  if(!MUNDO||MBUSY){flash('Chỉ hoàn tác được các bước đã làm trong lần mở trang này',true);return}
  MBUSY=true;
  try{const r=await sendBack('merge',$('#cls').value);MUNDO--;
    flash(r.cluster?'Đã hoàn tác cả bước':'Không còn gì để hoàn tác',!r.cluster);await showMerge()}
  catch(e){flash('LỖI: '+e.message,true)}finally{MBUSY=false}
}
/* "Nhóm đề xuất": one proposed group per step (server: average-linkage clustering of the ID embeddings, biggest first).
   Every member is ticked; untick the ones that are another person (digits 1-9 or click), Enter = merge the ticked ones
   into the ID with most tracks, N = no two are the same person, L = later (nothing saved), Z = undo the whole group.
   The proposals are recomputed after every step. */
let PQ=null,PSEL=new Set(),PBUSY=false,PTHR='0.45';
/* IDs with only side views (server: face_pose.csv) are left out of "Nhóm đề xuất" and "Ghép buổi" unless ticked. */
let SHOWPROF=false;
function profToggle(n,reload){
  if(!n)return '';
  const cb=el('input',{type:'checkbox',id:'showprof'});cb.checked=SHOWPROF;cb.onchange=()=>{SHOWPROF=cb.checked;cb.blur();reload()};
  return el('span',{class:'profbar'},el('label',{},cb,' Hiện cả ID chỉ có mặt nghiêng'),
    el('small',{class:'hint'},SHOWPROF?' Đang hiện cả '+n+' ID chỉ có mặt nghiêng':' Đã ẩn '+n+' ID chỉ có mặt nghiêng'));
}
const PTAG={sure:'rất chắc',normal:'bình thường',doubtful:'đáng ngờ'};
async function showProp(){
  const cls=$('#cls').value;if(!cls)return;
  try{PQ=await api('/api/label/propose?cls='+cls+'&thr='+PTHR+(SHOWPROF?'&all=1':'')+(PSKIP.length?'&skip='+PSKIP.map(encodeURIComponent).join(','):''));
    if(!PQ.skipped)PSKIP=[];PSEL=new Set(PQ.group?PQ.group.members.map(p=>p.id):[]);renderProp()}
  catch(e){flash('LỖI: '+e.message,true)}
}
function renderProp(){
  const box=$('#lprop'),P=PQ,G=P.group;box.innerHTML='';
  const bar=el('div',{class:'bar mtop'},el('b',{id:'pprog'},'Nhóm '+(G?PUNDO+P.skipped+1:PUNDO)+' / '+(PUNDO+P.n_groups)+' · hiện có '+P.ids_now+' mã · nếu nhận hết còn khoảng '+P.persons_after+' người'));
  if(P.skipped)bar.append(el('small',{class:'hint'},P.skipped+' nhóm để sau'));
  bar.append(el('span',{id:'ptags'},Object.entries(PTAG).map(([k,t])=>el('span',{class:'gtag '+k},t+' '+P.tags[k]))));
  const ts=el('select',{id:'pthr',title:'Ngưỡng độ giống để gom nhóm; các câu đã trả lời vẫn giữ'});
  ['0.55','0.50','0.45','0.40','0.35'].forEach(v=>ts.append(el('option',{value:v},v)));
  ts.value=PTHR;ts.onchange=()=>{PTHR=ts.value;PSKIP=[];ts.blur();showProp()};
  bar.append(el('label',{class:'mthr'},'Ngưỡng giống ≥ ',ts));
  bar.append(profToggle(P.hidden,showProp));
  box.append(bar);
  const btns=el('div',{class:'btns',id:'pbtns'});
  const B=(cls,txt,k,fn,off)=>{const b=el('button',{class:cls},txt+' ',el('kbd',{},k));b.disabled=!!off;b.onclick=()=>{b.blur();fn()};btns.append(b)};
  if(!G){
    box.append(el('div',{class:'empty'},'Không còn nhóm đề xuất nào ở ngưỡng '+PTHR+'. Hạ ngưỡng ở ô bên trên nếu muốn xem thêm.'));
  }else{
    box.append(el('div',{class:'ask'},
      el('div',{id:'ptag'},el('span',{class:'gtag '+G.tag},PTAG[G.tag]),G.why.length?el('b',{class:'gwhy'},G.why.join(' · ')):''),
      el('div',{class:'step'},G.members.length+' mã, độ giống trong nhóm: trung bình '+G.mean.toFixed(2)+', thấp nhất '+G.min.toFixed(2)),
      el('div',{class:'q'},'Tất cả có phải CÙNG MỘT NGƯỜI không?'),
      el('div',{class:'sub'},'Bỏ tick người khác (bấm vào ô hoặc phím số 1-9), rồi Enter. Người bị bỏ tick được ghi là người khác. Bấm vào ảnh để phóng to.')));
    const grid=el('div',{class:'mgrid'});
    G.members.forEach((c,n)=>{
      const card=el('div',{class:'mcol mcand','data-id':c.id});
      const cb=el('input',{type:'checkbox'});cb.onchange=()=>{cb.blur();pToggle(c.id)};
      card.append(el('div',{class:'mhd'},cb,n<9?el('kbd',{class:'num'},String(n+1)):'',el('b',{class:'pid'},c.id),el('small',{},c.tracks+' lượt, '+c.sessions.length+' buổi'),
        el('span',{class:'sw '+simWord(c.cosine)[1],title:'độ giống với trung bình nhóm'},c.cosine.toFixed(2))));
      mSessions(c.sessions,card);
      card.onclick=e=>{if(e.target.tagName!=='IMG'&&e.target.tagName!=='INPUT')pToggle(c.id)};
      grid.append(card)});
    box.append(grid,el('div',{id:'psum',class:'hint'}));
    B('yes','Gộp người đã tick','Enter',propConfirm);B('no','Không ai trùng','N',()=>propConfirm(true));B('gray','Để sau','L',propLater);
  }
  B('ghost','Hoàn tác','Z',propUndo,!PUNDO);
  box.append(btns);syncProp();
}
function syncProp(){
  const G=PQ&&PQ.group;if(!G)return;
  document.querySelectorAll('#lprop .mcand').forEach(card=>{const s=PSEL.has(card.dataset.id);card.classList.toggle('sel',s);card.querySelector('input').checked=s});
  const ids=G.members.filter(p=>PSEL.has(p.id));
  const keep=ids.slice().sort((a,b)=>b.tracks-a.tracks||(a.id<b.id?-1:1))[0];
  $('#psum').textContent=ids.length>1?'Gộp '+ids.length+' mã thành một người, giữ ID '+keep.id+' (nhiều lượt nhất). '+(G.members.length-ids.length)+' mã bỏ tick.'
    :ids.length?'Chỉ còn '+keep.id+' được tick: Enter ghi các mã còn lại là người khác '+keep.id+'.':'Chưa tick ai. N nếu không ai trùng.';
}
function pToggle(id){if(PBUSY||SUB!=='prop')return;PSEL.has(id)?PSEL.delete(id):PSEL.add(id);syncProp()}
async function propConfirm(none){
  if(!PQ||!PQ.group||PBUSY||SUB!=='prop')return;
  if(none!==true&&!PSEL.size){flash('Chưa tick ai. Bấm N nếu không ai trùng.',true);return}
  PBUSY=true;
  try{const r=await send('/api/label/propose','POST',{cls:$('#cls').value,members:PQ.group.members.map(p=>p.id),same:none===true?[]:[...PSEL],mode:none===true?'none':'confirm'});
    PUNDO++;flash((r.dropped.length?'Đã gộp '+r.dropped.join(', ')+' vào '+r.keep+'; ':'')+'ghi '+r.yes+' có, '+r.no+' không (Z để hoàn tác)');
    scrollTo(0,0);await showProp()}
  catch(e){flash('LỖI, chưa lưu: '+e.message,true)}finally{PBUSY=false}
}
function propLater(){const G=PQ&&PQ.group;if(!G||PBUSY)return;PSKIP.push(G.key);flash('Để sau, chưa lưu gì');showProp()}
async function propUndo(){
  if(!PUNDO||PBUSY){flash('Chỉ hoàn tác được các bước đã làm trong lần mở trang này',true);return}
  PBUSY=true;
  try{const r=await sendBack('prop',$('#cls').value);PUNDO--;
    flash(r.cluster?'Đã hoàn tác cả nhóm':'Không còn gì để hoàn tác',!r.cluster);await showProp()}
  catch(e){flash('LỖI: '+e.message,true)}finally{PBUSY=false}
}
/* "Ghép buổi": one ID that is not in the enrolment (first) session per step: is it one of the 5 closest enrolment IDs?
   1-5 = yes, that one (renames the ID), N = none, U = unsure, L = later (asked again after the others), Z = undo.
   The AI hint only highlights a row; nothing is answered by itself. */
let KQ=null,KUNDO=0,KBUSY=false;
async function showLink(){
  const cls=$('#cls').value;if(!cls)return;
  try{KQ=await api('/api/label/link?cls='+cls+(SHOWPROF?'&all=1':''));renderLink()}
  catch(e){KQ=null;$('#llink').innerHTML='';flash('LỖI: '+e.message,true)}
}
function renderLink(){
  const box=$('#llink'),K=KQ,Q=K.question;box.innerHTML='';
  const bar=el('div',{class:'bar mtop'},el('b',{id:'kprog'},'Đã trả lời '+K.answered+' / '+K.total));
  for(const[s,n]of Object.entries(K.remaining))bar.append(el('span',{class:'mturn'},sesInfo(s).label+': còn '+n+' mã'));
  bar.append(profToggle(K.hidden,showLink));
  box.append(bar);
  const btns=el('div',{class:'btns',id:'kbtns'});
  const B=(cls,txt,k,fn,off)=>{const b=el('button',{class:cls},txt+' ',el('kbd',{},k));b.disabled=!!off;b.onclick=()=>{b.blur();fn()};btns.append(b)};
  if(!Q)box.append(el('div',{class:'empty'},'Xong: không còn mã nào cần hỏi.'));
  else{
    const ai=Q.ai,aiTxt=ai?'AI: '+(ai.row?ai.row:ai.choice==='NONE'?'none':ai.choice==='UNSURE'?'unsure':ai.choice+' (ngoài danh sách)')+(ai.confidence?' ('+ai.confidence+')':''):'';
    box.append(el('div',{class:'ask'},el('div',{class:'q'},Q.test.id+' là người nào ở buổi đầu?'),
      el('div',{class:'sub'},'Phím 1-'+(Q.cands.length||5)+' chọn hàng, N không có ai, U không chắc, L để sau. Bấm ảnh để phóng to.'+(Q.later?' (Câu đã để sau.)':'')),
      ai?el('b',{id:'kai',title:ai.reason},aiTxt):''));
    box.append(mSessions(Q.test.sessions,el('div',{class:'mcol ktest'},el('div',{class:'mhd'},el('b',{class:'pid'},Q.test.id),el('small',{},Q.test.tracks+' lượt')))));
    if(!Q.cands.length)box.append(el('div',{class:'empty'},'Không có ứng viên nào ở buổi đầu.'));
    Q.cands.forEach((c,n)=>{
      const card=el('div',{class:'mcol kcand'+(ai&&ai.row===n+1?' ai':'')},el('div',{class:'mhd'},el('kbd',{class:'num'},String(n+1)),el('b',{class:'pid'},c.id),
        el('span',{class:'sw '+simWord(c.cosine)[1]},c.cosine.toFixed(2)),el('small',{},c.tracks+' lượt'),c.said_no?el('b',{class:'clashmark'},'đã trả lời: khác người'):''));
      mSessions(c.sessions,card);
      const go=el('button',{class:'pickbtn'},'Đúng, là '+c.id+' ',el('kbd',{},String(n+1)));go.onclick=()=>{go.blur();linkPost('link',c.id)};
      card.append(go);box.append(card)});
    B('no','Không có ai','N',()=>linkPost('none'));B('unsure','Không chắc','U',()=>linkPost('unsure'));B('gray','Để sau','L',()=>linkPost('later'));
  }
  B('ghost','Hoàn tác','Z',linkUndo,!KUNDO);
  box.append(btns);
}
async function linkPost(answer,cand){
  if(!KQ||!KQ.question||KBUSY||SUB!=='link')return;KBUSY=true;
  const id=KQ.question.test.id;
  try{await send('/api/label/link','POST',{cls:$('#cls').value,test_id:id,answer,cand_id:cand,all:SHOWPROF});KUNDO++;
    flash((answer==='link'?'Đã ghép '+id+' vào '+cand:'Đã ghi '+id+': '+{none:'không có ai',unsure:'không chắc',later:'để sau'}[answer])+' (Z để hoàn tác)');
    scrollTo(0,0);await showLink()}
  catch(e){flash('LỖI, chưa lưu: '+e.message,true)}finally{KBUSY=false}
}
async function linkUndo(){
  if(!KUNDO||KBUSY){flash('Chỉ hoàn tác được các bước đã làm trong lần mở trang này',true);return}
  KBUSY=true;
  try{const r=await sendBack('link',$('#cls').value);KUNDO--;
    flash(r.cluster?'Đã hoàn tác':'Không còn gì để hoàn tác',!r.cluster);await showLink()}
  catch(e){flash('LỖI: '+e.message,true)}finally{KBUSY=false}
}
$('#subLink').onclick=()=>sub('link');
$('#subProp').onclick=()=>sub('prop');
$('#subFlow').onclick=()=>sub('flow');$('#subDone').onclick=()=>sub('done');$('#subMerge').onclick=()=>sub('merge');
$('#navprev').onclick=prevCluster;$('#navnext').onclick=nextCluster;
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'){if(!$('#zoom').hidden)$('#zoom').hidden=true;else if(!$('#pick').hidden)closePick();else if(MIX){MIX=false;SEL.clear();renderL()}return}
  if(!labelOn()||e.ctrlKey||e.metaKey||e.altKey||/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)||!$('#pick').hidden)return;
  const k=e.key.toLowerCase();
  if(SUB==='done'){if(k==='z'){e.preventDefault();undoAssigned()}return}
  if(SUB==='prop'){
    const g=/^[1-9]$/.test(k)?()=>{const c=PQ&&PQ.group&&PQ.group.members[+k-1];if(c)pToggle(c.id)}
      :e.key==='Enter'?()=>propConfirm():k==='n'?()=>propConfirm(true):k==='l'?propLater:(k==='z'||k==='backspace')?propUndo:null;
    if(g){e.preventDefault();if(!e.repeat)g()}return}
  if(SUB==='link'){
    const g=/^[1-5]$/.test(k)?()=>{const c=KQ&&KQ.question&&KQ.question.cands[+k-1];if(c)linkPost('link',c.id)}
      :k==='n'?()=>linkPost('none'):k==='u'?()=>linkPost('unsure'):k==='l'?()=>linkPost('later'):(k==='z'||k==='backspace')?linkUndo:null;
    if(g){e.preventDefault();if(!e.repeat)g()}return}
  if(SUB==='merge'){
    const g=/^[1-9]$/.test(k)?()=>{const c=MQ&&MQ.group&&MQ.group.cands[+k-1];if(c)mToggle(c.id)}
      :e.key==='Enter'?()=>mergeConfirm():k==='n'?()=>mergeConfirm(true):k==='u'?mergeUnsure:k==='l'?mergeLater:(k==='z'||k==='backspace')?mergeUndo:null;
    if(g){e.preventDefault();g()}return}
  if(MIX){if(e.key==='Enter')mixGo();return}
  const st=V&&V.cluster&&!V.cluster.done&&flowState();
  if(st&&k==='y'&&st.ph!=='auto'){e.preventDefault();yes();return}
  if(st&&k==='n'&&st.ph==='row'){e.preventDefault();rowOut(false);return}
  if(st&&k==='u'&&st.ph!=='auto'){e.preventDefault();st.ph==='ref'?doAct('skip'):rowOut(true);return}
  const m={s:'same',m:'mix',g:'notstudent',b:'skip',z:'back',backspace:'back',l:'later',p:'prev',r:'regive'}[k];
  if(m){e.preventDefault();press(m)}
});
/* classes: are these sessions the same class? */
let CL=null,CI=0,CALL=false,CSAVE=Promise.resolve();
const CTXT={yes:['Có','Y'],no:['Không','N'],unsure:['Không rõ','U']};
const STXT={X:['X','1'],Y:['Y','2'],Z:['Z','3'],W:['W','5'],class_1:['class_1','4'],none:['Không thuộc lớp nào','N'],unsure:['Không rõ','U']};
const pctTxt=v=>Math.round(v*100)+'%';
async function loadClasses(){
  try{CL=await api('/api/classes')}catch(e){flash('LỖI: '+e.message,true);return}
  const i=CL.items.findIndex(x=>!x.answer);CI=i<0?0:i;renderC();
}
function cFrame(f,title){
  const cell=el('div',{class:'ccell'});
  if(!f||!(f['30']||f['70'])){cell.classList.add('none');cell.append(el('span',{},'không có'));return cell}
  let k=f['30']?'30':'70';
  const im=el('img',{src:'/cls/'+f[k],alt:title,title}),tag=el('small',{},k+'%');
  im.onclick=()=>{const o=k==='30'?'70':'30';if(f[o]){k=o;im.src='/cls/'+f[k];tag.textContent=k+'%'}};
  const big=el('button',{class:'cbig',title:'Phóng to'},'⤢');big.onclick=()=>zoom(im.src);
  cell.append(im,tag,big);if(f.guessed)cell.append(el('em',{title:'camera đoán theo góc nhìn'},'camera đoán'));
  return cell;
}
function cRow(it,row){
  const [d,part]=row.session.split('_'),[,m,day]=d.split('-'),name=day+'/'+m+' '+(TOD[part]||part);
  const head=el('div',{class:'chead'},el('b',{},name),el('small',{},row.role==='enroll'?'enroll (mốc)':row.role),
    row.rec==null?'':el('small',{},'trùng mặt với mốc '+pctTxt(row.rec)));
  const off=it.excluded.includes(row.session);
  if(it.type==='class'){const b=el('button',{class:'cex'+(off?' on':''),'aria-pressed':String(off)},off?'✗ Khác lớp':'Buổi này khác lớp');
    b.onclick=()=>{it.excluded=off?it.excluded.filter(s=>s!==row.session):[...it.excluded,row.session];saveC(it);renderC()};head.append(b)}
  return[head,...row.cams.map((f,i)=>{const c=cFrame(f,name+' · '+CL.cameras[i]);if(off)c.classList.add('off');return c})];
}
function renderC(){
  const box=$('#cbody');box.innerHTML='';
  const n=CL.items.length,done=CL.items.filter(x=>x.answer).length,it=CL.items[CI];
  $('#cprog').textContent=done+' / '+n+' câu';$('#cpos').textContent=n?'Câu '+(CI+1)+' / '+n:'';
  $('#cprev').disabled=CI<=0;$('#cnext').disabled=CI>=n-1;
  if(!it){box.append(el('div',{class:'empty'},'Chưa có khung hình. Chạy tools/class_overview.py.'));return}
  const cls=it.type==='class';
  const ask=el('div',{class:'cask'},el('div',{class:'q'},cls?'Lớp '+it.item+': các buổi này có phải cùng một lớp không?':'Buổi này thuộc lớp nào?'));
  if(!cls)ask.append(el('div',{class:'hint'},'Tỉ lệ trùng mặt (gợi ý): '+(Object.keys(it.rec).length?Object.entries(it.rec).map(([c,v])=>c+' '+pctTxt(v)).join(' · '):'không có số liệu')));
  const opts=el('div',{class:'copts'});
  for(const o of it.options){const[t,k]=(cls?CTXT:STXT)[o];
    const b=el('button',{class:'copt'+(it.answer===o?' on':''),'data-o':o},t,el('kbd',{},k));b.onclick=()=>answerC(o);opts.append(b)}
  const note=el('input',{class:'note',id:'cnote',placeholder:'Ghi chú (không bắt buộc)'});note.value=it.note;
  note.onchange=()=>{it.note=note.value;saveC(it)};
  ask.append(opts,note);box.append(ask);
  const grid=el('div',{class:'cgrid'},el('div',{}),...CL.cameras.map(c=>el('div',{class:'ccam'},c)));
  for(const r of it.rows)grid.append(...cRow(it,r));
  if(!cls&&CALL)for(const r of it.others)grid.append(...cRow(it,r));
  box.append(grid);
  if(!cls){const b=el('button',{class:'ghost',id:'callbtn'},CALL?'Ẩn hàng mốc các lớp khác':'Xem thêm hàng mốc các lớp khác');
    b.onclick=()=>{CALL=!CALL;renderC()};box.append(b)}
}
function saveC(it){
  const body={item:it.item,answer:it.answer,excluded:it.excluded,note:it.note}; /* queued: saves land in click order */
  CSAVE=CSAVE.then(()=>send('/api/classes','POST',body)).then(()=>flash('Đã lưu')).catch(e=>flash('LỖI, chưa lưu: '+e.message,true));
}
function goC(i){if(!CL||i<0||i>=CL.items.length)return;CI=i;CALL=false;renderC();scrollTo(0,0)}
function answerC(o){
  const it=CL.items[CI];it.answer=o;saveC(it);
  /* after "Không" stay: the user still marks which session is the odd one */
  if(it.type==='class'&&o==='no')renderC();else if(CI<CL.items.length-1)goC(CI+1);else renderC();
}
$('#cprev').onclick=()=>goC(CI-1);$('#cnext').onclick=()=>goC(CI+1);
document.addEventListener('keydown',e=>{
  if($('#paneC').hidden||!$('#zoom').hidden||e.ctrlKey||e.metaKey||e.altKey||/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)||!CL||!CL.items[CI])return;
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();goC(CI+(e.key==='ArrowLeft'?-1:1));return}
  const it=CL.items[CI],k=e.key.toUpperCase(),o=it.options.find(o=>(it.type==='class'?CTXT:STXT)[o][1]===k);
  if(o){e.preventDefault();if(!e.repeat)answerC(o)}
});

/* a tab left open across a server update still runs the old script: tell the user instead of showing a stale page */
const MYV=((document.currentScript&&/[?&]v=(\w+)/.exec(document.currentScript.src))||[])[1];
async function checkV(){try{const j=await api('/api/version');if(MYV&&j.v!==MYV)$('#stale').hidden=false}catch(_){}}
$('#reload').onclick=()=>location.reload();setInterval(checkV,15000);
if(location.hash==='#lop')tab('C');else if(location.hash==='#label')tab('L');else if(location.hash==='#det')addEventListener('load',()=>tab('D'));
loadQ().catch(e=>flash('LỖI: '+e.message,true));
