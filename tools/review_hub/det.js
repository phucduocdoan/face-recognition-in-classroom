/* Tab 3: face-box annotation of the 144-frame blind set (port of tools/annotate; same label files). */
(()=>{
const FLAGS=['occluded','profile','too_small','uncertain'],KEYS={'1':'occluded','2':'profile','3':'uncertain','4':'too_small'};
const cv=$('#dc'),ctx=cv.getContext('2d'),H=6;
let who=(()=>{try{return localStorage.getItem('det_annotator')||'A'}catch(_){return 'A'}})(),ids=[],idx=0,reviewed=new Set(),im=null,boxes=[],sel=-1,undo=[],saveT=null,dirty=false,started=false;
let s=1,ox=0,oy=0,drag=null,space=false,cur=null;
const on=()=>!$('#paneD').hidden;const loadImg=src=>new Promise((res,rej)=>{const i=new Image();i.onload=()=>res(i);i.onerror=()=>rej(new Error('không tải được ảnh'));i.src=src});
window.detOpen=async()=>{
  if(started){resize();return}
  started=true;
  try{
    ids=await api('/api/det/frames');
    if(!ids.length){$('#dcv').replaceWith(el('div',{class:'empty'},'Chưa có bộ ảnh 144 khung (downloads/det_annot).'));return}
    reviewed=new Set((await api('/api/det/progress?annotator='+who)).reviewed);
    const first=ids.findIndex(i=>!reviewed.has(i));await load(first<0?0:first);
      }catch(e){started=false;flash('LỖI: '+e.message,true)}
};
async function load(i){
  await flush();idx=Math.max(0,Math.min(ids.length-1,i));
  const id=ids[idx];const [m,lab]=await Promise.all([loadImg('/det/frames/'+id+'.jpg'),api('/api/det/label?annotator='+who+'&frame='+id)]);
  im=m;boxes=(lab.boxes||[]).map(b=>({...b}));sel=-1;undo=[];resize();
  if(idx+1<ids.length)new Image().src='/det/frames/'+ids[idx+1]+'.jpg';
  info();draw();
}
function info(){
  if(!im)return;
  $('#dfid').textContent='Ảnh '+(idx+1)+'/'+ids.length+(reviewed.has(ids[idx])?' (đã xong)':' (chưa xong)');
  $('#dprog').textContent='Đã xong '+reviewed.size+'/'+ids.length+' ảnh';
  $('#dcnt').textContent=boxes.length+' khung';
  const b=boxes[sel];$('#dsel').textContent=b?'Khung đang chọn: '+Math.round(b.x2-b.x1)+'×'+Math.round(b.y2-b.y1)+' px':'Bấm vào một khung để chọn';
  document.querySelectorAll('#dbtns .flag').forEach(x=>x.classList.toggle('on',!!(b&&b[x.dataset.f])));
}
function snapshot(){undo.push(JSON.stringify(boxes));if(undo.length>100)undo.shift()}
function changed(){dirty=true;$('#saved').className='';$('#saved').textContent='đang lưu...';clearTimeout(saveT);saveT=setTimeout(()=>flush(),400);info();draw()}
async function flush(rev){
  clearTimeout(saveT);if(!dirty&&rev===undefined)return;if(!im)return;
  const id=ids[idx],isRev=rev===true||reviewed.has(id);
  const body={width:im.naturalWidth,height:im.naturalHeight,reviewed:isRev,boxes};
  try{await send('/api/det/label?annotator='+who+'&frame='+id,'PUT',body);dirty=false;if(isRev)reviewed.add(id);flash('Đã lưu')}
  catch(e){flash('LỖI, chưa lưu: '+e.message,true)}
}
function resize(){const r=$('#dcv').getBoundingClientRect();cv.width=r.width;cv.height=r.height;fit();info();draw()}
window.addEventListener('resize',()=>{if(on()&&im)resize()});
function fit(){if(!im)return;s=Math.min(cv.width/im.naturalWidth,cv.height/im.naturalHeight);ox=(cv.width-im.naturalWidth*s)/2;oy=(cv.height-im.naturalHeight*s)/2}
const toImg=(x,y)=>[(x-ox)/s,(y-oy)/s];
function zoomAt(x,y,f){const [ix,iy]=toImg(x,y);s=Math.max(0.05,Math.min(40,s*f));ox=x-ix*s;oy=y-iy*s;draw()}
function draw(){
  ctx.clearRect(0,0,cv.width,cv.height);if(!im)return;
  ctx.imageSmoothingEnabled=s<2;ctx.drawImage(im,ox,oy,im.naturalWidth*s,im.naturalHeight*s);
  boxes.forEach((b,i)=>{
    const x=ox+b.x1*s,y=oy+b.y1*s,w=(b.x2-b.x1)*s,h=(b.y2-b.y1)*s;
    ctx.lineWidth=i===sel?3:2;ctx.strokeStyle=b.uncertain||b.too_small?'#fb0':b.occluded?'#f6f':b.profile?'#6cf':'#3f3';
    if(i===sel)ctx.strokeStyle='#fff';ctx.strokeRect(x,y,w,h);
    if(i===sel){ctx.fillStyle='#fff';for(const[hx,hy]of handles(b))ctx.fillRect(hx-H/2,hy-H/2,H,H)}
  });
  if(cur){ctx.strokeStyle='#ff0';ctx.lineWidth=2;ctx.setLineDash([4,3]);ctx.strokeRect(ox+cur.x1*s,oy+cur.y1*s,(cur.x2-cur.x1)*s,(cur.y2-cur.y1)*s);ctx.setLineDash([])}
}
function handles(b){const x1=ox+b.x1*s,y1=oy+b.y1*s,x2=ox+b.x2*s,y2=oy+b.y2*s,mx=(x1+x2)/2,my=(y1+y2)/2;
  return [[x1,y1],[mx,y1],[x2,y1],[x2,my],[x2,y2],[mx,y2],[x1,y2],[x1,my]]}
const HN=[[1,1,0,0],[0,1,0,0],[0,1,1,0],[0,0,1,0],[0,0,1,1],[0,0,0,1],[1,0,0,1],[1,0,0,0]];
function hitHandle(x,y){if(sel<0)return -1;const hs=handles(boxes[sel]);for(let i=0;i<8;i++)if(Math.abs(hs[i][0]-x)<=H&&Math.abs(hs[i][1]-y)<=H)return i;return -1}
function hitBox(x,y){const [ix,iy]=toImg(x,y);let best=-1,ba=1e18;
  boxes.forEach((b,i)=>{if(ix>=b.x1&&ix<=b.x2&&iy>=b.y1&&iy<=b.y2){const a=(b.x2-b.x1)*(b.y2-b.y1);if(a<ba){ba=a;best=i}}});return best}
const clampX=v=>Math.max(0,Math.min(im.naturalWidth,v)),clampY=v=>Math.max(0,Math.min(im.naturalHeight,v));
function pos(e){const r=cv.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top]}
cv.oncontextmenu=e=>e.preventDefault();
cv.onmousedown=e=>{
  if(!im)return;const [x,y]=pos(e);
  if(e.button!==0||space){drag={t:'pan',x,y,ox,oy};return}
  const hh=hitHandle(x,y);if(hh>=0){snapshot();drag={t:'resize',h:HN[hh]};return}
  const hb=hitBox(x,y);
  if(hb>=0){sel=hb;snapshot();const [ix,iy]=toImg(x,y);drag={t:'move',ix,iy,b:{...boxes[hb]},moved:false};info();draw();return}
  sel=-1;const [ix,iy]=toImg(x,y);drag={t:'new',ix:clampX(ix),iy:clampY(iy)};info();draw();
};
window.addEventListener('mousemove',e=>{
  if(!drag)return;const [x,y]=pos(e),[ix,iy]=toImg(x,y);
  if(drag.t==='pan'){ox=drag.ox+x-drag.x;oy=drag.oy+y-drag.y}
  else if(drag.t==='new'){cur={x1:Math.min(drag.ix,clampX(ix)),y1:Math.min(drag.iy,clampY(iy)),x2:Math.max(drag.ix,clampX(ix)),y2:Math.max(drag.iy,clampY(iy))}}
  else if(drag.t==='move'){const b=boxes[sel],o=drag.b,w=o.x2-o.x1,h=o.y2-o.y1;
    b.x1=Math.max(0,Math.min(im.naturalWidth-w,o.x1+ix-drag.ix));b.y1=Math.max(0,Math.min(im.naturalHeight-h,o.y1+iy-drag.iy));b.x2=b.x1+w;b.y2=b.y1+h;drag.moved=true}
  else if(drag.t==='resize'){const b=boxes[sel],[a,c,d,f]=drag.h;
    if(a)b.x1=Math.min(clampX(ix),b.x2-1);if(c)b.y1=Math.min(clampY(iy),b.y2-1);
    if(d)b.x2=Math.max(clampX(ix),b.x1+1);if(f)b.y2=Math.max(clampY(iy),b.y1+1)}
  info();draw();
});
window.addEventListener('mouseup',()=>{
  if(!drag)return;const d=drag;drag=null;
  if(d.t==='new'&&cur){if(cur.x2-cur.x1>=3&&cur.y2-cur.y1>=3){snapshot();boxes.push({...cur,occluded:false,profile:false,too_small:false,uncertain:false});sel=boxes.length-1;changed()}cur=null;draw()}
  else if(d.t==='move'){if(d.moved)changed();else{undo.pop();draw()}}
  else if(d.t==='resize')changed();
});
cv.onwheel=e=>{e.preventDefault();const [x,y]=pos(e);zoomAt(x,y,e.deltaY<0?1.2:1/1.2)};
const delSel=()=>{if(sel>=0){snapshot();boxes.splice(sel,1);sel=-1;changed()}};
const flag=f=>{if(sel>=0){snapshot();boxes[sel][f]=!boxes[sel][f];changed()}else flash('Hãy bấm chọn một khung trước',true)};
const doUndo=()=>{if(undo.length){boxes=JSON.parse(undo.pop());sel=-1;changed()}};
const doneNext=async()=>{await flush(true);try{localStorage.setItem('dhelp','1')}catch(_){}
  if(idx+1<ids.length)await load(idx+1);else{info();flash('Đã tới ảnh cuối')}};
const nextOpen=()=>{const n=ids.findIndex((i,j)=>j>idx&&!reviewed.has(i));if(n>=0)load(n);else flash('Không còn ảnh chưa xong phía sau',true)};
$('#ddone').onclick=doneNext;$('#dprev').onclick=()=>load(idx-1);$('#dnext').onclick=nextOpen;
$('#ddel').onclick=delSel;$('#dundo').onclick=doUndo;$('#dfit').onclick=()=>{fit();draw()};
document.querySelectorAll('#dbtns .flag').forEach(b=>b.onclick=()=>flag(b.dataset.f));
window.addEventListener('keydown',e=>{
  if(!on()||!im||e.target.tagName==='INPUT'||e.target.tagName==='TEXTAREA'||!$('#zoom').hidden)return;
  const k=e.key;
  if(k===' '){space=true;e.preventDefault();return}
  if((e.ctrlKey||e.metaKey)&&k.toLowerCase()==='z'){e.preventDefault();doUndo();return}
  if(e.ctrlKey||e.metaKey||e.altKey)return;
  if(k==='Delete'||k==='Backspace'||k.toLowerCase()==='x'){e.preventDefault();delSel();return}
  if(KEYS[k]){flag(KEYS[k]);return}
  if(k==='Tab'){e.preventDefault();if(boxes.length){sel=(sel+(e.shiftKey?-1:1)+boxes.length)%boxes.length;info();draw()}return}
  if(k==='Escape'){sel=-1;info();draw();return}
  if(k.toLowerCase()==='f'){fit();draw();return}
  if(k==='+'||k==='='){zoomAt(cv.width/2,cv.height/2,1.25);return}
  if(k==='-'){zoomAt(cv.width/2,cv.height/2,1/1.25);return}
  if(k==='Enter'||k.toLowerCase()==='n'){e.preventDefault();doneNext();return}
  if(k==='ArrowRight'){load(idx+1);return}
  if(k.toLowerCase()==='p'||k==='ArrowLeft'){load(idx-1);return}
  if(k.toLowerCase()==='j'){nextOpen();return}
});
window.addEventListener('keyup',e=>{if(e.key===' ')space=false});
window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue='';}});
})();
