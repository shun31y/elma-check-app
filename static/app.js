const CHAINS=[[0,2,5,8,11],[0,1,4,7,10],[0,3,6,9,12,15],[9,14,17,19,21],[9,13,16,18,20]];
const COLORS=['#66d9c8','#66d9c8','#f5b35c','#80aaff','#ff7c8c'];
const state={data:null,caseId:null,motions:[],playing:false,time:0,last:0,duration:0,raf:0};
const $=id=>document.getElementById(id);
const fmt=s=>`${Math.floor(s/60)}:${(s%60).toFixed(1).padStart(4,'0')}`;

async function init(){
  state.data=await fetch('/api/bootstrap').then(r=>r.json());
  state.data.sets.forEach(x=>$('set-select').add(new Option(x.label,x.id)));
  $('set-select').onchange=populateCases; $('case-select').onchange=loadCase;
  $('play').onclick=togglePlay; $('seek').oninput=e=>seekTo(+e.target.value*state.duration);
  $('speed').onchange=()=>{const v=document.querySelector('video');if(v)v.playbackRate=+$('speed').value};
  $('upload-form').onsubmit=uploadPrediction;
  populateCases();
}
async function uploadPrediction(event){
  event.preventDefault(); const file=$('prediction-file').files[0]; if(!file)return;
  const button=$('upload-button'), status=$('upload-status'); button.disabled=true; status.textContent='アップロード・検証中…';
  const body=new FormData(); body.append('file',file); body.append('label',$('prediction-label').value.trim());
  try{
    const response=await fetch(`/api/prediction/${state.caseId}`,{method:'POST',body}); const result=await response.json();
    if(!response.ok)throw Error(result.error||'アップロードに失敗しました');
    state.data.cases[state.caseId]=result.case; status.textContent=`${result.label}を追加しました（${result.samples} motion）`;
    $('prediction-file').value=''; await loadCase(); status.textContent=`${result.label}を追加しました（${result.samples} motion）`;
  }catch(error){status.textContent=error.message}finally{button.disabled=false}
}
function populateCases(){
  const group=state.data.sets.find(x=>x.id===$('set-select').value); $('case-select').innerHTML='';
  group.cases.forEach(id=>$('case-select').add(new Option(id,id))); loadCase();
}
async function loadCase(){
  pause(); state.caseId=$('case-select').value; state.time=0; state.duration=0; state.motions=[];
  const info=state.data.cases[state.caseId]; const stage=$('stage'); stage.innerHTML='';
  if(info.video_available){
    const card=viewerCard('参照動画'); const video=document.createElement('video'); video.src=`/video/${state.caseId}`; video.preload='metadata'; video.controls=true;
    video.onloadedmetadata=()=>{state.duration=Math.max(state.duration,video.duration||0);updateTransport()}; video.ontimeupdate=()=>{if(!state.playing){state.time=video.currentTime;updateTransport()}};
    card.append(video); stage.append(card);
  }
  for(const source of info.sources){
    const card=viewerCard(source.label), canvas=document.createElement('canvas'); card.append(canvas); stage.append(card);
    try { const m=await fetch(`/api/motion/${state.caseId}/${source.id}`).then(r=>{if(!r.ok)throw Error(r.statusText);return r.json()});
      const motion={...m,frames:m.frames,canvas,label:source.label,kind:source.kind}; motion.bounds=getBounds(m.frames); state.motions.push(motion); state.duration=Math.max(state.duration,m.frames.length/m.fps); drawMotion(motion,0);
    } catch(e){canvas.replaceWith(Object.assign(document.createElement('p'),{textContent:`読込エラー: ${e.message}`}));}
  }
  renderSegments(info); $('warnings').textContent=info.warnings.join('\n');
  $('status').textContent=`${state.caseId}\nGT: ${state.motions[0]?.frames.length||0} frames @ 20 fps\n比較モーション: ${Math.max(0,state.motions.length-1)} 件`;
  updateTransport();
}
function viewerCard(title){const d=document.createElement('article');d.className='viewer';const h=document.createElement('h3');h.textContent=title;d.append(h);return d}
function getBounds(frames){
  let minX=Infinity,maxX=-Infinity,minY=Infinity,minZ=Infinity,maxZ=-Infinity;
  frames.forEach(f=>f.forEach(p=>{minX=Math.min(minX,p[0]);maxX=Math.max(maxX,p[0]);minY=Math.min(minY,p[1]);minZ=Math.min(minZ,p[2]);maxZ=Math.max(maxZ,p[2])}));
  return {minX,maxX,minY,minZ,maxZ};
}
function mixFrame(a,b,t){return a.map((p,j)=>p.map((v,k)=>v+(b[j][k]-v)*t))}
function projectPoint(p,w,h,scale){
  // Orthographic equivalent of HumanML3D's elev=120, azim=-90 camera.
  return {x:w/2+p[0]*scale,y:h*.72-(.8660254*p[1]-.5*p[2])*scale,depth:.5*p[1]+.8660254*p[2]};
}
function drawMotion(motion,time){
  const c=motion.canvas, rect=c.getBoundingClientRect(), dpr=Math.min(devicePixelRatio||1,2.5), w=Math.max(1,rect.width),h=Math.max(1,rect.height);
  if(c.width!==Math.round(w*dpr)||c.height!==Math.round(h*dpr)){c.width=Math.round(w*dpr);c.height=Math.round(h*dpr)}
  const x=c.getContext('2d'); x.setTransform(dpr,0,0,dpr,0,0); x.clearRect(0,0,w,h);
  const exact=Math.max(0,Math.min(motion.frames.length-1,time*motion.fps)), i0=Math.floor(exact), i1=Math.min(motion.frames.length-1,i0+1);
  const frame=mixFrame(motion.frames[i0],motion.frames[i1],exact-i0); if(!frame)return;
  const b=motion.bounds, root=frame[0], scale=Math.min(w,h)*.255;
  // Official HumanML3D preparation: scale by 1.3, put the global floor at
  // y=0, and remove root X/Z translation from the body on every frame.
  const local=frame.map(p=>[(p[0]-root[0])*1.3,(p[1]-b.minY)*1.3,(p[2]-root[2])*1.3]);
  const pts=local.map(p=>projectPoint(p,w,h,scale));
  const corners=[
    [(b.minX-root[0])*1.3,0,(b.minZ-root[2])*1.3],[(b.minX-root[0])*1.3,0,(b.maxZ-root[2])*1.3],
    [(b.maxX-root[0])*1.3,0,(b.maxZ-root[2])*1.3],[(b.maxX-root[0])*1.3,0,(b.minZ-root[2])*1.3]
  ].map(p=>projectPoint(p,w,h,scale));
  x.fillStyle='#202a35';x.strokeStyle='#536172';x.lineWidth=1;x.beginPath();corners.forEach((p,k)=>k?x.lineTo(p.x,p.y):x.moveTo(p.x,p.y));x.closePath();x.fill();x.stroke();
  const gt=['#4D84AA','#5B9965','#61CEB9','#34C1E2','#80B79A'];
  const pred=['#DD5A37','#D69E00','#B75A39','#FF6D00','#DDB50E'];
  const colors=motion.kind==='gt'?gt:pred;
  CHAINS.forEach((chain,i)=>{x.strokeStyle=colors[i];x.lineWidth=Math.max(3,w/115);x.lineCap='round';x.lineJoin='round';x.beginPath();chain.forEach((j,k)=>k?x.lineTo(pts[j].x,pts[j].y):x.moveTo(pts[j].x,pts[j].y));x.stroke()});
}
function renderSegments(info){
  $('segments').innerHTML=''; info.segments.forEach(s=>{const d=document.createElement('div');d.className='segment';d.dataset.start=s.start;d.dataset.end=s.end;
    d.innerHTML=`<span class="time">${fmt(s.start)}–${fmt(s.end)}</span><span>${escapeHtml(s.text)}</span><span class="badge">${s.is_anaphora?'Anaphora ← '+s.source_segment_ids.join(', '):''}</span>`;
    d.onclick=()=>seekTo(s.start);$('segments').append(d)});
}
function escapeHtml(v){const d=document.createElement('div');d.textContent=v;return d.innerHTML}
function togglePlay(){state.playing?pause():play()}
function play(){if(state.time>=state.duration)state.time=0;state.playing=true;state.last=performance.now();const v=document.querySelector('video');if(v){v.currentTime=Math.min(state.time,v.duration||state.time);v.playbackRate=+$('speed').value;v.play().catch(()=>{})}$('play').textContent='❚❚ 一時停止';state.raf=requestAnimationFrame(tick)}
function pause(){state.playing=false;cancelAnimationFrame(state.raf);document.querySelector('video')?.pause();if($('play'))$('play').textContent='▶ 再生'}
function tick(now){if(!state.playing)return;const v=document.querySelector('video');state.time=v&&!v.paused?v.currentTime:state.time+(now-state.last)/1000*(+$('speed').value);state.last=now;if(state.time>=state.duration){state.time=state.duration;pause()}updateTransport();state.raf=requestAnimationFrame(tick)}
function seekTo(time){state.time=Math.max(0,Math.min(time,state.duration));const v=document.querySelector('video');if(v&&Number.isFinite(v.duration))v.currentTime=Math.min(state.time,v.duration);updateTransport()}
function updateTransport(){
  $('seek').value=state.duration?state.time/state.duration:0;$('clock').textContent=`${fmt(state.time)} / ${fmt(state.duration)}`;state.motions.forEach(m=>drawMotion(m,state.time));
  document.querySelectorAll('.segment').forEach(d=>d.classList.toggle('active',state.time>=+d.dataset.start&&state.time<+d.dataset.end));
}
window.addEventListener('resize',updateTransport);init().catch(e=>$('status').textContent=`初期化エラー: ${e.message}`);
