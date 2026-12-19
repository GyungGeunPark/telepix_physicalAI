// Policy evaluation is an independent job. Only the selected instruction language is queried.
const items=parts=>parts.filter(x=>x!==null && x!==undefined && x!=="").join(" · ");
const fmt=n=>Number.isFinite(n)?n.toLocaleString("ko-KR"):"—";
const seconds=n=>Number.isFinite(n)?n.toFixed(2)+"초":"—";
const percent=n=>Number.isFinite(n)?n.toFixed(2)+"%":"—";
export const reasons = {missing_grasp:"파지 미달",missing_lift:"들기 미달",missing_alignment:"정렬 미달",
  missing_insertion:"삽입 미달",missing_stack:"포개기 미달",missing_mount:"장착 미달",
  missing_release:"놓기·후퇴 미달",missing_stable:"종료 안정 미달",
  missing_left:"왼쪽 면 촬영 미달",missing_front:"정면 촬영 미달",missing_right:"오른쪽 면 촬영 미달"};
const variants={easy:"Easy",hard:"Hard"};
// Older jobs ran both conditions together. New requests always select exactly one.
const jobVariants=cfg=>cfg.mode?[cfg.mode]:["easy","hard"];
const modeLabel=cfg=>variants[cfg.mode]||"Easy + Hard";
function node(tag,label){
  const el=document.createElement(tag);
  if(label!=null)el.textContent=label;
  return el;
}
function localMedia(url){
  if(typeof url!=="string"||!url.startsWith("/"))return "";
  try{return new URL(url,location.href).origin===location.origin?url:"";}catch{return "";}
}

// Both videos use the same simulation clock. The close-up has fewer frames.
const tracks=new WeakMap();
export function inspectionRecord(panel,row,main){
  const views=row?.metrics?.views;
  const frames=Array.isArray(views)?views.filter(v=>v&&typeof v==="object"):[];
  const src=localMedia(row?.inspection_video);
  const key=JSON.stringify([src,frames,row?.seed]);
  if(key===panel.dataset.frames)return;
  panel.dataset.frames=key;
  tracks.get(panel)?.abort();
  panel.querySelector("video")?.pause();
  panel.replaceChildren();
  panel.hidden=!src&&!frames.length;
  if(panel.hidden)return;
  const controller=new AbortController();
  tracks.set(panel,controller);
  const watch=(el,event,fn)=>el.addEventListener(event,fn,{signal:controller.signal});
  const info=node("div"),buttons=node("div");
  panel.className="inspection-record";
  info.append(node("h3","검사 카메라"),buttons);
  const camera=node("video");
  if(src){
    Object.assign(camera,{src,controls:true,muted:true,playsInline:true,preload:"metadata"});
    camera.setAttribute("aria-label","검사 카메라 영상");
    panel.append(camera);
    const a=node("a","검사 영상 MP4 ↓");
    a.href=src;a.download="";
    info.append(a);
    const follow=()=>{
      if(camera.readyState&&Math.abs(camera.currentTime-main.currentTime)>.28)camera.currentTime=main.currentTime;
    };
    watch(main,"seeking",follow);
    watch(main,"timeupdate",follow);
    watch(main,"pause",()=>camera.pause());
    watch(main,"ratechange",()=>camera.playbackRate=main.playbackRate);
    watch(main,"play",()=>{
      camera.playbackRate=main.playbackRate;follow();
      camera.play().catch(()=>{});
    });
    watch(camera,"error",()=>info.append(node("p","검사 영상을 불러오지 못했습니다.")));
  }
  const face={left:"왼쪽 면",front:"정면",right:"오른쪽 면"};
  for(const v of frames){
    const pixels=Number.isFinite(v.marker_pixels)?"표식 "+fmt(v.marker_pixels)+" px":"";
    const stripe=Number.isFinite(v.stripe_pixels)?"줄무늬 "+fmt(v.stripe_pixels)+" px":"";
    const title=items([face[v.face]||v.face,Number.isFinite(v.step)?fmt(v.step)+"스텝":"",
      Number.isFinite(v.yaw_deg)?"회전 "+v.yaw_deg.toFixed(1)+"°":"",pixels,stripe]);
    if(!title)continue;
    const button=node("button",title);
    button.type="button";
    button.disabled=!Number.isFinite(v.step)||(!src&&main.hidden);
    button.onclick=()=>{
      for(const video of [main,camera]){
        if(!video.getAttribute("src")||video.hidden)continue;
        video.pause();
        video.currentTime=Math.max(0,v.step/20);
      }
    };
    buttons.append(button);
  }
  if(!frames.length)buttons.append(node("span","저장된 면별 촬영 기록이 없습니다."));
  panel.append(info);
}

export function mountEvaluation({scope,language,options,text,localURL,canSubmit}){
  const api="/api/lab/eval/"+scope;
  const el=id=>document.getElementById("manual-eval-"+id);
  const start=document.getElementById("manual-evaluate-start");
  const form=document.getElementById("manual-evaluate");
  const player=el("video");
  // Reuse collection labels while keeping the Hard options independent of collection.
  const group=document.querySelector("#manual-environment .environment-options").cloneNode(true);
  el("environment").querySelector("legend").after(group);
  const boxes=[...group.querySelectorAll("input")];
  const hard=()=>el("mode").value==="hard";
  const environment=()=>Object.fromEntries(boxes.map(box=>[box.name,box.checked]));
  function restoreEnvironment(config){
    for(const box of boxes)box.checked=config?.[box.name]??true;
  }
  function environmentText(config){
    const names=boxes.filter(box=>config[box.name]).map(box=>box.labels[0].textContent.trim());
    return items([names.length?"변경 항목 · "+names.join(", "):"기준 장면 고정 · 작업마다 같은 장면을 반복합니다.","미학습 지시문"]);
  }
  restoreEnvironment();
  el("reset-environment").onclick=()=>{restoreEnvironment();controls();};
  el("mode").onchange=controls;
  group.onchange=controls;
  const tasks=()=>[...el("tasks").querySelectorAll("input:checked")].map(n=>n.value);
  let data,active=false,posting=false,online=false,read,timer,pending,desired,jobId,rows=[],other;
  el("instruction").lang=language;
  function sourceInfo(){
    return data?.sources.find(s=>s.model===el("model").value&&s.source===el("source").value);
  }
  function feedback(message,error=false){
    el("feedback").dataset.error=error;
    text(el("feedback"),message);
  }
  function controls(){
    const source=sourceInfo(), count=tasks().length, per=el("per-task");
    el("environment").hidden=el("environment").disabled=!hard();
    const env=environment();
    const placement=env.object!==env.target?
      " 한쪽 위치를 고정하면 다른 쪽은 새로 배치하므로 같은 시드의 기본 좌표와 달라질 수 있습니다.":"";
    const fixed=!Object.values(env).some(Boolean);
    const prompts=["act","diffusion"].includes(el("model").value)?
      " ACT와 Diffusion Policy는 지시문 대신 작업 번호를 입력받습니다.":"";
    text(el("mode-help"),hard()?
      (fixed?"작업마다 같은 장면을 반복합니다. 학습에 없던 지시문은 유지됩니다."+prompts:
        "선택한 항목만 바뀌며 학습에 없던 지시문은 유지됩니다."+placement):
      "물체와 목표·기준 배치만 바꾸고 기본 지시문을 유지합니다.");
    const ready=!!source&&count>0&&per.validity.valid;
    const blocked=!canSubmit()||posting||!online||data?.busy;
    start.disabled=blocked||!ready;
    text(start,posting?"요청 중":data?.busy?"다른 작업 진행 중":"정책 평가 시작");
    text(el("hash"),source?(source.checkpoint_sha256?"SHA-256 · "+source.checkpoint_sha256:""):
      online?"해당 모델의 학습을 마치면 체크포인트를 선택할 수 있습니다.":"");
    text(el("target"),!count?"작업을 한 가지 이상 선택하세요.":!per.validity.valid?"시행 수는 1~100 사이의 정수로 입력하세요.":
      variants[el("mode").value]+" · "+count+"개 작업 × "+per.valueAsNumber+"회 · 총 "+fmt(count*per.valueAsNumber)+"회");
  }
  function listSources(){
    const choices=data.sources.filter(s=>s.model===el("model").value);
    options(el("source"),choices.length?choices.map(s=>[s.source,s.label||s.source]):[["","체크포인트 없음"]]);
    el("source").disabled=!choices.length;
    controls();
  }
  function choose(cfg,expected){
    const source=data.sources.find(s=>s.model===cfg.model&&s.source===cfg.source);
    if(!source||(expected&&source.checkpoint_sha256!==expected)){
      el("source").value="";
      controls();
      feedback("선택한 체크포인트를 현재 사용할 수 없습니다.",true);
      return;
    }
    el("model").value=cfg.model;listSources();
    el("source").value=cfg.source;
    if(cfg.tasks){
      el("tasks").querySelectorAll("input").forEach(n=>n.checked=cfg.tasks.includes(n.name));
      el("mode").value=cfg.mode||el("variant").value||"easy";
      restoreEnvironment(cfg.environment);
    }
    if(cfg.per_task!=null)el("per-task").value=cfg.per_task;
    controls();
    feedback(cfg.tasks&&!cfg.mode?
      "이전 비교 기록에서 "+variants[el("mode").value]+" 설정만 불러왔습니다.":"선택한 설정을 불러왔습니다.");
  }
  function setup(){
    const first=data.sources[0]?.model;
    options(el("model"),Object.entries(data.models),first);
    for(const [task,name] of Object.entries(data.tasks)){
      const box=node("input"),label=node("label");
      Object.assign(box,{type:"checkbox",name:task,value:task,checked:true});
      label.append(box,name);
      el("tasks").append(label);
    }
  }
  el("model").onchange=listSources;
  form.oninput=controls;
  for(const id of ["all","none"])el(id).onclick=()=>{
    el("tasks").querySelectorAll("input").forEach(n=>n.checked=id==="all");controls();
  };
  const selectedJob=()=>data?.jobs.find(j=>j.id===el("job").value);
  el("reuse").onclick=()=>{const job=selectedJob();if(job)choose(job.config,job.checkpoint_sha256);};
  function summary(job){
    const holder=el("summary"),cfg=job.config;
    const key=JSON.stringify([job.id,cfg.mode,cfg.environment,job.summary]);
    if(holder.dataset.key===key)return;
    holder.dataset.key=key;
    text(el("summary-name"),items([data.models[cfg.model],cfg.source==="baseline"?"기준 모델":cfg.source,
      modeLabel(cfg),cfg.environment?environmentText(cfg.environment):""]));
    const grid=node("table"),head=grid.createTHead().insertRow(),body=grid.createTBody();
    for(const label of ["환경","작업","기록 / 목표","성공","실패","SR","PS","평균 완수 시간"])head.append(node("th",label));
    for(const variant of jobVariants(cfg)){
      const title=variants[variant];
      const total=job.summary?.[variant];
      for(const task of [...cfg.tasks,""]){
        const x=task?total?.tasks?.[task]:total;
        const n=x?.n??0,ok=x?.successes;
        const row=body.insertRow();
        row.dataset.variant=variant;row.dataset.task=task;
        row.append(node("th",title));
        const name=task?data.tasks[task]:"전체";
        if(n){
          const button=node("button",name);
          button.onclick=()=>{
            el("variant").value=variant;el("task").value=task;
            el("seed").value=el("outcome").value="";
            filter(true);
            el("replays").scrollIntoView({block:"start"});
          };
          row.insertCell().append(button);
        }else row.insertCell().textContent=name;
        for(const value of [fmt(n)+" / "+fmt(cfg.per_task*(task?1:cfg.tasks.length)),
          fmt(ok),fmt(Number.isFinite(ok)?n-ok:null),n?percent(x.sr):"—",n?percent(x.ps):"—",
          ok?seconds(x.completion_s):"—"])row.insertCell().textContent=value;
      }
    }
    holder.replaceChildren(grid);
    const causes=el("reasons");
    causes.replaceChildren();
    for(const variant of jobVariants(cfg)){
      const title=variants[variant];
      const counts=Object.entries(job.summary?.[variant]?.reasons||{}).sort((a,b)=>b[1]-a[1]);
      if(!counts.length)continue;
      const line=node("p");
      line.append(node("b",title+" 실패 사유")," · ",
        items(counts.map(([reason,n])=>(reasons[reason]||reason)+" "+fmt(n)+"건")));
      causes.append(line);
    }
    causes.hidden=!causes.childElementCount;
  }
  function selectJob(){
    const job=selectedJob();
    el("progress-box").hidden=el("results").hidden=!job;
    el("empty").hidden=!!job;
    if(!job){player.pause();return;}
    const cfg=job.config,state=job.status||{},worlds=jobVariants(cfg);
    const total=state.total||cfg.tasks.length*worlds.length*cfg.per_task;
    const done=state.done??0;
    const phase=job.verified?"검증 완료":state.phase==="error"?"평가 오류":state.phase==="verify"?"자동 검증 중":
      state.phase==="complete"?"검증 미확인":state.busy?"평가 진행 중":"검증 대기";
    text(el("verified"),phase);
    el("verified").dataset.error=state.phase==="error";
    text(el("state"),state.message);
    text(el("count"),fmt(done)+" / "+fmt(total));
    el("progress").max=total;el("progress").value=done;
    text(el("config"),items([data.models[cfg.model],cfg.source==="baseline"?"기준 모델":cfg.source,
      modeLabel(cfg),cfg.tasks.map(t=>data.tasks[t]).join(", "),(cfg.mode?"작업별 ":"환경별·작업별 ")+fmt(cfg.per_task)+"회",
      cfg.environment?environmentText(cfg.environment):""]));
    text(el("job-hash"),job.checkpoint_sha256?"평가 시점 SHA-256 · "+job.checkpoint_sha256:"");
    const log=el("log"),reset=jobId!==job.id;
    const follow=reset||log.scrollHeight-log.scrollTop-log.clientHeight<24;
    text(log,(job.tail||[]).join("\n")||"실행 로그가 없습니다.");
    if(follow)log.scrollTop=log.scrollHeight;
    jobId=job.id;
    summary(job);
    const all=job.replays||[];
    text(el("coverage"),"기록 "+fmt(all.length)+"건 · 영상 "+fmt(all.filter(r=>localURL(r.video)).length)+"개");
    options(el("task"),[["","전체 작업"],...cfg.tasks.map(k=>[k,data.tasks[k]])]);
    const choices=worlds.map(id=>[id,variants[id]]);
    if(!cfg.mode)choices.unshift(["","전체"]);
    options(el("variant"),choices,reset?choices[0][0]:el("variant").value);
    el("pair").hidden=!!cfg.mode;
    if(reset)for(const id of ["task","outcome","seed"])el(id).value="";
    filter(reset);
  }
  el("job").onchange=selectJob;
  const key=r=>r?[r.variant,r.task,r.seed].join("/"):"";
  function filter(reset=false){
    const previous=reset?"":el("episode").value;
    const variant=el("variant").value,task=el("task").value,outcome=el("outcome").value;
    const search=el("seed").value.trim();
    rows=(selectedJob()?.replays||[]).filter(r=>(!variant||variant===r.variant)&&(!task||task===r.task)&&
      (!outcome||r.success===(outcome==="success"))&&String(r.seed).includes(search));
    options(el("episode"),rows.length?rows.map(r=>[key(r),items([variants[r.variant],data.tasks[r.task],
      fmtSeed(r.seed),r.success?"성공":"실패"])]):[["","기록 없음"]],previous||key(rows[0]));
    el("episode").disabled=!rows.length;
    cue();
  }
  const fmtSeed=seed=>"시드 "+seed;
  function cue(){
    const index=el("episode").selectedIndex,r=rows[index],url=localURL(r?.video);
    el("prev").disabled=index<=0;el("next").disabled=index<0||index>=rows.length-1;
    text(el("instruction"),r?.instruction||"");
    text(el("caption"),r?items([variants[r.variant],data.tasks[r.task],fmtSeed(r.seed),r.success?"성공":"실패",
      "PS "+percent(r.ps),r.success?seconds(r.completion_s):reasons[r.reason]||r.reason]):"");
    text(el("scene"),r?scene(r):"");
    other=r&&!selectedJob().config.mode&&selectedJob().replays.find(x=>x.task===r.task&&x.seed===r.seed&&x.variant!==r.variant);
    el("pair").disabled=!other;
    text(el("pair"),other?"같은 시드 · "+variants[other.variant]:"같은 시드 비교");
    player.hidden=el("download").hidden=!url;
    el("rate").disabled=!url;
    if((player.getAttribute("src")||"")!==url){
      player.pause();
      if(url){player.src=url;player.playbackRate=Number(el("rate").value);el("download").href=url;}
      else{player.removeAttribute("src");player.load();el("download").removeAttribute("href");}
      el("missing").hidden=!!url;
    }
    if(!url){
      el("missing").hidden=false;
      text(el("missing"),r?"저장된 평가 영상이 없습니다.":"조건에 맞는 평가 기록이 없습니다.");
    }
    inspectionRecord(el("record"),r,player);
  }
  function scene(row){
    const pos=xy=>xy?.slice(0,2).map(n=>(1000*n).toFixed(1)).join(", ")+" mm";
    const cfg=selectedJob().config;
    const applied=cfg.mode==="hard"&&(row.environment||cfg.environment);
    return items([applied?environmentText(applied):"",row.pick_xy?"물체 XY "+pos(row.pick_xy):"",row.goal_xy?"목표 XY "+pos(row.goal_xy):"",
      Number.isFinite(row.table_z)?"상판 "+(row.table_z*1000).toFixed(2)+" mm":"",
      row.lighting?.wb_kelvin?"화이트밸런스 "+row.lighting.wb_kelvin+" K":"",
      row.texture?.id,row.obstacle!==undefined?"방해물 "+(row.obstacle?.posts?.length||0)+"개":""]);
  }
  for(const id of ["variant","task","outcome"])el(id).onchange=()=>filter(true);
  el("seed").oninput=()=>filter(true);
  el("episode").onchange=cue;
  for(const [id,inc] of [["prev",-1],["next",1]])el(id).onclick=()=>{el("episode").selectedIndex+=inc;cue();};
  el("pair").onclick=()=>{
    if(!other)return;
    const match=other;
    el("outcome").value="";
    el("variant").value=match.variant;
    filter(true);el("episode").value=key(match);cue();
  };
  el("rate").onchange=()=>player.playbackRate=Number(el("rate").value);
  player.onerror=()=>{
    if(!player.hasAttribute("src"))return;
    el("missing").hidden=false;
    text(el("missing"),"재생 오류가 발생했습니다. MP4를 내려받아 확인하세요.");
  };
  async function request(opts){
    const res=await fetch(api,{cache:"no-store",...opts}),body=await res.json();
    if(!res.ok)throw Error(body.error||"정책 평가 요청이 실패했습니다.");
    return body;
  }
  async function refresh(){
    clearTimeout(timer);read?.abort();
    if(!active||posting)return;
    const current=read=new AbortController();
    try{
      const result=await request({signal:AbortSignal.any([current.signal,AbortSignal.timeout(12000)])});
      if(read!==current||current.signal.aborted)return;
      const first=!data,previous=sourceInfo();
      data=result;
      if(first)setup();
      listSources();
      // A new model can become available while the form is open. Never silently
      // substitute it for a checkpoint the operator has already selected.
      if(previous&&(sourceInfo()?.source!==previous.source||sourceInfo()?.checkpoint_sha256!==previous.checkpoint_sha256)){
        el("source").value="";
        feedback("체크포인트 목록이 변경되었습니다. 평가할 체크포인트를 다시 선택하세요.",true);
      }
      if(pending){choose(pending);pending=null;}
      options(el("job"),data.jobs.length?data.jobs.map(j=>[j.id,items([data.models[j.config.model],modeLabel(j.config),j.id])]):
        [["","기록 없음"]],desired||el("job").value);
      if(el("job").value===desired)desired="";
      el("job").disabled=!data.jobs.length;
      selectJob();
      if(!online&&el("feedback").dataset.loadError==="true"){
        feedback("");delete el("feedback").dataset.loadError;
      }
      online=true;
    }catch(e){
      if(current.signal.aborted)return;
      online=false;
      el("feedback").dataset.loadError="true";
      feedback("상태 조회 실패 · "+e.message+" · 자동으로 다시 연결합니다.",true);
    }finally{
      if(active&&current===read&&!current.signal.aborted){
        controls();
        timer=setTimeout(refresh,document.hidden?10000:data?.busy||desired?2000:5500);
      }
    }
  }
  form.onsubmit=async event=>{
    event.preventDefault();
    if(!canSubmit()||start.disabled||!sourceInfo())return;
    const body={model:el("model").value,source:el("source").value,tasks:tasks(),
      per_task:el("per-task").valueAsNumber};
    body.mode=el("mode").value;
    if(hard())body.environment=environment();
    clearTimeout(timer);read?.abort();posting=true;controls();
    try{
      const result=await request({method:"POST",signal:AbortSignal.timeout(30000),
        headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
      desired=result.id;data.busy=true;
      feedback("평가를 요청했습니다. "+result.id);
      if(active&&matchMedia("(max-width:925px)").matches)el("history").scrollIntoView({block:"start"});
    }catch(e){feedback(e.message+" 실행 기록을 확인하세요.",true);}
    finally{posting=false;controls();refresh();}
  };
  el("refresh").onclick=refresh;
  document.addEventListener("visibilitychange",()=>{if(!document.hidden&&active)refresh();});
  return {
    controls,
    open(){active=true;el("results").hidden=!selectedJob();refresh();},
    close(){
      active=false;clearTimeout(timer);read?.abort();player.pause();
      el("record").querySelector("video")?.pause();el("results").hidden=true;
    },
    select(model,source){pending={model,source};}
  };
}
