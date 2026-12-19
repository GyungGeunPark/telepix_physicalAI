// Manual experiments use their own job API. The reference run and its replays stay mounted.
import {mountEvaluation,inspectionRecord} from "/lab_eval.js";
const paramsURL=new URLSearchParams(location.search);
export const korean=paramsURL.get("lang")!=="en";
const language=korean?"ko":"en", languageName=korean?"한국어":"영어", otherName=korean?"영어":"한국어";
const scope="inspection5_"+language;
export const basePath="/inspection/"+language;
export const otherBase="/inspection/"+(korean?"en":"ko");
const api="/api"+basePath+"/manual";
const byID=id=>document.getElementById(id);
const el=id=>byID("manual-"+id);
const entries=Object.entries;
document.documentElement.dataset.lab=scope;
document.documentElement.dataset.language=language;
document.title=languageName+" 지시문 · 조립·검사 실험실 · TelePIX";
for(const label of document.querySelectorAll("[data-current]"))label.textContent=languageName;
for(const label of document.querySelectorAll("[data-other]"))label.textContent=otherName;
for(const id of ["instruction","manual-instruction"])byID(id).lang=language;
byID("reference-instruction").lang=korean?"en":"ko";
function syncLinks(){
  const url=new URL(location.href);
  url.pathname="/lab";
  url.searchParams.delete("suite");
  for(const code of ["ko","en"]){
    const a=byID("lang-"+code);
    url.searchParams.set("lang",code);
    a.href=url;
    if(code===language)a.setAttribute("aria-current","page");
    else{
      byID("reference-lab").href=url;
      byID("reference-lab").textContent=otherName+" 실험 기록 보기 ↗";
    }
  }
  url.searchParams.set("lang",language);
  url.hash="";
  document.querySelector(".brand").href=url;
}
export function updateHash(hash){
  if(location.hash!==hash)history.pushState(null,"",location.pathname+location.search+hash);
  syncLinks();
}
const phases={queued:"대기 중",starting:"시작 중",planning:"수집 계획",plan:"수집 계획",train:"모델 학습",
  collect:"시범 수집",complete:"완료",error:"오류",paused:"일시정지",running:"진행 중"};
const stages={train:"학습",collect:"수집"};
const names={epochs:"총 에포크",steps:"학습 스텝",batch_size:"배치 크기",lr_base:"기본 학습률",
  lr_lora:"LoRA 학습률",lr_head:"출력 헤드 학습률",rank:"LoRA 랭크",alpha:"LoRA 알파"};
let data, connected=false, posting=false, timer, reading, selected="", desired="", mode="train", playingJob="";
const video=el("video");
const plannerMode=el("planner-mode"), apiKey=el("api-key");
const localLab=["127.0.0.1","localhost"].includes(location.hostname)&&["http:","https:"].includes(location.protocol);
function clearKey(){
  apiKey.value="";
  apiKey.setCustomValidity("");
}
window.addEventListener("pagehide",clearKey);
plannerMode.onchange=()=>{clearKey();controls();};
const drafts={};
function text(node,value) {
  const s=String(value??"");
  if(node.textContent!==s)node.textContent=s;
}
function options(select,items,want=select.value) {
  const signature=JSON.stringify(items);
  if(select.dataset.options!==signature){
    select.dataset.options=signature;
    select.replaceChildren(...items.map(([value,label])=>new Option(label,value)));
  }
  if(select.value!==want && items.some(([value])=>value===want))select.value=want;
}
function notice(message,error=false){
  el("notice").dataset.error=error;
  text(el("notice"),message);
}
function localURL(value){
  if(typeof value!=="string"||!value.startsWith("/"))return "";
  try{
    const u=new URL(value,location.href);
    return u.origin===location.origin?u.href:"";
  }catch{return "";}
}
function tabs(group,change){
  const buttons=[...group.querySelectorAll('[role="tab"]')];
  buttons.forEach((button,i)=>{
    button.onclick=()=>change(button);
    button.onkeydown=e=>{
      const j={ArrowRight:(i+1)%buttons.length,ArrowLeft:(i+buttons.length-1)%buttons.length,
        Home:0,End:buttons.length-1}[e.key];
      if(j===undefined)return;
      e.preventDefault();
      buttons[j].focus();
      buttons[j].click();
    };
  });
  return active=>buttons.forEach(button=>{
    const on=active===button;
    button.setAttribute("aria-selected",on);
    button.tabIndex=on?0:-1;
    byID(button.getAttribute("aria-controls")).hidden=!on;
  });
}
// A deep link may load a manual form before the server has announced its mode.
export let preview;
export const canSubmit=()=>preview===false;
const evaluation=mountEvaluation({scope,language,options,text,localURL,canSubmit});
export function setPreview(value){
  const next=value===true||value===1;
  if(next===preview)return;
  preview=next;
  byID("preview-banner").hidden=!preview;
  el("scope").hidden=preview;
  if(data){
    renderDatasets();
    controls();
  }
  evaluation.controls();
}
const mainTabs=tabs(byID("experiment-tabs"),button=>navigate(button===el("tab")?mode:"baseline"));
const formTabs=tabs(el("mode"),button=>navigate(button.getAttribute("aria-controls").slice("manual-".length)));
function navigate(next){
  const hash=next==="baseline"?(byID("replay-tab").getAttribute("aria-pressed")==="true"?"#replay":""):next==="train"?"#manual":"#manual-"+next;
  updateHash(hash);
  showTab();
}
function showTab(){
  clearKey();
  syncLinks();
  const manual=["#manual","#manual-collect","#manual-train","#manual-evaluate"].includes(location.hash);
  const evaluating=location.hash==="#manual-evaluate";
  mainTabs(manual?el("tab"):byID("baseline-tab"));
  if(manual){
    byID("player").pause();
    byID("inspection-record").querySelector("video")?.pause();
    mode=evaluating?"evaluate":location.hash==="#manual-collect"?"collect":"train";
    formTabs(el(mode+"-tab"));
    el("history").hidden=el("network").hidden=el("notice").hidden=evaluating;
    el("eval-history").hidden=!evaluating;
  }
  if(evaluating)evaluation.open();else evaluation.close();
  if(!manual||evaluating){
    video.pause();
    el("record").querySelector("video")?.pause();
    el("replays").hidden=true;
    clearTimeout(timer);
    reading?.abort();
    return;
  }
  controls();
  if(!posting)refresh();
}
el("eval-from-run").onclick=()=>{
  const job=data.jobs.find(j=>j.id===el("job").value);
  if(!job||job.stage!=="train")return;
  evaluation.select(job.config.model,job.id);
  navigate("evaluate");
};

function params(){
  return Object.fromEntries([...el("params").querySelectorAll("input")].map(n=>[n.name,n.valueAsNumber]));
}
function checkTraining(){
  const values=params(), vla="steps" in values;
  const problem=vla&&values.steps*values.batch_size<250;
  const hint=vla?"스텝 수와 배치 크기의 곱이 250 이상이어야 학습할 수 있습니다.":
    "전체 에포크 중 마지막 20%에서 LoRA를 학습합니다. 최소 1에포크를 적용합니다.";
  text(el("rule"),hint);
  el("rule").dataset.error=problem;
  if(vla)el("param-steps").setCustomValidity(problem?hint:"");
}
function fields(reset=false){
  const model=el("model").value;
  if(reset)delete drafts[model];
  const nodes=entries(data.defaults[model]).map(([key,initial])=>{
    const [min,max,step]=data.limits[model][key];
    const label=document.createElement("label"), input=document.createElement("input"), hint=document.createElement("small");
    Object.assign(input,{type:"number",required:true,name:key,id:"manual-param-"+key,min,max,step,
      value:drafts[model]?.[key]??initial});
    hint.textContent=min+"~"+max+" · 간격 "+step;
    label.append(names[key]||key,input,hint);
    return label;
  });
  el("params").replaceChildren(...nodes);
  checkTraining();
}
el("model").onchange=()=>fields();
el("defaults").onclick=()=>fields(true);
el("params").oninput=e=>{
  (drafts[el("model").value]??={})[e.target.name]=e.target.value;
  checkTraining();
};
function tasks(){
  return [...el("tasks").querySelectorAll("input:checked")].map(n=>n.value);
}
// Jobs created before environment selection used the original Clean sampler.
const environmentDefaults={object:true,target:true,lighting:false,height:false,texture:false,clutter:false};
const labels={object:"물체 배치",target:"목표·기준 배치",lighting:"조명 변화",height:"상판 높이",texture:"배경 질감",clutter:"방해물"};
function environment(){
  return Object.fromEntries([...el("environment").querySelectorAll("input")].map(n=>[n.name,n.checked]));
}
function restoreEnvironment(cfg){
  for(const box of el("environment").querySelectorAll("input"))box.checked=cfg[box.name];
}
function jobEnvironment(job){
  return job?.config?.environment??job?.environment??environmentDefaults;
}
function clean(env){
  return entries(environmentDefaults).every(([key,value])=>env[key]===value);
}
function optionsText(env){
  return entries(labels).filter(([key])=>env[key]).map(([,title])=>title).join(", ")||"없음";
}
el("reset-environment").onclick=()=>{restoreEnvironment(environmentDefaults);controls();};
function plannerControls(ready){
  const available=localLab&&!!data?.planner?.model;
  const active=ready&&available&&mode==="collect"&&!el("panel").hidden;
  const codex=data?.planner?.codex===true;
  plannerMode.disabled=!active;
  plannerMode.querySelector('[value="codex"]').disabled=!codex;
  // If a login expires, do not silently switch the authentication method.
  const useKey=plannerMode.value==="api";
  el("key-label").hidden=!useKey;
  apiKey.disabled=!active||!useKey;
  if(apiKey.disabled)clearKey();
  const valid=/^sk-[a-zA-Z0-9_-]{13,509}$/.test(apiKey.value.trim());
  const invalid=apiKey.value!==""&&!valid;
  const error="sk-로 시작하는 API 키의 길이와 문자를 확인하세요.";
  apiKey.setCustomValidity(invalid?error:"");
  text(el("planner-model"),useKey?data?.planner?.model||"GPT":"GPT-6.3 Astra · ultra");
  const help=el("auth-help");
  help.dataset.error=invalid||(!useKey&&!codex);
  text(help,preview?"미리보기에서는 인증 정보를 입력하거나 수집을 시작할 수 없습니다.":
    !localLab?"수집하려면 이 PC에서 127.0.0.1 또는 localhost로 접속하세요.":
    !connected||!canSubmit()?"실행 환경을 확인하고 있습니다.":
    !available?"서버에서 수집 계획 설정을 확인할 수 없습니다. 서버 버전을 확인하세요.":
    !useKey?(codex?"서버의 Codex 로그인으로 이번 수집을 진행합니다. 계정의 사용 한도가 적용됩니다.":
      "서버에 로그인한 Codex가 없습니다. 다시 로그인하거나 API 키 방식을 선택하세요."):
    invalid?error:"서버는 이번 수집에서만 키를 사용합니다. 키를 저장하지 않으며 전송 즉시 입력란을 비웁니다. 계획을 요청할 때마다 API 요금이 발생할 수 있습니다.");
  return active&&(useKey?valid:codex&&plannerMode.value==="codex");
}
function controls(){
  const ready=canSubmit()&&connected&&!posting&&!data?.busy&&!desired;
  const count=tasks().length, per=el("per-task");
  text(el("target"),!count?"작업을 한 가지 이상 선택하세요.":per.validity.valid?
    count+"개 작업 × "+per.valueAsNumber+"회 · 총 "+count*per.valueAsNumber+"회":"시도 수를 확인하세요.");
  const compatible=clean(environment());
  const full=compatible&&count===5&&per.valueAsNumber===55;
  text(el("training-note"),full?"Clean 시범 275개가 모두 성공하면 학습 데이터로 선택할 수 있습니다.":
    compatible?"일부 작업이나 시범만 수집해도 재생할 수 있습니다. 학습에는 작업 5종에서 각각 55개의 성공 시범이 필요합니다.":
    "이 설정으로 수집한 시범은 재생 전용입니다. 학습하려면 Clean 기본값에서 작업 5종을 각각 55회 수집하세요.");
  el("training-note").dataset.compatible=String(full);
  el("rounds").hidden=per.valueAsNumber!==55||el("batch").valueAsNumber!==55;
  el("collect-start").disabled=!plannerControls(ready)||!count;
  el("train-start").disabled=!ready||!el("dataset").value;
  el("defaults").disabled=!data;
  if(connected){
    el("network").dataset.error=false;
    text(el("network"),posting?"실행을 요청하고 있습니다.":desired?"실행 기록을 기다리고 있습니다.":
      data.busy?"실행 중인 작업이 끝나면 다음 실험을 시작할 수 있습니다.":"");
  }
}
el("collect").oninput=controls;
for(const id of ["all","none"])el(id).onclick=()=>{
  el("tasks").querySelectorAll("input").forEach(n=>n.checked=id==="all");
  controls();
};
function setup(){
  options(el("model"),entries(data.models));
  fields();
  for(const [id,name] of entries(data.tasks)){
    const label=document.createElement("label"), box=document.createElement("input");
    Object.assign(box,{type:"checkbox",value:id,checked:true});
    label.append(box,name);
    el("tasks").append(label);
  }
}

function configureJob(job){
  const cfg=job.config||{};
  let rows=[];
  if(job.stage==="train"){
    rows=[["모델",data.models[cfg.model]],["학습 데이터",cfg.dataset==="baseline"?"기준 시범":cfg.dataset],
      ...entries(cfg.params||{}).map(([k,v])=>[names[k]||k,v])];
  }else if(job.stage==="collect"){
    rows=[["작업",(cfg.tasks||[]).map(k=>data.tasks[k]).join(", ")],["작업별 시도",cfg.per_task],["계획 묶음",cfg.batch],
      ["환경 변화",optionsText(jobEnvironment(job))],
      ...entries(labels).map(([k,title])=>[title,jobEnvironment(job)[k]?"적용":"해제"])];
  }
  el("config").hidden=!rows.length;
  const dl=el("config").querySelector("dl");
  if(dl.dataset.job===job.id)return;
  dl.dataset.job=job.id;
  dl.replaceChildren(...rows.flatMap(([name,value])=>{
    const dt=document.createElement("dt"),dd=document.createElement("dd");
    text(dt,name);text(dd,value);
    return [dt,dd];
  }));
}
function showJob(){
  const job=data.jobs.find(j=>j.id===el("job").value);
  el("empty").hidden=!!job;
  el("status").hidden=!job;
  replay(job);
  if(!job)return;
  const state=job.status||{},result=job.result||{},bad=state.phase==="error";
  const phase=phases[state.phase]||state.phase;
  text(el("phase"),[state.phase===job.stage?null:stages[job.stage],phase].filter(Boolean).join(" · "));
  el("phase").dataset.error=bad;
  text(el("state"),state.message||"");
  const bar=el("progress");
  const done=Number(state.done)||0,total=Number(state.total)||0;
  if(total>0){
    bar.max=total;bar.value=done;
    text(el("count"),done.toLocaleString()+" / "+total.toLocaleString()+" · "+(done*100/total).toFixed(1)+"%");
  }else{
    bar.max=1;
    if(state.busy)bar.removeAttribute("value");else bar.value=state.phase==="complete"?1:0;
    text(el("count"),"");
  }
  configureJob(job);
  el("reuse").hidden=!["train","collect"].includes(job.stage);
  el("reuse").disabled=posting;
  el("message").hidden=state.message===result.message;
  const ready=job.stage==="collect"&&job.dataset_ready===true&&clean(jobEnvironment(job));
  el("dataset-status").hidden=job.stage!=="collect";
  text(el("dataset-status"),ready?"학습 가능 · Clean 시범 275개":
    job.dataset_reason||(state.busy?"수집 진행 중":"재생 전용 · 학습에는 Clean 시범 275개가 필요합니다."));
  const trained=job.stage==="train"&&state.phase==="complete";
  el("eval-from-run").hidden=!trained;
  el("result").hidden=!result.path&&!result.message&&!ready&&!trained;
  text(el("message"),result.message||"");
  el("location").hidden=!result.path;
  text(el("path-label"),job.stage==="train"?"체크포인트 경로":"저장 경로");
  text(el("path"),result.path);
  el("use").hidden=!ready;
  const log=el("log"),tail=(job.tail||[]).join("\n")||"첫 로그를 기다리고 있습니다.";
  const follow=log.dataset.job!==job.id||log.scrollHeight-log.scrollTop-log.clientHeight<24;
  text(log,tail);log.dataset.job=job.id;
  if(follow)log.scrollTop=log.scrollHeight;
}
el("job").onchange=()=>{selected=el("job").value;showJob();};
el("reuse").onclick=()=>{
  const job=data.jobs.find(j=>j.id===el("job").value);
  if(!job)return;
  const cfg=job.config;
  if(job.stage==="train"){
    if(!data.defaults[cfg.model]||![...el("dataset").options].some(o=>o.value===cfg.dataset)){
      notice("현재 사용할 수 없는 모델 또는 수집분입니다.",true);
      return;
    }
    el("model").value=cfg.model;
    el("dataset").value=cfg.dataset;
    drafts[cfg.model]={...cfg.params};
    fields();
  }else if(job.stage==="collect"){
    for(const box of el("tasks").querySelectorAll("input"))box.checked=cfg.tasks.includes(box.value);
    restoreEnvironment(jobEnvironment(job));
    el("per-task").value=cfg.per_task;
    el("batch").value=cfg.batch;
  }else return;
  navigate(job.stage);
  controls();
  notice("이전 실행 설정을 불러왔습니다. 값을 확인한 뒤 시작하세요.",false);
  el(job.stage==="train"?"model":"per-task").focus();
};
el("use").onclick=()=>{
  el("dataset").value=el("job").value;
  navigate("train");
  el("dataset").focus();
};
el("copy").onclick=async()=>{
  try{await navigator.clipboard.writeText(el("path").textContent);text(el("copy"),"복사 완료");}
  catch{
    const selection=getSelection();selection.selectAllChildren(el("path"));text(el("copy"),"선택한 경로 복사");
  }
  setTimeout(()=>text(el("copy"),"경로 복사"),1800);
};

function readings(r){
  el("applied").hidden=!r;
  if(!r)return;
  const env=r.environment??jobEnvironment(data.jobs.find(j=>j.id===playingJob));
  text(el("applied-options"),"시드 "+r.seed+" · 선택한 환경 변화 "+optionsText(env));
  const fixed=(value,suffix="",precision=1)=>Number.isFinite(value)?value.toFixed(precision)+suffix:"—";
  const mm=value=>fixed(value*1000," mm",3);
  const pos=xy=>Array.isArray(xy)&&xy.length>=2&&xy.every(Number.isFinite)
    ? "("+xy.map(n=>fixed(n*1000)).join(", ")+") mm":"—";
  const l=r.lighting||{},texture=r.texture||{};
  const detail=[
    ["물체 XY",pos(r.pick_xy)],["목표 XY",pos(r.goal_xy)],
    ["상판 높이",mm(r.table_z)+" · 기준 편차 "+fixed(r.table_offset_mm," mm",3)],
    ["배경 질감",typeof texture==="string"?texture:(texture.id||"—")+
      (Number.isFinite(texture.uv_rotation_deg)?" · 회전 "+fixed(texture.uv_rotation_deg,"°",0):"")],
    ["화이트밸런스",fixed(l.wb_kelvin," K",0)],
    ["광량 배율",fixed(l.brightness_scale,"×",4)],
    ["주광 · 보조광 세기",fixed(l.key,"",0)+" · "+fixed(l.fill,"",0)],
    ["주광 입사각 · 반사각",fixed(l.key_incidence_deg,"°",2)+" · "+fixed(l.key_reflection_deg,"°",2)],
    ["주광 XYZ",pos(l.key_xyz_m)],["보조광 XYZ",pos(l.fill_xyz_m)],
    ["보조광 입사각 · 반사각",fixed(l.fill_incidence_deg,"°",2)+" · "+fixed(l.fill_reflection_deg,"°",2)]
  ];
  const posts=r.obstacle?.posts||[];
  detail.push(["방해물",r.obstacle===undefined?"—":posts.length+"개"]);
  posts.forEach((p,i)=>detail.push(["방해물 "+(i+1)+" · 중심 XYZ, 크기",
    pos(p.center)+" · "+[p.width_mm,p.depth_mm,p.height_mm].map(n=>fixed(n)).join(" × ")+" mm"]));
  const key=JSON.stringify(detail),list=el("readings");
  if(list.dataset.key===key)return;
  list.dataset.key=key;
  list.replaceChildren(...detail.map(([label,value])=>{
    const group=document.createElement("div"),dt=document.createElement("dt"),dd=document.createElement("dd");
    text(dt,label);text(dd,value);group.append(dt,dd);return group;
  }));
}
let clips=[],filtered=[];
function cue(){
  const index=Number(el("episode").value),r=filtered[index],src=localURL(r?.video);
  el("prev").disabled=!r||index<=0;
  el("next").disabled=!r||index>=filtered.length-1;
  el("download").hidden=video.hidden=!src;
  el("rate").disabled=!src;
  text(el("instruction"),r?.instruction||"");
  inspectionRecord(el("record"),r,video);
  readings(r);
  text(el("caption"),r?[data.tasks[r.task],"시드 "+r.seed,r.success?"성공":"실패",
    Number.isFinite(r.ps)?"PS "+r.ps.toFixed(1)+"%":"",!r.success&&r.reason].filter(Boolean).join(" · "):"");
  if(video.getAttribute("src")!==src){
    if(video.hasAttribute("src")){video.pause();video.removeAttribute("src");video.load();}
    el("download").removeAttribute("href");
    if(src){
      video.src=src;video.playbackRate=Number(el("rate").value);
      el("download").href=src;
    }
    el("missing").hidden=!!src;
  }
  if(!src)text(el("missing"),r?"영상 파일을 찾을 수 없습니다.":clips.length?
    "선택한 조건에 해당하는 기록이 없습니다.":"저장된 영상이 없습니다.");
}
function filterClips(reset=false){
  const prev=reset?null:filtered[Number(el("episode").value)];
  const task=el("task").value,outcome=el("outcome").value;
  const needle=el("seed").value.trim();
  filtered=clips.filter(r=>(!task||r.task===task)&&(!outcome||r.success===(outcome==="success"))&&
    String(r.seed).includes(needle));
  const last=prev?filtered.findIndex(r=>r.seed===prev.seed&&r.task===prev.task):0;
  options(el("episode"),filtered.length?filtered.map((r,i)=>[String(i),
    [data.tasks[r.task],r.seed,r.success?"성공":"실패"].join(" · ")]):[["","기록 없음"]],String(Math.max(last,0)));
  el("episode").disabled=!filtered.length;
  cue();
}
function replay(job){
  const source=job?.stage==="collect"?job:job?.stage==="train"?data.jobs.find(j=>j.id===job.config?.dataset):null;
  el("replays").hidden=!source;
  if(!source){
    inspectionRecord(el("record"),null,video);
    if(playingJob){video.pause();video.removeAttribute("src");video.load();}
    playingJob="";
    return;
  }
  const reset=playingJob!==source.id;
  playingJob=source.id;
  clips=source.replays||[];
  const available=new Set(clips.map(r=>r.task));
  options(el("task"),[["","전체 작업"],...entries(data.tasks).filter(([id])=>available.has(id))],reset?"":el("task").value);
  if(reset)el("outcome").value=el("seed").value="";
  text(el("recording-count"),"기록 "+clips.length+"건 · 영상 "+clips.filter(r=>localURL(r.video)).length+"개");
  filterClips(reset);
}
el("seed").oninput=el("task").onchange=el("outcome").onchange=()=>filterClips(true);
el("episode").onchange=cue;
el("prev").onclick=()=>{el("episode").selectedIndex--;cue();};
el("next").onclick=()=>{el("episode").selectedIndex++;cue();};
el("rate").onchange=()=>video.playbackRate=Number(el("rate").value);
video.onerror=()=>{
  if(video.getAttribute("src")){
    el("missing").hidden=false;
    text(el("missing"),"영상을 재생할 수 없습니다. MP4 파일을 내려받아 확인하세요.");
  }
};
function renderDatasets(){
  if(preview&&!data.baseline_ready){
    options(el("dataset"),[["","학습 데이터 없음"]]);
    el("dataset").disabled=true;
    return;
  }
  el("dataset").disabled=false;
  const complete=data.jobs.filter(j=>j.stage==="collect"&&j.dataset_ready&&clean(jobEnvironment(j)));
  const old=el("dataset").value;
  const datasets=[["baseline",languageName+" 기준 Clean 시범"],...complete.map(j=>[j.id,j.id])];
  options(el("dataset"),datasets);
  if(old&&old!==el("dataset").value){
    el("dataset").selectedIndex=-1;
    notice("선택했던 데이터가 목록에서 사라졌습니다. 학습 데이터를 다시 선택하세요.",true);
  }
}
function render(){
  renderDatasets();
  if(desired){
    if(data.jobs.some(j=>j.id===desired))selected=desired;
    else notice("요청한 실행 기록이 없습니다. 새로고침 후 다시 확인하세요. "+desired,true);
    desired="";
  }
  if(!data.jobs.some(j=>j.id===selected))selected=data.jobs[0]?.id||"";
  options(el("job"),data.jobs.length?data.jobs.map(j=>{
    const model=data.models[j.config?.model];
    return [j.id,[stages[j.stage],model,j.id].filter(Boolean).join(" · ")];
  }):[["","실행 기록 없음"]],selected);
  el("job").disabled=!data.jobs.length;
  showJob();
}
async function request(options={}){
  const res=await fetch(api,{cache:"no-store",...options});
  const body=await res.json();
  if(!res.ok)throw Error(body.error||"서버에서 요청을 처리하지 못했습니다.");
  return body;
}
async function refresh(){
  clearTimeout(timer);
  reading?.abort();
  if(posting||el("panel").hidden||mode==="evaluate")return;
  const current=reading=new AbortController();
  try{
    const next=await request({signal:AbortSignal.any([current.signal,AbortSignal.timeout(10000)])});
    if(current!==reading||current.signal.aborted)return;
    const first=!data;
    data=next;
    if(first)setup();
    render();
    connected=true;
  }catch(error){
    if(current.signal.aborted)return;
    connected=false;
    el("network").dataset.error=true;
    text(el("network"),"상태 조회 실패 · "+error.message+" · 자동으로 다시 연결합니다.");
  }finally{
    if(current===reading&&!current.signal.aborted){
      controls();
      timer=setTimeout(refresh,document.hidden?10000:desired?850:data?.busy?1800:5000);
    }
  }
}
async function start(body){
  if(!canSubmit()||el(body.stage+"-start").disabled)return;
  const headers={"Content-Type":"application/json"};
  if(body.stage==="collect"){
    if(!localLab||mode!=="collect"||el("panel").hidden||plannerMode.disabled)return;
    if(plannerMode.value==="api"){
      if(apiKey.disabled||!apiKey.checkValidity())return;
      headers.Authorization="Bearer "+apiKey.value.trim();
      clearKey();
    }else if(plannerMode.value==="codex"&&data.planner?.codex===true){
      headers["X-Telepix-Planner"]="codex";
    }else return;
  }
  clearTimeout(timer);
  reading?.abort();
  posting=true;controls();notice("");
  try{
    const job=await request({method:"POST",headers,mode:"same-origin",redirect:"error",credentials:"omit",
      body:JSON.stringify(body),signal:AbortSignal.timeout(30000)});
    desired=job.id;
    notice(stages[body.stage]+" 요청을 접수했습니다. "+job.id);
    if(!el("panel").hidden&&window.matchMedia("(max-width:925px)").matches)
      el("history").scrollIntoView({block:"start"});
  }catch(error){
    notice(error.message+" 실행 기록을 확인하세요.",true);
  }finally{
    posting=false;controls();
    refresh();
  }
}
el("train").onsubmit=e=>{
  e.preventDefault();
  start({stage:"train",model:el("model").value,dataset:el("dataset").value,params:params()});
};
el("collect").onsubmit=e=>{
  e.preventDefault();
  start({stage:"collect",tasks:tasks(),per_task:el("per-task").valueAsNumber,batch:el("batch").valueAsNumber,environment:environment()});
};
el("refresh").onclick=refresh;
byID("experiment-tabs").hidden=false;
window.addEventListener("hashchange",showTab);
document.addEventListener("visibilitychange",()=>{if(!document.hidden&&!el("panel").hidden)refresh();});
showTab();
