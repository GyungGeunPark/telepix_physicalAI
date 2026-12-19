// The current language owns execution and playback. The comparison always uses
// matched English and Korean seeds from the comparison endpoint.
import {korean, basePath, otherBase, updateHash, preview, setPreview, canSubmit} from "/lab_manual.js";
import {inspectionRecord,reasons} from "/lab_eval.js";
const apiPath="/api"+basePath, otherApi="/api"+otherBase;
const numeric=(v,n=1)=>Number.isFinite(v)?v.toFixed(n):"—";
const deg=v=>Number.isFinite(v)?numeric(v,2)+"°":"—";
const seconds=v=>Number.isFinite(v)?numeric(v,2)+"초":"—";
const el = id => document.getElementById(id);
const entries = Object.entries, fmt = n => n.toLocaleString("ko-KR");
const items = parts => parts.filter(x => x !== undefined && x !== null && x !== "").join(" · ");
const stamp = t => new Date(t).toLocaleTimeString("ko-KR", {hour12:false});
function duration(x) {
  return "완수 평균 "+seconds(x.mean_completion_s)+(x.timed!==x.ok ? " ("+x.timed+"/"+x.ok+"건)" : "");
}
function metadata(row) {
  const l=row.lighting || {};
  return [l.wb_kelvin && "화이트밸런스 "+l.wb_kelvin+" K",
          l.brightness_scale!=null && "밝기 "+numeric(l.brightness_scale,4)+"×",
          l.key_reflection_deg!=null && "탁상 기준 주광 반사각 "+deg(l.key_reflection_deg),
          row.first_obstacle_step!=null && "첫 접촉 "+row.first_obstacle_step+"스텝"]
          .filter(Boolean).join(" · ");
}
function node(tag, content) {
  const result = document.createElement(tag);
  if (content !== undefined) result.textContent = content;
  return result;
}
async function request(url, options) {
  const response = await fetch(url, {signal:AbortSignal.timeout(10000), ...options});
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "실험 서버 응답을 확인해 주세요.");
  return result;
}
const phases = {collect:"시범 수집", train:"모델 학습", evaluate:"정책 평가", eval:"정책 평가",
  panel:"평가 장면 준비", verify:"기록 검증", report:"보고서 작성", compare:"한영 비교 보고서", done:"실험 완료",
  complete:"실험 완료", error:"실행 오류", failed:"실행 오류", paused:"일시정지"};
let languageData, status, online = false, launching = false, replay = false, view = "easy";
let scoreLevel = "", viewPinned = false, ledgerKey = "", lastStamp = "", replayKey = "", replaySelection = "", serial = 0, records = [];
const directions = ["→ 오른쪽", "↗ 오른쪽 위", "↑ 위쪽", "↖ 왼쪽 위",
                    "← 왼쪽", "↙ 왼쪽 아래", "↓ 아래쪽", "↘ 오른쪽 아래"];
function setup(d) {
  directions.forEach((label,i)=>el("heading").add(new Option(label,i)));
  el("stage").replaceChildren();
  for(const [task,label] of entries(d.tasks)) el("language-task").add(new Option(label,task));
  el("language-task").onchange=el("language-variant").onchange=()=>languages(languageData);
  for (const [id,labels] of [["stage",d.stages],["condition",{...d.populations,...d.variants}],["source",d.models],["task",d.tasks]]) {
    for (const [k,v] of entries(labels)) el(id).add(new Option(v,k));
  }
  el("branch").add(new Option("Easy와 Hard 모두",""));
  for (const [id,title] of entries(d.variants)) {
    el("branch").add(new Option(title,id));
    const b=node("button",title);
    b.dataset.variant=id;
    b.onclick=()=>{view=id;scoreLevel="";viewPinned=true;updateTables();};
    el("conditions").append(b);
  }
  for (const count of ["",...d.clutter_counts.filter(n=>n>0).map(String)]) {
    const label=count ? count+"개" : "전체";
    if(count) el("level").add(new Option(label,count));
    const b=node("button",label);
    b.dataset.level=count;
    b.onclick=()=>{scoreLevel=count;viewPinned=true;updateTables();};
    el("levels").append(b);
  }
}
function controls() {
  const subset=el("stage").value==="evaluate";
  el("branch").disabled=!subset;
  if(!subset) el("branch").value="";
  const paired=el("stage").value==="compare";
  el("analysis-note").hidden=!paired;
  el("analysis-note").textContent=paired && !status?.can_compare
    ?"영어와 한국어에서 모두 검증과 보고서 작성을 마친 후 실행할 수 있습니다."
    :"같은 시드의 한영 결과와 검사 명령을 대조합니다. 원본 점수는 그대로 보존합니다.";
  el("start").disabled = !canSubmit() || !online || status?.occupied || launching || (paired && !status?.can_compare);
  el("start").textContent = launching ? "요청 중" : status?.occupied ? "진행 중" : "시작";
}
el("stage").onchange = controls;
el("launch").onsubmit = async event => {
  event.preventDefault();
  if (!canSubmit() || el("start").disabled) return;
  const body = {stage:el("stage").value};
  if (el("branch").value) body.variant = el("branch").value;
  launching = true; controls();
  const feedback = el("feedback");
  try {
    const job = await request(apiPath, {method:"POST", headers:{"Content-Type":"application/json"},
                                            body:JSON.stringify(body)});
    feedback.dataset.error = "false";
    feedback.textContent = status.stages[job.stage] + " 요청을 보냈습니다.";
    status.occupied = true;
  } catch(e) {
    feedback.dataset.error = "true"; feedback.textContent = e.message;
  } finally { launching = false; controls(); }
};
const validXY = xy => Array.isArray(xy) && xy.length >= 2 && xy.slice(0,2).every(Number.isFinite);
const mm = v => (1000*v).toFixed(1);
const labelXY = xy => validXY(xy) ? xy.slice(0,2).map(mm).join(", ")+" mm" : "—";
const gap = (a,b) => Math.hypot(a[0]-b[0],a[1]-b[1]);
function heading(row) {
  if (Number.isInteger(row.direction) && directions[row.direction]) return row.direction;
  const pick=row.pick_xy, goal=row.goal_xy;
  if (!validXY(pick) || !validXY(goal)) return null;
  return (Math.round(Math.atan2(goal[1]-pick[1],goal[0]-pick[0])*4/Math.PI)+8)%8;
}
function showReference(reference){
  const link=el("reference-video");
  el("paired-recording").hidden=!reference;
  link.hidden=!reference?.video;
  if(reference?.video)link.href=reference.video;else link.removeAttribute("href");
  if(reference){
    el("reference-instruction").textContent=reference.instruction||"—";
    el("reference-result").textContent=items([
      reference.success==null?"":reference.success?"성공":"실패",
      Number.isFinite(reference.ps)?"PS "+reference.ps.toFixed(1)+"%":"",
      Number.isFinite(reference.completion_s)?reference.completion_s.toFixed(2)+"초":""
    ])||"—";
  }
}
// Fetch one matching paired ledger per active task and policy. Never display a
// previous frame's reference when the collector switches tasks, seeds or models.
let liveReference;
function pairLive(r,source){
  if(!r.task||!r.variant||!source||!Number.isInteger(r.seed))return;
  const key=new URLSearchParams({variant:r.variant,source,task:r.task}).toString();
  const match=(ledger,row)=>{
    const ref=ledger?.get(row.seed);
    return ref?.instruction_id===row.instruction_id?ref:null;
  };
  if(liveReference?.key===key){
    liveReference.seed=r.seed;
    liveReference.instruction_id=r.instruction_id;
    return match(liveReference.rows,r);
  }
  const next=liveReference={key,seed:r.seed,instruction_id:r.instruction_id};
  request(otherApi+"/replays?"+key).then(({rows})=>{
    if(next!==liveReference)return;
    next.rows=new Map(rows.map(row=>[row.seed,row]));
    if(!replay&&!el("layout").hidden&&el("layout").dataset.seed===String(next.seed))
      showReference(match(next.rows,next));
  }).catch(()=>{
    if(next===liveReference)liveReference=undefined;
  });
}
function layout(row) {
  const box=el("layout"), guard=row?.obstacle;
  showReference(row?.counterpart);
  inspectionRecord(el("inspection-record"),replay?row:null,player);
  box.hidden = !row || !validXY(row.pick_xy) || !validXY(row.goal_xy);
  el("measurements").hidden=el("context").hidden=box.hidden;
  if (box.hidden) {
    delete box.dataset.seed;
    delete box.dataset.guard;
    return;
  }
  const pick=row.pick_xy, goal=row.goal_xy;
  box.dataset.seed=row.seed;
  box.dataset.guard=!!guard;
  el("direction").textContent=directions[heading(row)];
  el("distance").textContent="목표까지 직선 "+mm(gap(pick,goal))+" mm";
  el("pick").textContent=labelXY(pick);
  el("goal").textContent=labelXY(goal);
  // One SVG unit is 1 mm. The 500 mm square is centred at (540, 0),
  // leaving space around layouts with X 375–705 mm and Y ±213 mm.
  const x=xy=>250+1000*xy[0]-540, y=xy=>250-1000*xy[1];
  el("plan-title").textContent=items(["시드 "+row.seed+"의 작업대 초기 배치", "물체 "+labelXY(pick),
    "목표 "+labelXY(goal),
    guard ? "방해 소품 "+guard.posts.length+"개" : "방해 소품 없음", "오른쪽 +X, 위쪽 +Y"]);
  for (const [id,xy] of [["object",pick],["target",goal]]) {
    const point=el(id);
    point.setAttribute("cx",x(xy));
    point.setAttribute("cy",y(xy));
  }
  const l=row.lighting||{}, posts=guard?.posts||[], texture=row.texture||{};
  const num=(v,n=1)=>Number.isFinite(v)?v.toFixed(n):"—";
  const angle=v=>num(v,2)+"°";
  const xyz=p=>Array.isArray(p) ? p.map(mm).join(", "):"—";
  el("instruction").textContent=row.instruction||"—";
  const delta=row.table_offset_mm;
  el("table-z").textContent=Number.isFinite(row.table_z)
    ? num(row.table_z*1000,3)+" mm ("+(delta>0?"+":"")+num(delta,3)+" mm)" : "—";
  el("texture").textContent=items([texture.id??"—",texture.uv_rotation_deg!=null?angle(texture.uv_rotation_deg):"",
    texture.uv_offset ? "UV "+texture.uv_offset.map(v=>num(v,3)).join(", "):""]);
  el("level-name").textContent=row.variant==="clean"?"Clean 시범":status.variants[row.variant]||"평가 장면";
  el("level-hint").textContent=row.obstacle_contact===true?"소품 접촉":"";
  el("post-count").textContent=posts.length+"개";
  el("completion").textContent=row.success===false?"실패":Number.isFinite(row.completion_s)?num(row.completion_s,2)+"초":"—";
  el("tcp-row").hidden=!row.success||!Number.isFinite(row.tcp_mean_mm_s);
  el("tcp-speed").textContent=num(row.tcp_mean_mm_s,2)+" mm/s";
  el("delta").textContent="ΔX "+mm(goal[0]-pick[0])+" · ΔY "+mm(goal[1]-pick[1])+" mm";
  const names={case:"케이스",pack:"팩",block:"블록"};
  el("guard-map").replaceChildren(...posts.map((p,i)=>{
    const rect=document.createElementNS("http://www.w3.org/2000/svg","rect");
    for(const [k,v] of entries({x:x(p.center)-p.width_mm/2,y:y(p.center)-p.depth_mm/2,
      width:p.width_mm,height:p.depth_mm,rx:3}))rect.setAttribute(k,v);
    const title=document.createElementNS(rect.namespaceURI,"title");
    title.textContent=(i+1)+" "+(names[p.kind]||p.kind)+" · "+xyz(p.center)+" mm";
    rect.append(title);
    return rect;
  }));
  el("guard-measure").hidden=!posts.length;
  el("guard-summary").textContent=posts.length+"개 · 단위 mm";
  el("guard-table").replaceChildren(table(["소품","중심 X, Y, Z","X폭","Y폭","높이"],
    posts.map((p,i)=>[String(i+1)+" "+(names[p.kind]||p.kind),xyz(p.center),p.width_mm,p.depth_mm,p.height_mm].map(String))));
  el("lights").replaceChildren(table(["광원","중심 X, Y, Z (mm)","방위각","입사·반사각¹","USD 광원 세기"],
    [["key","주광"],["fill","보조광"]].map(([k,title])=>[title,xyz(l[k+"_xyz_m"]),angle(l[k+"_azimuth_deg"]),
      angle(l[k+"_incidence_deg"]),num(l[k],0)])));
  el("lighting-summary").textContent="색온도 "+num(l.kelvin,0)+" K · 환경광 "+num(l.dome,0);
  el("angle-note").textContent="¹ 조준점 ("+xyz(l.target_xyz_m)+" mm)의 수직선 기준 이론값입니다. 광원 세기는 시뮬레이터의 설정값입니다.";
}
function placeholder(waiting, hint) {
  el("placeholder").hidden = !waiting;
  el("waiting").textContent = waiting || "";
  el("hint").textContent = hint || "";
}
// The file writer may be processing a different condition from the renderer.
// Both sides of the video must name the same displayed scene.
function sceneLabel(variant,source,task,seed) {
  return items([status.variants[variant]||status.populations[variant], source==="demo" ? "전문가 시범" : status.models[source],
    status.tasks[task], seed!=null ? "시드 "+seed : ""]);
}
function sceneTitle(title, label="") {
  el("phase").textContent=title;
  el("action").textContent=label;
}
function waiting(title, hint) {
  sceneTitle(title);
  el("frame-info").textContent=el("optics").textContent="";
  layout(null);
  placeholder(title,hint);
}
function showLive() {
  if (replay || !status) return;
  const d=status, frame=el("frame");
  if (!d.frame) {
    frame.hidden=true;
    lastStamp="";
    if(preview) waiting("실시간 영상 없음","미리보기에서는 시뮬레이터와 카메라를 실행하지 않습니다.");
    else waiting("카메라 대기 중","첫 장면이 도착하면 세 카메라 영상을 함께 표시합니다.");
    return;
  }
  if (lastStamp!==d.frame) {
    lastStamp=d.frame;
    frame.onload=()=>{
      if (!replay && lastStamp===d.frame) liveCaption(d);
    };
    frame.src=basePath+"/live.jpg?v="+lastStamp;
  }
  if (frame.complete && frame.naturalWidth) liveCaption(d);
  else if (frame.hidden) waiting("카메라 연결 중","새 장면을 기다리고 있습니다.");
}
function liveCaption(d) {
  const r=d.live;
  const fresh=d.busy && ["collect","evaluate","eval","panel"].includes(d.state.phase) &&
    Date.now()-Number(d.frame)/1e6<15000;
  const source=r.model || (r.label==="EXPERT" ? "demo" : r.label);
  const label=sceneLabel(r.variant,source,r.task,r.seed);
  el("frame").hidden=false;
  placeholder("");
  sceneTitle(fresh ? (source==="demo" ? "시범 수집" : "정책 평가") : "최근 장면",label || "장면 정보 대기 중");
  el("frame-info").textContent=items([fresh ? "실시간" : "최근 장면",label,r.step!=null ? r.step+"스텝" : ""]);
  el("optics").textContent=metadata(r);
  layout({...r,counterpart:pairLive(r,source)});
}
el("frame").onerror=()=>{
  lastStamp=""; el("frame").hidden=true;
  if (!replay) waiting("카메라 연결 확인 중","잠시 후 다시 연결합니다.");
};
function setMode(next,remember=true) {
  if(remember)updateHash(next?"#replay":"#live");
  replay = next;
  showRotation();
  inspectionRecord(el("inspection-record"),null,player);
  el("live-tab").setAttribute("aria-pressed",!next);
  el("replay-tab").setAttribute("aria-pressed",next);
  el("picker").hidden = !next; el("engine").hidden = next; el("frame").hidden = true;
  if (next) { replaySelection=replayKey=""; readEpisodes(); }
  else {
    ++serial; player.pause(); player.hidden = true; el("tools").hidden = true;
    showLive();
  }
}
el("live-tab").onclick = () => setMode(false);
el("replay-tab").onclick = () => setMode(true);
const player = el("player");
function restoreView(){
  if(location.hash==="#replay"||location.hash==="#live")setMode(location.hash==="#replay",false);
}
window.addEventListener("hashchange",restoreView);
restoreView();
function cue() {
  const entry = records[el("episode").selectedIndex];
  el("prev").disabled = !entry || el("episode").selectedIndex < 1;
  el("next").disabled = !entry || el("episode").selectedIndex >= records.length-1;
  const link = entry?.video;
  el("tools").hidden = player.hidden = !link;
  if (!link) {
    player.pause();
    el("download").removeAttribute("href");
    if(preview&&!entry) placeholder("저장된 영상 없음","미리보기에는 실험 녹화가 포함되지 않았습니다.");
    else placeholder(entry ? "영상 파일을 찾을 수 없습니다." : "해당 기록이 없습니다.", "다른 실험 조건이나 태스크를 선택해 주세요.");
  } else {
    placeholder("");
    if (link !== player.getAttribute("src")) {
      player.pause(); player.src = link; player.load(); player.playbackRate = Number(el("rate").value);
    }
    el("download").href = link;
  }
  const label=entry ? sceneLabel(el("condition").value,el("source").value,el("task").value,entry.seed) : "";
  sceneTitle(!entry ? "리플레이 대기" : link ? "리플레이" : "영상 없음",label);
  el("frame-info").textContent = entry ? items([label,

    entry.split==="train" ? "학습용" : entry.split==="val" ? "검증용" : "",
    entry.ps != null ? "PS " + entry.ps.toFixed(1)+"%" : "",entry.success === false ? "실패" : "성공",
    entry.first_success_step != null ? "최초 달성 " + entry.first_success_step + "스텝" : "",
    entry.success === false ? (reasons[entry.reason] || entry.reason) : ""]) : "";
  el("optics").textContent = entry ? metadata(entry) : "";
  layout(entry);
}
player.onerror = () => { if (replay) el("frame-info").textContent = "영상 재생 오류가 발생했습니다. MP4 파일을 내려받아 확인해 주세요."; };
el("rate").onchange = () => {player.playbackRate = Number(el("rate").value);};
el("episode").onchange = cue;
for (const [id,dir] of [["prev",-1],["next",1]]) el(id).onclick = () => {
  if (!el(id).disabled) {el("episode").selectedIndex += dir; cue();}
};
async function readEpisodes() {
  if (!replay || !status) return;
  const variant = el("condition").value, task = el("task").value;
  el("level").disabled=variant!=="hard";
  if (variant!=="hard") el("level").value="";
  const isDemo=variant==="clean", sourceSelect=el("source");
  for (const option of sourceSelect.options) option.disabled=option.hidden=(option.value==="demo")!==isDemo;
  if (isDemo) sourceSelect.value="demo";
  else if (!status.models[sourceSelect.value]) sourceSelect.value=Object.keys(status.models)[0];
  sourceSelect.disabled=isDemo;
  const source = el("source").value;
  const outcome=el("outcome");
  if (outcome.dataset.mode!==String(isDemo)) {
    outcome.dataset.mode=String(isDemo);
    el("outcome-label").textContent=isDemo ? "시범 분할" : "결과";
    outcome.replaceChildren(new Option("전체",""),...(
      isDemo ? [new Option("학습용","train"),new Option("검증용","val")] :
               [new Option("성공","success"),new Option("실패","failure")]));
  }
  const filter = el("outcome").value, direction=el("heading").value;
  const progress = status.progress[variant];
  const count = source==="demo" ? progress.demos[task] : progress.matrix[source][task].n;
  const query = new URLSearchParams({variant,source,task});
  if (el("level").value) query.set("level",el("level").value);
  const selection = [query,filter,direction].join("|");
  const key = selection+"|"+count;
  if (replayKey === key) return;
  const ticket = ++serial, previous = el("episode").value;
  if (selection!==replaySelection) {
    replaySelection=selection;
    player.pause();
    player.hidden=el("tools").hidden=true;
    el("episode").disabled=el("prev").disabled=el("next").disabled=true;
    el("episode").replaceChildren(new Option("불러오는 중",""));
    el("download").removeAttribute("href");
    waiting("리플레이 준비 중","선택한 기록을 불러오고 있습니다.");
  }
  replayKey = key;
  try {
    const [primary,other]=await Promise.all([
      request(apiPath+"/replays?"+query),
      request(otherApi+"/replays?"+query).catch(()=>null)
    ]);
    if (ticket !== serial || !replay) return;
    const bySeed=new Map(other?.rows.map(r=>[r.seed,r]));
    const rows=primary.rows.map(r=>{
      const match=bySeed.get(r.seed);
      const counterpart=match?.instruction_id===r.instruction_id?match:null;
      return {...r,counterpart};
    });
    records = rows.filter(r=>(!filter || (isDemo ? r.split===filter : r.success === (filter==="success"))) &&
      (direction==="" || heading(r)===Number(direction)));
    const select = el("episode");
    select.replaceChildren(...records.map(r=>new Option(items(["시드 "+r.seed, r.level ? "소품 "+r.level+"개" : "",
      isDemo ? (r.split==="val" ? "검증용" : "학습용") : (r.success ? "성공" : "실패"), !r.video ? "영상 없음" : ""]),r.seed)));
    select.disabled = !records.length;
    if (!records.length) select.add(new Option("기록 없음",""));
    if (records.some(r=>String(r.seed)===previous)) select.value=previous;
    cue();
  } catch(e) {
    if(ticket===serial && replay) {
      replayKey = ""; records=[]; el("episode").replaceChildren(); cue();
      placeholder("기록을 불러오지 못했습니다.",e.message);
    }
  }
}
for (const id of ["source","condition","task","heading","level","outcome"]) el(id).onchange = readEpisodes;
function selectReplay(variant, source, task, level="") {
  el("level").value = level; el("heading").value = "";
  el("condition").value = variant; el("source").value = source; el("task").value = task;
  el("outcome").value = ""; el("episode").value = ""; setMode(true);
  el("monitor").scrollIntoView({block:"start"});
}
function table(cols,rows) {
  const table = node("table"), head = table.createTHead().insertRow(), body=table.createTBody();
  for (const col of cols) head.append(node("th",col));
  for (const values of rows) {
    const row = body.insertRow(); row.append(node("th",values[0]));
    for (const v of values.slice(1)) row.insertCell().append(v);
  }
  return table;
}
function showRotation() {
  el("rotation").hidden = replay || !["evaluate","eval","complete"].includes(status?.state.phase);
}
function combineScores(groups) {
  // Ledger counts include failures. Never derive scores from video availability or filtered replays.
  let n=0, ok=0, sum=0, timed=0, seconds=0;
  for (const x of groups) {
    n+=x.n; ok+=x.ok;
    sum+=(x.ps??0)*x.n;
    timed+=x.timed??0;
    seconds+=(x.mean_completion_s??0)*(x.timed??0);
  }
  return {n,ok,ps:n ? sum/n : null,sr:n ? 100*ok/n : null,timed,mean_completion_s:timed ? seconds/timed : null};
}
const percent = x => x==null ? "—" : x.toFixed(1)+"%";
function pendingLabel(n, target) {
  if (preview&&!n) return "기록 없음";
  if (n>=target) return "평가 완료";
  if (["error","failed","paused"].includes(status.state.phase)) return "미완료";
  return n || ["evaluate","eval"].includes(status.state.phase) ? "진행 중" : "평가 대기";
}
function failures(x) {
  const text=node("span","실패 "+fmt(x.n-x.ok));
  if (x.n>x.ok) text.className="fail-count";
  return text;
}
function comparison(d) {
  const n=Object.keys(d.models).length*Object.keys(d.tasks).length*d.evaluations_per_task;
  const values=[];
  const panels=entries(d.variants).map(([id,label])=>{
    const x=combineScores(Object.values(d.progress[id].matrix).flatMap(Object.values));
    const panel=node("div"), title=node("div"), scores=node("div");
    panel.dataset.variant=id;
    title.append(node("strong",label),node("span",pendingLabel(x.n,n)),node("span",fmt(x.n)+"/"+fmt(n)+"회"));
    scores.append(node("span","완수 "+fmt(x.ok)),failures(x),node("b","SR "+percent(x.sr)),
      node("span","PS "+percent(x.ps)),node("span",duration(x)));
    panel.append(title,scores);
    values.push(x.n);
    return panel;
  });
  el("comparison").replaceChildren(...panels);
  return values;
}
function languages(d) {
  if(!d?.english?.progress){
    el("language-table").replaceChildren();
    el("language-note").textContent="한영 비교 자료를 불러올 수 없습니다. 다음 갱신 때 다시 시도합니다.";
    return;
  }
  const variant=el("language-variant").value,task=el("language-task").value;
  const variants=variant?[variant]:Object.keys(d.variants),tasks=task?[task]:Object.keys(d.tasks);
  const reference=d.english.progress;
  const two=new Intl.NumberFormat("ko-KR",{minimumFractionDigits:2,maximumFractionDigits:2});
  const score=n=>n==null?"—":two.format(n)+"%";
  const count=x=>x.n?fmt(x.ok)+" / "+fmt(x.n):"—";
  const diff=(ko,en,matched)=>{
    if(!matched)return "—";
    const points=Number(two.format(ko-en));
    const cell=node("span",(points>0?"+":"")+two.format(points||0)+"%p");
    cell.className=points<0?"loss":points>0?"gain":"";
    return cell;
  };
  const rows=[...entries(d.models),["","전체"]].map(([m,title])=>{
    const models=m?[m]:Object.keys(d.models);
    const groups=p=>variants.flatMap(v=>models.flatMap(model=>tasks.map(t=>p[v].matrix[model][t])));
    const baseline=groups(reference),en=combineScores(baseline),ko=combineScores(groups(d.progress));
    const matched=baseline.every(x=>x.aligned);
    return [title,count(en),score(en.sr),score(en.ps),count(ko),score(ko.sr),score(ko.ps),
      diff(ko.sr,en.sr,matched),diff(ko.ps,en.ps,matched)];
  });
  const grid=table(["모델","영어 성공 / 시행","영어 SR","영어 PS","한국어 성공 / 시행","한국어 SR","한국어 PS","SR 차이","PS 차이"],rows);
  el("language-table").replaceChildren(grid);
  el("language-note").textContent=items([variant?d.variants[variant]:"Easy와 Hard 합산",
    task?d.tasks[task]:"전체 작업","언어별 모델당 "+fmt(variants.length*tasks.length*d.evaluations_per_task)+"회 예정",
    "진행 중에는 기록된 시행까지의 점수입니다."]);
}
function meter(key,number,n,total,detail) {
  const bar=el(key+"-progress");
  bar.max=total;bar.value=n;
  el(number).textContent=fmt(n);
  el(key+"-goal").textContent=fmt(total);
  el(key+"-detail").replaceChildren(node("span",detail),node("b",percent(100*n/total)));
}
function updateTables() {
  const d=status, p=d.progress, c=p.clean;
  const key=JSON.stringify([preview,p,languageData?.english,languageData?.progress,view,scoreLevel,d.state.task,d.busy,d.state.phase]);
  if(key===ledgerKey)return;
  ledgerKey=key;
  languages(languageData);
  const models=Object.keys(d.models).length, tasks=Object.keys(d.tasks).length;
  const stages=entries(d.variants);
  const total=tasks*d.evaluations_per_task;
  const [easy,hard]=comparison(d);
  const split=part=>fmt(c.splits[part]??0)+"/"+fmt(d.demo_plan[part]*tasks);
  meter("demo","demos",Object.values(c.demos).reduce((a,b)=>a+b,0),tasks*d.demos_per_task,
    "학습 "+split("train")+" · 검증 "+split("val"));
  meter("train","trained",c.trained.length,models,"Clean · 한 모델씩 학습");
  meter("trial","trials",easy+hard,2*total*models,"Easy "+fmt(easy)+" · Hard "+fmt(hard));
  el("counts-note").textContent="작업당 학습 "+d.demo_plan.train+"개 · 검증 "+d.demo_plan.val+"개";
  const counts=entries(d.tasks).map(([task,label])=>{
    const n=c.demos[task];
    const cell=node("button"),bar=node("progress");
    bar.max=d.demos_per_task;bar.value=n;
    cell.disabled=!n;cell.title=label+" Clean 시범";
    cell.append(bar,node("b",n),node("span","/ "+d.demos_per_task));
    cell.onclick=()=>selectReplay("clean","demo",task);
    const counts=stages.map(([v])=>Object.values(p[v].matrix).reduce((n,r)=>n+r[task].n,0));
    return [label,cell,...counts.map(n=>node("span",n+" / "+d.evaluations_per_task*models))];
  });
  el("counts").replaceChildren(table(["작업","Clean 시범","Easy 평가","Hard 평가"],counts));
  el("trained-list").replaceChildren(...entries(d.models).map(([m,title])=>{
    const item=node("span",title+" · "+(c.trained.includes(m)?"완료":d.busy&&d.state.phase==="train"&&d.state.model===m?"학습 중":"대기"));
    item.dataset.ready=c.trained.includes(m);
    return item;
  }));
  for (const b of el("conditions").children) b.setAttribute("aria-pressed",b.dataset.variant===view);
  for (const b of el("levels").children) b.setAttribute("aria-pressed",b.dataset.level===scoreLevel);
  el("levels").hidden=view!=="hard";
  el("evaluation-description").textContent=view==="easy"?"Clean 학습 조건에서 새 배치로 평가합니다.":
    "같은 학습 모델로 방해 소품·조명·탁자 높이·상판 질감과 지시문 변화에 대응하는지 평가합니다.";
  el("level-note").textContent=scoreLevel ? "방해 소품 "+scoreLevel+"개인 시행만 표시합니다." :
    "모델·작업당 "+d.evaluations_per_task+"회 · 실패 포함";
  function result(x,m,task) {
    if(preview&&!x.n)return node("div","평가 기록 없음");
    const goal=task?d.evaluations_per_task:total;
    const box=node(task&&x.n ? "button" : "div"),counts=node("span","완수 ("+x.ok+"/"+x.n+") · ");
    counts.append(failures(x));
    box.append(node("b","SR "+percent(x.sr)+" · PS "+percent(x.ps)),counts,node("small",duration(x)));
    if(!scoreLevel&&x.n<goal) box.append(node("small",(c.trained.includes(m)?pendingLabel(x.n,goal):"학습 대기")+" · "+x.n+"/"+goal+"회"));
    if(task&&x.n)box.onclick=()=>selectReplay(view,m,task,scoreLevel);
    return box;
  }
  const scores=entries(d.models).map(([m,title])=>{
    const groups=entries(p[view].matrix[m]).map(([t,item])=>[t,scoreLevel ? item.clutter[scoreLevel] : item]);
    return [title,...groups.map(([t,x])=>result(x,m,t)),result(combineScores(groups.map(([,x])=>x)),m)];
  });
  el("matrix").replaceChildren(table(["모델",...Object.values(d.tasks),"전체 작업"],scores));
  const gaps=entries(d.models).map(([m,title])=>{
    const [e,h]=stages.map(([v])=>combineScores(Object.values(p[v].matrix[m])));
    const diff=e.n===total&&h.n===total?h.sr-e.sr:null;
    return [title,percent(e.sr),percent(h.sr),diff===null?"대기":(diff>0?"+":"")+diff.toFixed(2)+"%p"];
  });
  el("gap-table").replaceChildren(table(["모델","Easy SR","Hard SR","차이"],gaps));
}
function log(id,text) {
  const box=el(id);
  if (box.textContent===text) return;
  const follow=box.scrollHeight-box.clientHeight-box.scrollTop<24;
  box.textContent=text;
  if(follow) box.scrollTop=box.scrollHeight;
}
function inspectComparison(ko,en){
  if(!ko||!en)return null;
  const reference={};
  for(const v of Object.keys(ko.variants)){
    const matrix={};
    for(const m of Object.keys(ko.models)){
      matrix[m]={};
      for(const task of Object.keys(ko.tasks)){
        const a=en.progress[v].matrix[m][task],b=ko.progress[v].matrix[m][task];
        // A count alone does not establish that both ledgers contain the planned seeds.
        const complete=x=>x.seeds_complete===true||x.aligned===true;
        matrix[m][task]={...a,aligned:complete(a)&&complete(b)&&a.n===b.n&&b.n===ko.evaluations_per_task};
      }
    }
    reference[v]={matrix};
  }
  return {...ko,english:{progress:reference}};
}
async function refresh() {
  try {
    const [d,comparison]=await Promise.all([request(apiPath),
      request(otherApi).catch(()=>null)]);
    setPreview(d.preview);
    languageData=inspectComparison(korean?d:comparison,korean?comparison:d);
    if (!status) setup(d);
    status=d;
    const s=d.state;
    if (!viewPinned && d.variants[s.variant] && ["evaluate","eval"].includes(s.phase)) {
      view=s.variant; viewPinned=true;
    }
    el("connection").dataset.on = preview ? "preview" : d.busy ? "run" : "idle";
    el("connection").textContent=preview?"읽기 전용":d.busy?"실험 진행 중":d.occupied?"작업 실행 중":"서버 연결됨";
    el("clock").textContent=stamp(Date.now());
    el("updated").textContent=s.updated?"기록 "+stamp(s.updated):"";
    const saved=s.task && ["collect","evaluate","eval"].includes(s.phase);
    const progress=s.total ? fmt(s.done||0)+"/"+fmt(s.total) : "";
    el("state").textContent=preview?"미리보기에서는 실행 단계와 조건만 선택할 수 있습니다.":items([
      saved ? "최근 저장" : phases[s.phase],
      s.phase!=="collect" ? d.variants[s.variant] : "",
      d.models[s.model],progress,s.message
    ]) || "Clean 시범으로 네 모델을 학습한 뒤 Easy와 Hard에서 평가합니다.";
    log("log",d.log||"진행 기록을 기다리고 있습니다.");
    log("console",d.console||"웹에서 시작한 작업이 없습니다.");
    const paired=el("paired-reports"), files=d.paired_docs||{};
    if(paired && paired.dataset.files!==JSON.stringify(files)){
      paired.dataset.files=JSON.stringify(files);
      paired.hidden=!Object.keys(files).length;
      paired.replaceChildren(...entries(files).map(([file,label])=>{
        const a=node("a",label+" ↓"); a.href="/docs/reports/"+encodeURIComponent(file);a.download=file;return a;
      }));
    }
    const results=el("results");
    if (results.dataset.files!==JSON.stringify(d.docs)) {
      results.dataset.files=JSON.stringify(d.docs);
      results.replaceChildren(...entries(d.docs).map(([file,label])=>{
        const title=label;
        const a=node("a",title+" ↓"); a.href=basePath+"/results/"+file; a.download=file; return a;
      }));
    }
    showRotation();
    updateTables();
    if(replay) readEpisodes(); else showLive();
    online=true;
  } catch(e) {
    online=false; el("connection").dataset.on="error"; el("connection").textContent="연결 재시도 중";
    el("state").textContent=e.message;
  } finally {
    controls();
    const live = !replay && !document.hidden && ["collect","evaluate","eval"].includes(status?.state.phase);
    setTimeout(refresh,online && status.busy ? (live ? 250 : 1100) : 2500);
  }
}
refresh();
