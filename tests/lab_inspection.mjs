// Run in ust with ../.runtime/isaaclab3/native/node/bin/node tests/lab_inspection.mjs [origin] [final]
// GET-only live checks followed by isolated manual evaluation fixtures. No job is submitted.
import assert from "node:assert/strict";
import {openBrowser,readOnlyPage,cleanEnvironment} from "./browser_helpers.mjs";

const base=(process.argv[2]||"http://127.0.0.1:18770").replace(/\/$/,"");
assert.match(base,/^http:\/\/127\.0\.0\.1:\d+$/);
const final=process.argv[3]==="final";
const browser=await openBrowser();
const {page,errors}=await readOnlyPage(browser,base);
const el=id=>page.locator("#"+id), field=id=>el("manual-eval-"+id);
const options=selector=>selector.locator("option").evaluateAll(nodes=>nodes.map(n=>n.value));
const models=["act","diffusion","pi05","groot"];
const sent=[],fixtures=new Map(),clips=new Map(),liveClips=new Set();
const scopes=["ko","en"].map(lang=>{
  const scope="inspection5_"+lang, path="/inspection/"+lang;
  const tasks=["fit","stack","panel","inspect","rotate"];
  return {scope,lang,path,tasks,api:"/api"+path,evalApi:"/api/lab/eval/"+scope};
});
async function get(path) {
  assert.match(path,/^\/api\//);
  const res=await page.request.get(base+path,{maxRedirects:0});
  try{assert.equal(res.status(),200,path);return await res.json();}
  finally{await res.dispose();}
}
page.on("response",response=>{
  if(response.request().method()==="GET" && response.status()>=400)
    errors.push(response.status()+" "+response.url());
});
// readOnlyPage blocks every request not explicitly matched here except loopback GETs.
await page.route("**/*",async route=>{
  const req=route.request(),url=new URL(req.url()),path=url.pathname;
  if(url.origin===base){
    if(req.method()==="GET"){
      if(fixtures.has(path))return route.fulfill({json:fixtures.get(path)});
      if(clips.has(path))return route.continue({url:base+clips.get(path)});
    }
    if(req.method()==="POST" && fixtures.has(path)){
      sent.push({path,body:req.postDataJSON()});
      return route.fulfill({status:409,json:{error:"TEST_ONLY_"+sent.length}});
    }
  }
  return route.fallback();
});

async function loaded(s,hash) {
  await page.waitForFunction(({lang,scope})=>{
    const d=document.documentElement.dataset;
    return d.language===lang&&d.lab===scope&&document.querySelector("#task")?.options.length===5;
  },s);
  const url=new URL(page.url());
  assert.equal(url.pathname,"/lab");
  assert.equal(url.hash,hash);
  assert(!url.searchParams.has("suite"));
  assert.equal(url.searchParams.get("lang")||"ko",s.lang);
  assert.equal(await el("lang-"+s.lang).getAttribute("aria-current"),"page");
  assert.equal(await page.locator('a[href*="suite="], #suite-switch').count(),0);
  assert.deepEqual(await options(el("task")),s.tasks);
  assert.equal(await el("instruction").getAttribute("lang"),s.lang);
  assert.equal(await el("manual-report-start").count(),0);
}
async function movie(node,path) {
  assert.equal(new URL(path,base).origin,base);
  await node.waitFor();
  await node.evaluate(async v=>{v.muted=true;await v.play();});
  await page.waitForFunction(({id,path})=>{
    const v=document.getElementById(id);
    return v.currentSrc && new URL(v.currentSrc).pathname===path &&
      v.videoWidth>0 && v.videoHeight>0 && v.duration>0 && v.currentTime>0 && !v.error;
  },{id:await node.getAttribute("id"),path});
  await node.evaluate(v=>v.pause());
}
async function policyReplay(s,info) {
  // A running experiment may have populated only a subset of the ledgers.
  for(const variant of ["easy","hard"]){
    const matrix=info.progress[variant].matrix;
    const task=variant==="easy"?"inspect":"rotate";
    const source=models.find(model=>matrix[model][task].n);
    if(!source){assert(!final);continue;}
    const data=await get(s.api+"/replays?"+new URLSearchParams({variant,source,task}));
    if(final)assert.equal(data.rows.length,100);
    await el("condition").selectOption(variant);
    await el("task").selectOption(task);
    await el("source").selectOption(source);
    for(const success of [false,true]){
      const row=data.rows.find(r=>r.success===success);
      if(!row)continue;
      assert(row.video&&row.inspection_video);
      await el("outcome").selectOption(success?"success":"failure");
      await el("episode option[value='"+row.seed+"']").waitFor({state:"attached"});
      await el("episode").selectOption(String(row.seed));
      await movie(el("player"),row.video);
      assert.equal(await el("completion").textContent(),success?row.completion_s.toFixed(2)+"초":"실패");
      assert.equal(new URL(await el("inspection-record video").getAttribute("src"),base).pathname,row.inspection_video);
      await page.waitForFunction(()=>document.querySelector("#inspection-record video").videoWidth===256);
      liveClips.add(row.video);liveClips.add(row.inspection_video);
    }
  }
}
async function dashboard(s) {
  const info=await get(s.api);
  assert.deepEqual(Object.keys(info.tasks),s.tasks);
  assert.deepEqual(Object.keys(info.models),models);
  assert.equal(info.run,"isaac_20261219_"+s.scope);
  const links=await el("results a").evaluateAll(a=>a.map(n=>n.pathname));
  assert.deepEqual(links.map(url=>decodeURIComponent(url)),Object.keys(info.docs).map(file=>s.path+"/results/"+file));
  if (final) {
    assert.equal(info.can_compare,true);
    const published=Object.keys(info.paired_docs);
    assert.equal(published.length,5);
    const refs=await el("paired-reports a").evaluateAll(nodes=>nodes.map(n=>decodeURIComponent(n.pathname)));
    assert.deepEqual(refs,published.map(file=>"/docs/reports/"+file));
    for (const file of published) {
      const res=await page.request.head(base+"/docs/reports/"+encodeURIComponent(file));
      try{assert.equal(res.status(),200,file);assert(Number(res.headers()["content-length"])>0);}
      finally{await res.dispose();}
    }
  }
  await el("language-variant").selectOption("hard");
  await el("language-task").selectOption("inspect");
  const comparison=el("language-table tbody tr");
  assert.equal(await comparison.count(),models.length+1);
  for(const [index,model] of models.entries()){
    const cells=await comparison.nth(index).locator("td").allTextContents();
    const complete=cells[0].endsWith(" / 100")&&cells[3].endsWith(" / 100");
    if(!complete)assert.deepEqual(cells.slice(6),["—","—"],"unpaired "+model);
    if(final){
      assert(complete,model);
      assert.equal(Number(cells[6].replace("%p","")),parseFloat(cells[4])-parseFloat(cells[1]));
    }
  }
  if(final){
    assert.equal(await el("demos").textContent(),"275");
    assert.equal(await el("trials").textContent(),"4,000");
    assert.equal(await el("trained").textContent(),"4");
  }
  await el("replay-tab").click();
  await el("condition").selectOption("clean");
  for(const task of s.tasks){
    await el("task").selectOption(task);
    const data=await get(s.api+"/replays?variant=clean&source=demo&task="+task);
    const row=data.rows.find(r=>r.video);
    if(final)assert.equal(data.rows.length,55);
    if(!row){
      assert.equal(data.rows.length,0,"Missing published demo video for "+task);
      assert(!final);
      await el("episode option").filter({hasText:"기록 없음"}).waitFor({state:"attached"});
      assert(await el("player").isHidden());
      assert.equal(await el("download").getAttribute("href"),null);
      continue;
    }
    assert.equal(row.task,task);
    assert(row.video.startsWith("/files/"+info.run+"/clean/video/demo/"+task+"/"));
    await el("episode").selectOption(String(row.seed));
    await movie(el("player"),row.video);
    assert.equal(await el("instruction").textContent(),row.instruction);
    assert.match(row.instruction,s.lang==="ko"?/[가-힣]/:/[A-Za-z]/);
    assert.equal(new URL(await el("download").getAttribute("href"),base).pathname,row.video);
    liveClips.add(row.video);
    if(final){
      const other=s.lang==="ko"?"en":"ko";
      const reference=await get("/api/inspection/"+other+"/replays?variant=clean&source=demo&task="+task);
      const match=reference.rows.find(r=>r.seed===row.seed&&r.instruction_id===row.instruction_id);
      if(match){
        assert.equal(await el("reference-instruction").textContent(),match.instruction);
        assert.equal(await el("reference-video").getAttribute("href"),match.video);
      }else assert(await el("paired-recording").isHidden());
    }
    if(!["inspect","rotate"].includes(task)){
      assert(!row.inspection_video);
      assert(await el("inspection-record").isHidden());
    }else{
      assert(row.inspection_video);
      await el("inspection-record video").waitFor();
      assert.equal(new URL(await el("inspection-record video").getAttribute("src"),base).pathname,row.inspection_video);
      await page.waitForFunction(()=>document.querySelector("#inspection-record video").videoWidth>0);
      assert(row.inspection_video.startsWith("/files/"+info.run+"/clean/video/inspection/demo/"+task+"/"));
      const camera=el("inspection-record video");
      assert.deepEqual(await camera.evaluate(v=>[v.videoWidth,v.videoHeight]),[256,256]);
      assert.equal(row.metrics.views.length,task==="inspect"?1:3);
      assert.equal(await el("inspection-record button").count(),row.metrics.views.length);
      for(const [index,view] of row.metrics.views.entries()){
        await el("inspection-record button").nth(index).click();
        await page.waitForFunction(t=>["#player","#inspection-record video"].every(sel=>
          Math.abs(document.querySelector(sel).currentTime-t)<.06),view.step/20);
      }
      liveClips.add(row.inspection_video);
      console.log(s.scope,task,"seed",row.seed,"synchronized view steps",row.metrics.views.map(v=>v.step));
    }
  }
  await policyReplay(s,info);
  await el("manual-tab").click();
  await el("manual-collect-tab").click();
  await el("manual-tasks input").first().waitFor();
  assert.deepEqual(await el("manual-tasks input").evaluateAll(inputs=>inputs.map(i=>i.value)),s.tasks);
  assert.deepEqual(await el("manual-environment input").evaluateAll(inputs=>
    Object.fromEntries(inputs.map(i=>[i.name,i.checked]))),cleanEnvironment);
  await el("manual-train-tab").click();
  assert.deepEqual(await options(el("manual-model")),models);
  const response=page.waitForResponse(r=>r.request().method()==="GET"&&r.url()===base+s.evalApi);
  await el("manual-evaluate-tab").click();
  await loaded(s,"#manual-evaluate");
  await field("tasks input").first().waitFor();
  const actual=await (await response).json();
  assert.deepEqual(Object.keys(actual.tasks),s.tasks);
  assert.deepEqual(Object.keys(actual.models),models);
  assert.deepEqual(await field("tasks input").evaluateAll(inputs=>inputs.map(i=>i.value)),s.tasks);
  if(!actual.sources.length||actual.busy)assert(await el("manual-evaluate-start").isDisabled());
  for(const row of actual.jobs.flatMap(job=>job.replays||[]))
    if(row.video)assert(row.video.startsWith("/lab/eval/"+s.scope+"/"));
  for(const mode of [undefined,"easy","hard"]){
    const finished=actual.jobs.find(job=>job.verified&&job.replays.length&&job.config.mode===mode);
    if(!finished)continue;
    await field("job").selectOption(finished.id);
    const first=finished.replays[0];
    await field("variant").selectOption(first.variant);
    await field("task").selectOption(first.task);
    await field("episode").selectOption([first.variant,first.task,first.seed].join("/"));
    await movie(field("video"),first.video);
    if(mode){
      assert.equal(first.variant,mode);
      assert(await field("pair").isHidden());
      if(mode==="hard")assert.deepEqual(first.environment,finished.config.environment);
    }else{
      await field("pair").click();
      const other=finished.replays.find(r=>r.variant!==first.variant&&r.task===first.task&&r.seed===first.seed);
      assert(other);
      await movie(field("video"),other.video);
    }
    console.log(s.scope,"decoded verified manual job",finished.id,first.task,first.seed);
  }
  return actual;
}

// One paired seed changes from success to failure. The browser sees an in-memory
// ledger; its two MP4 byte streams are served from a pre-existing read-only clip.
function fixture(s,data,clip) {
  const id="job_20261219_020000_cafe0001",source="job_20261219_010000_cafe0000";
  const task=s.tasks[3],model="act",seed=1081000,checkpoint_sha256="a".repeat(64);
  const summary={},replays=[];
  for(const variant of ["easy","hard"]){
    const success=variant==="easy",ps=success?100:40,completion_s=success?6.75:null;
    const scores={n:1,successes:Number(success),failures:Number(!success),sr:success?100:0,ps,completion_s,
      reasons:success?{}:{missing_lift:1}};
    summary[variant]={...scores,tasks:{[task]:scores}};
    const prefix="/lab/eval/"+s.scope+"/"+id+"/"+variant+"/"+task+"/"+seed;
    const video=prefix+".mp4";
    const inspection_video=prefix+"-inspection.mp4";
    clips.set(video,clip);
    clips.set(inspection_video,clip);
    replays.push({variant,model,seed,task,success,completion_s,ps,attempt_index:replays.length+1,
      instruction:(s.lang==="ko"?"검증용 문장 ":"Test instruction ")+variant,
      metrics:{views:[{face:"front",step:20,marker_pixels:123}]},
      reason:success?"success":"missing_lift",video,inspection_video,checkpoint_sha256});
  }
  const job={id,stage:"evaluate",scope:s.scope,language:s.lang,checkpoint_sha256,
    config:{source,model,tasks:[task],per_task:1},verified:true,summary,replays,
    status:{busy:false,phase:"complete",message:"TEST_ONLY",done:2,total:2},tail:["TEST_ONLY"]};
  const sources=models.map(model=>({model,source:"baseline",label:model+" baseline",checkpoint_sha256:"b".repeat(64)}));
  sources.push({model,source,label:"TEST_ONLY",checkpoint_sha256});
  const singles=replays.map((previous,i)=>{
    const mode=previous.variant,singleId="job_20261219_030000_cafe000"+(i+2);
    const config={...job.config,mode};
    const row={...previous,attempt_index:1,table_z:.215,lighting:{wb_kelvin:5200}};
    if(mode==="hard"){
      config.environment={...cleanEnvironment,object:false,lighting:true,height:true};
      row.environment=config.environment;
    }
    for(const key of ["video","inspection_video"]){
      row[key]=previous[key].replace(id,singleId);
      clips.set(row[key],clip);
    }
    return {...job,id:singleId,config,replays:[row],summary:{[mode]:summary[mode]},
      status:{busy:false,phase:"complete",message:"TEST_ONLY",done:1}};
  });
  return {...data,busy:false,jobs:[job,...singles],sources};
}
const hardDefaults=Object.fromEntries(Object.keys(cleanEnvironment).map(name=>[name,true]));
const selectedEnvironment=()=>field("environment input").evaluateAll(boxes=>
  Object.fromEntries(boxes.map(box=>[box.name,box.checked])));
async function interceptedSubmission(s,expected){
  const index=sent.length;
  await el("manual-evaluate-start").click();
  await page.waitForFunction(msg=>document.getElementById("manual-eval-feedback").textContent.includes(msg),"TEST_ONLY_"+(index+1));
  assert.deepEqual(sent.slice(index),[{path:s.evalApi,body:expected}]);
}
async function evaluation(s,data,clip) {
  const f=fixture(s,data,clip),job=f.jobs[0],cfg=job.config;
  fixtures.set(s.evalApi,f);
  await field("refresh").click();
  await field("job option[value='"+job.id+"']").waitFor({state:"attached"});
  await field("summary").waitFor();
  const summary=await field("summary").innerText();
  for(const label of ["Easy","Hard",data.tasks[cfg.tasks[0]]])assert(summary.includes(label),summary);
  assert.equal(await field("verified").textContent(),"검증 완료");
  assert((await field("job-hash").textContent()).includes(job.checkpoint_sha256));
  assert.match(await field("reasons").textContent(),/Hard 실패 사유.*들기 미달 1건/);
  for(const row of job.replays){
    const cells=await field("summary tr[data-variant="+row.variant+"][data-task="+row.task+"] td").allTextContents();
    assert.deepEqual(cells.slice(1),row.success
      ? ["1 / 1","1","0","100.00%","100.00%","6.75초"]
      : ["1 / 1","0","1","0.00%","40.00%","—"]);
  }
  await field("task").selectOption(cfg.tasks[0]);
  await field("variant").selectOption("hard");
  await field("outcome").selectOption("failure");
  assert.equal((await options(field("episode"))).length,1);
  for(const row of [...job.replays].reverse()){
    if(row.variant==="easy")await field("pair").click();
    assert((await field("instruction").textContent()).includes(row.instruction));
    await movie(field("video"),row.video);
    assert.equal(new URL(await field("download").getAttribute("href"),base).pathname,row.video);
    const extra=field("record video");
    await extra.waitFor();
    assert.equal(new URL(await extra.getAttribute("src"),base).pathname,row.inspection_video);
    await page.waitForFunction(()=>document.querySelector("#manual-eval-record video").videoWidth>0);
    await field("record button").filter({hasText:"123 px"}).click();
    await page.waitForFunction(()=>["#manual-eval-video","#manual-eval-record video"]
      .every(sel=>Math.abs(document.querySelector(sel).currentTime-1)<.06));
  }
  await field("reuse").click();
  assert.equal(await field("model").inputValue(),cfg.model);
  assert.equal(await field("source").inputValue(),cfg.source);
  assert((await field("hash").textContent()).includes(job.checkpoint_sha256));
  assert.equal(await field("per-task").inputValue(),"1");
  for(const model of models){
    await field("model").selectOption(model);
    const choices=await options(field("source"));
    assert(choices.includes("baseline"));
    assert.equal(choices.includes(cfg.source),model===cfg.model);
  }
  await field("model").selectOption("act");
  await field("source").selectOption(cfg.source);
  await field("none").click();
  const submit=el("manual-evaluate-start");
  assert(await submit.isDisabled());
  const tasks=s.tasks.slice(3);
  for(const t of tasks)await field("tasks input[name="+t+"]").check();
  await field("per-task").fill("101");
  assert(!(await field("per-task").evaluate(input=>input.checkValidity())));
  await field("per-task").fill("7");
  const request={model:"act",source:cfg.source,tasks,per_task:7};
  assert.deepEqual(await options(field("mode")),["easy","hard"]);
  assert.equal(await field("mode").inputValue(),"easy");
  assert(await field("environment").isHidden());
  assert.match(await field("target").textContent(),/Easy.*총 14회/);
  await interceptedSubmission(s,{...request,mode:"easy"});

  await field("mode").selectOption("hard");
  assert(await field("environment").isVisible());
  assert.deepEqual(await selectedEnvironment(),hardDefaults);
  assert.match(await field("target").textContent(),/Hard.*총 14회/);
  const configured={...cleanEnvironment,object:false,lighting:true,clutter:true,texture:true};
  for(const [name,value] of Object.entries(configured))
    await field("environment input[name="+name+"]").setChecked(value);
  assert.match(await field("mode-help").textContent(),/다른 쪽은 새로 배치/);
  await interceptedSubmission(s,{...request,mode:"hard",environment:configured});
  await field("reset-environment").click();
  assert.deepEqual(await selectedEnvironment(),hardDefaults);
  for(const key of Object.keys(hardDefaults))await field("environment input[name="+key+"]").uncheck();
  const fixed={...cleanEnvironment,object:false,target:false};
  assert.match(await field("mode-help").textContent(),/학습에 없던 지시문은 유지/);
  assert.match(await field("mode-help").textContent(),/같은 장면을 반복.*작업 번호/);
  await interceptedSubmission(s,{...request,mode:"hard",environment:fixed});

  const [,easy,hard]=f.jobs,row=hard.replays[0];
  await field("job").selectOption(hard.id);
  assert.match(await field("config").textContent(),/Hard.*목표·기준 배치, 조명 변화, 상판 높이/);
  assert.equal(await field("count").textContent(),"1 / 1");
  assert.deepEqual(await options(field("variant")),["hard"]);
  assert(await field("pair").isHidden());
  assert.equal(await field("summary tbody tr").count(),2);
  assert.equal(await field("summary tr[data-variant=easy]").count(),0);
  const chosen=field("summary tr[data-variant=hard][data-task=inspect]");
  assert.deepEqual((await chosen.locator("td").allTextContents()).slice(1),["1 / 1","0","1","0.00%","40.00%","—"]);
  assert.match(await field("reasons").textContent(),/Hard 실패 사유.*들기 미달 1건/);
  await chosen.locator("button").click();
  assert.match(await field("scene").textContent(),/목표·기준 배치, 조명 변화, 상판 높이.*215.00 mm.*5200 K/);
  assert.equal(await field("instruction").textContent(),row.instruction);
  assert.equal(await field("episode").inputValue(),["hard",row.task,row.seed].join("/"));
  await movie(field("video"),row.video);
  assert.equal(new URL(await field("record video").getAttribute("src"),base).pathname,row.inspection_video);
  await field("mode").selectOption("easy");
  await field("reuse").click();
  assert.equal(await field("mode").inputValue(),"hard");
  assert.deepEqual(await selectedEnvironment(),hard.config.environment);
  assert.match(await field("target").textContent(),/Hard.*총 1회/);
  await interceptedSubmission(s,hard.config);

  await field("job").selectOption(easy.id);
  assert.deepEqual(await options(field("variant")),["easy"]);
  assert(await field("pair").isHidden());
  assert.equal(await field("summary tr[data-variant=hard]").count(),0);
  assert(await field("reasons").isHidden());
  await movie(field("video"),easy.replays[0].video);
  await field("reuse").click();
  assert.equal(await field("mode").inputValue(),"easy");
  assert(await field("environment").isHidden());
  assert.match(await field("target").textContent(),/Easy.*총 1회/);
  await interceptedSubmission(s,easy.config);

  await field("job").selectOption(job.id);
  assert.deepEqual(await options(field("variant")),["","easy","hard"]);
  assert(await field("pair").isVisible());
  await field("variant").selectOption("hard");
  await field("reuse").click();
  assert.equal(await field("mode").inputValue(),"hard");
  assert.deepEqual(await selectedEnvironment(),hardDefaults);
  assert.match(await field("target").textContent(),/Hard.*총 1회/);
  assert.match(await field("feedback").textContent(),/Hard 설정만/);
  await interceptedSubmission(s,{...cfg,mode:"hard",environment:hardDefaults});
  for(const width of [390,320,1440]){
    await page.setViewportSize({width,height:940});
    const dx=await page.evaluate(()=>document.documentElement.scrollWidth-document.documentElement.clientWidth);
    assert(dx<=1,s.scope+" overflow "+dx+" at "+width);
  }
  fixtures.delete(s.evalApi);
}
try {
  await page.goto(base+"/#manual-collect");
  await loaded(scopes[0],"#manual-collect");
  await el("manual-collect").waitFor();
  await page.goto(base+"/lab?from=check#replay");
  await loaded(scopes[0],"#replay");
  const demo=(await get("/api/inspection/ko/replays?variant=clean&source=demo&task=fit")).rows.find(r=>r.video);
  assert(demo?.video.startsWith("/"));
  for(const [i,s] of scopes.entries()){
    if(i){
      await el("lang-"+s.lang).click();
      await loaded(s,"#manual-evaluate");
      assert.equal(new URL(page.url()).searchParams.get("from"),"check");
      await field("tasks input").first().waitFor();
      await el("baseline-tab").click();
    }
    const data=await dashboard(s);
    assert.equal(data.scope,s.scope);
    assert.equal(data.language,s.lang);
    await evaluation(s,data,demo.video);
    console.log(s.scope,"live dashboard, task selection, model checkpoint, historical paired and single-condition evaluation fixtures, replay, environment reuse and intercepted submissions passed.");
  }
  await el("lang-ko").click();
  await loaded(scopes[0],"#manual-evaluate");
  await page.locator('a[href="/reader/README.md"]').click();
  const guide=page.locator('#document a[href="/reader/docs/docker.md"]').first();
  await guide.click();
  const back=page.locator('#document a[href="/reader/README.md"]').first();
  await back.waitFor();
  const docker=await el("document").innerText();
  assert(docker.includes("nvcr.io/nvidia/isaac-lab:3.0.0") && docker.includes("docker create -it --name ust"));
  assert.equal(await el("raw").getAttribute("href"),"/docs/docs/docker.md");
  await back.click();
  await guide.waitFor();
  const readme = await el("document").innerText();
  assert(readme.includes("nvcr.io/nvidia/isaac-lab:3.0.0") && readme.includes("docker compose -f compose.gpu.yaml up -d"));
  assert(!/\bust\b/i.test(readme));
  console.log("README and Docker guide round trip passed.");
  assert.equal(sent.length,scopes.length*6);
  assert.deepEqual(errors,[]);
  console.log(liveClips.size,"live inspection clips decoded;",sent.length,"fixture POSTs intercepted; no job launched.");
} catch(e) {
  console.error(page.url(),errors);
  throw e;
} finally {await browser.close();}

