// Real job, one browser submission. Run only after training in the existing ust:
// node tests/lab_eval_run.mjs http://127.0.0.1:8770 inspection5_ko act baseline rotate 2 hard object,lighting,height
import assert from "node:assert/strict";
import {isDeepStrictEqual} from "node:util";
import {openBrowser} from "./browser_helpers.mjs";

const [origin,scope,model,source,task,count,mode="easy",flags]=process.argv.slice(2);
assert([8,9,10].includes(process.argv.length),"Expected origin, scope, model, source, task, count, [easy|hard], [comma-separated flags|none]");
assert(["easy","hard"].includes(mode));
const keys=["object","target","lighting","height","texture","clutter"];
assert(mode==="hard" || flags===undefined);
const chosen=flags===undefined?keys:flags==="none"?[]:flags.split(",");
assert(chosen.every(k=>keys.includes(k))&&new Set(chosen).size===chosen.length);
const base=origin.replace(/\/$/,"");
assert.match(base,/^http:\/\/127\.0\.0\.1:\d+$/);
assert.match(scope,/^inspection5_(?:ko|en)$/);
assert.match(model,/^(?:act|diffusion|pi05|groot)$/);
const jobName=/^job_\d{8}_\d{6}_[a-f0-9]{8}$/;
assert(source==="baseline"||jobName.test(source));
assert.match(count,/^(?:[1-9]\d?|100)$/);
const lang=scope.split("_").pop();
const camera=task==="inspect"||task==="rotate";
assert(["fit","stack","panel","inspect","rotate"].includes(task));
const n=Number(count),config={model,source,tasks:[task],per_task:n,mode};
if(mode==="hard")config.environment=Object.fromEntries(keys.map(k=>[k,chosen.includes(k)]));
const url=base+"/lab?lang="+lang+"#manual-evaluate";
const api=base+"/api/lab/eval/"+scope;
const timeoutMs=600000+60000*(n-1);
const browser=await openBrowser();
const page=await browser.newPage({serviceWorkers:"block",viewport:{width:1440,height:960}});
page.setDefaultTimeout(20000);
const field=id=>page.locator("#manual-eval-"+id);
const submit=page.locator("#manual-evaluate-start");
const errors=[];
let armed=false,submitted=false,jobId="";
page.on("pageerror",error=>errors.push(error.message));
// Never retry a launch, including when the browser cannot read the server's answer.
await page.context().route("**/*",route=>{
  const req=route.request();
  if(req.method()==="GET"&&new URL(req.url()).origin===base)return route.continue();
  if(armed&&!submitted&&req.url()===api&&req.method()==="POST"&&isDeepStrictEqual(req.postDataJSON(),config)){
    submitted=true;
    armed=false;
    return route.continue();
  }
  errors.push("Blocked unexpected request "+req.method()+" "+req.url());
  return route.abort();
});
const response=(method,timeout)=>page.waitForResponse(
  r=>r.url()===api&&r.request().method()===method,{timeout});

async function launch(){
  const initial=response("GET",30000);
  await page.goto(url);
  const data=await (await initial).json();
  assert.equal(data.scope,scope);
  assert.equal(data.language,lang);
  assert(!data.busy,"Server busy. No job submitted.");
  const checkpoint=data.sources.find(x=>x.model===model&&x.source===source);
  assert(checkpoint,"No matching checkpoint for "+scope+" "+model+" "+source);
  assert.match(checkpoint.checkpoint_sha256,/^[a-f0-9]{64}$/);
  await field("model").selectOption(model);
  await field("source").selectOption(source);
  await field("none").click();
  await field("tasks input[name="+task+"]").check();
  await field("per-task").fill(count);
  await field("mode").selectOption(mode);
  assert.equal(await field("environment").isVisible(),mode==="hard");
  if(mode==="hard")for(const k of keys)
    await field("environment input[name="+k+"]").setChecked(config.environment[k]);
  assert((await field("hash").textContent()).includes(checkpoint.checkpoint_sha256));
  assert(await submit.isEnabled(),await field("feedback").textContent());
  console.log("Submitting",scope,config,checkpoint.checkpoint_sha256);
  const result=response("POST",35000);
  armed=true;
  await submit.click();
  const res=await result,reply=await res.json();
  assert.equal(res.status(),202,JSON.stringify(reply));
  assert.equal(reply.stage,"evaluate");
  assert.match(reply.id,jobName);
  jobId=reply.id;
  assert(!data.jobs.some(job=>job.id===jobId));
  console.log("Accepted",jobId);
  return checkpoint.checkpoint_sha256;
}

async function completed(checkpoint){
  const deadline=Date.now()+timeoutMs;
  let last="";
  // Consume the page's own refreshes so that a disconnected UI cannot falsely pass.
  while(Date.now()<deadline){
    const res=await response("GET",Math.max(1,deadline-Date.now()));
    if(!res.ok()){console.warn("Status HTTP",res.status());continue;}
    const job=(await res.json()).jobs.find(j=>j.id===jobId);
    if(!job)continue;
    assert.equal(job.scope,scope);
    assert.equal(job.language,lang);
    assert.deepEqual(job.config,config);
    assert.equal(job.checkpoint_sha256,checkpoint);
    const {phase,done,total,message}=job.status;
    const line=[phase,done+"/"+total,message].join(" ");
    if(last!==line){console.log(jobId,line);last=line;}
    if(["failed","error","paused"].includes(phase))throw Error(line+"\n"+job.tail.join("\n"));
    if(phase!=="complete")continue;
    assert.equal(job.verified,true,"Completion lacks a verified ledger");
    assert.equal(done,n);
    assert.equal(total,n);
    assert.equal(job.replays.length,n);
    assert.equal(job.result.trials,n);
    assert.equal(job.result.paired_seeds,0);
    assert.equal(job.result.evaluation_seeds,n);
    assert.deepEqual(Object.keys(job.summary),[mode]);
    assert.deepEqual(job.result.environment,config.environment);
    assert.equal(job.result.videos,(camera?2:1)*n);
    assert.equal(job.result.checkpoint_sha256,checkpoint);
    await page.waitForFunction(id=>document.querySelector("#manual-eval-job").value===id&&
      document.querySelector("#manual-eval-verified").textContent==="검증 완료",jobId);
    return job;
  }
  throw Error("Timed out waiting for "+jobId+" "+last);
}

async function scores(job,variant){
  const rows=job.replays.filter(r=>r.variant===variant);
  assert.equal(rows.length,n);
  assert.equal(new Set(rows.map(r=>r.seed)).size,n);
  for(const r of rows){
    assert.equal(r.model,model);
    assert.deepEqual(r.environment,config.environment);
    assert.equal(r.instruction_id>0,mode==="hard");
    assert.equal(!!r.obstacle,!!config.environment?.clutter);
    assert.equal(r.table_offset_mm!==0,!!config.environment?.height);
    assert.equal(r.source,source);
    assert.equal(r.language,lang);
    assert.equal(r.task,task);
    assert.equal(r.checkpoint_sha256,job.checkpoint_sha256);
    assert.equal(typeof r.success,"boolean");
    assert(Number.isFinite(r.ps)&&r.ps>=0&&r.ps<=100);
    assert(r.success?Number.isFinite(r.completion_s)&&r.completion_s>0:r.completion_s===null);
  }
  const successes=rows.filter(r=>r.success).length,failures=n-successes;
  const ps=rows.reduce((sum,r)=>sum+r.ps,0)/n,sr=100*successes/n;
  const completion=successes?rows.reduce((sum,r)=>sum+(r.completion_s??0),0)/successes:null;
  for(const x of [job.summary[variant],job.summary[variant].tasks[task]]){
    assert.deepEqual([x.n,x.successes,x.failures],[n,successes,failures]);
    assert(Math.abs(x.ps-ps)<1e-8&&Math.abs(x.sr-sr)<1e-8);
    if(successes)assert(Math.abs(x.completion_s-completion)<1e-8);
    else assert.equal(x.completion_s,null);
  }
  const cells=await field("summary tr[data-variant="+variant+"][data-task="+task+"] td").allTextContents();
  assert.deepEqual(cells.slice(1),[n+" / "+n,String(successes),String(failures),sr.toFixed(2)+"%",ps.toFixed(2)+"%",
    completion==null?"—":completion.toFixed(2)+"초"]);
  console.log(variant,{n,successes,failures,sr,ps,completion_s:completion});
  return rows;
}

async function play(row){
  const prefix="/lab/eval/"+scope+"/"+jobId+"/"+row.variant+"/"+task+"/"+row.seed;
  assert.equal(row.video,prefix+".mp4");
  assert.equal(await field("episode").inputValue(),[row.variant,task,row.seed].join("/"));
  assert.equal(await field("download").getAttribute("href"),base+row.video);
  if(camera)assert.equal(row.inspection_video,prefix+"-inspection.mp4");
  const main=field("video");
  await main.evaluate(v=>{v.muted=true;v.play().catch(()=>{});});
  await page.waitForFunction(({video,extra})=>{
    const decoded=(sel,path,w,h)=>{
      const v=document.querySelector(sel);
      return v?.currentSrc===location.origin+path&&v.videoWidth===w&&v.videoHeight===h&&
        Number.isFinite(v.duration)&&v.currentTime>0&&!v.error;
    };
    return decoded("#manual-eval-video",video,1440,272)&&
      (!extra||decoded("#manual-eval-record video",extra,256,256));
  },{video:row.video,extra:camera?row.inspection_video:null});
  await main.evaluate(v=>v.pause());
  console.log("Decoded",row.variant,row.seed,row.success?"success":"failure",row.video,row.inspection_video??"");
}

try{
  const checkpoint=await launch();
  const job=await completed(checkpoint);
  const rows=await scores(job,mode);
  await field("task").selectOption(task);
  assert(await field("pair").isHidden());
  assert.equal(await field("variant").inputValue(),mode);
  for(const row of rows){
    await field("episode").selectOption([mode,task,row.seed].join("/"));
    await play(row);
  }
  assert.deepEqual(errors,[]);
  console.log("Verified",jobId,n,"trials including failures and video playback.");
}catch(error){
  console.error({scope,jobId,submitted,errors});
  if(submitted&&!jobId)console.error("Check the server history before any retry. Submission outcome is unknown.");
  throw error;
}finally{await browser.close();}

