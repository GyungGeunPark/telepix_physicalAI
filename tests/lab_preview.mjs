// Exercise tools/preview.py in Chromium, without a model, checkpoint or simulator.
// In ust, run ../.runtime/isaaclab3/native/node/bin/node tests/lab_preview.mjs [origin]
import assert from "node:assert/strict";
import {openBrowser,readOnlyPage,cleanEnvironment} from "./browser_helpers.mjs";

const base=(process.argv[2]||"http://127.0.0.1:18775").replace(/\/$/,"");
assert.match(base,/^http:\/\/127\.0\.0\.1:\d+$/);
const browser=await openBrowser();
const {page,errors}=await readOnlyPage(browser,base);
const el=id=>page.locator("#"+id);
const tasks=["fit","stack","panel","inspect","rotate"];
const models=["act","diffusion","pi05","groot"];
const values=selector=>page.locator(selector).evaluateAll(nodes=>nodes.map(n=>n.value));
const environment=(prefix="manual")=>el(prefix+"-environment input").evaluateAll(nodes=>
  Object.fromEntries(nodes.map(node=>[node.name,node.checked])));
page.on("response",r=>{if(r.status()>=400)errors.push(r.status()+" "+r.url());});
page.on("console",msg=>{if(msg.type()==="error")errors.push(msg.text());});
page.on("request",r=>{if(r.resourceType()==="media")errors.push("Unexpected media request "+r.url());});

async function loaded(language,hash){
  await el("preview-banner").waitFor();
  await el("task option").first().waitFor({state:"attached"});
  const url=new URL(page.url());
  assert.equal(url.searchParams.get("lang"),language);
  assert.equal(url.hash,hash);
  assert.equal(await el("lang-"+language).getAttribute("aria-current"),"page");
  assert.equal(await el("instruction").getAttribute("lang"),language);
  assert.match(await el("preview-banner").textContent(),/읽기 전용 미리보기/);
  assert.equal(await el("connection").textContent(),"읽기 전용");
  assert.deepEqual(await values("#task option"),tasks);
  assert.deepEqual(await page.locator("#demos,#trained,#trials").allTextContents(),["0","0","0"]);
  assert.equal(await page.locator("#results a,#paired-reports a").count(),0);
}

async function blocked(id,button){
  assert(await el(button).isDisabled(),button+" must be disabled");
  // The handler must also cancel a keyboard/programmatic submit. The context
  // guard rejects and logs any non-GET request before it leaves the browser.
  const canceled=await el(id).evaluate(form=>!form.dispatchEvent(
    new Event("submit",{bubbles:true,cancelable:true})));
  assert(canceled,id+" allowed a form submission");
  assert(await el(button).isDisabled());
}

async function checkLanguage(language){
  await el("baseline-tab").click();
  assert.equal(await el("waiting").textContent(),"실시간 영상 없음");
  for(const stage of await values("#stage option")){
    await el("stage").selectOption(stage);
    if(stage==="evaluate")await el("branch").selectOption("hard");
    await blocked("launch","start");
  }
  await el("replay-tab").click();
  for(const variant of ["clean","easy","hard"]){
    await el("condition").selectOption(variant);
    await el("episode option").filter({hasText:"기록 없음"}).waitFor({state:"attached"});
    assert(await el("episode").isDisabled());
    assert(await el("player").isHidden());
    assert.equal(await el("download").getAttribute("href"),null);
    assert.equal(await el("waiting").textContent(),"저장된 영상 없음");
  }
  await el("manual-tab").click();
  await el("manual-train-tab").click();
  await el("manual-param-rank").waitFor();
  assert.deepEqual(await values("#manual-model option"),models);
  assert(await el("manual-dataset").isDisabled());
  assert.equal(await el("manual-dataset").inputValue(),"");
  const response=await page.request.get(base+"/api/inspection/"+language+"/manual");
  const manual=await response.json();
  await response.dispose();
  assert.deepEqual(manual.jobs,[]);
  for(const model of models){
    await el("manual-model").selectOption(model);
    const params=()=>el("manual-params input").evaluateAll(fields=>
      Object.fromEntries(fields.map(f=>[f.name,f.valueAsNumber])));
    assert.deepEqual(await params(),manual.defaults[model]);
    await el("manual-param-rank").fill("3");
    assert.equal((await params()).rank,3);
    await el("manual-defaults").click();
    assert.deepEqual(await params(),manual.defaults[model]);
    await blocked("manual-train","manual-train-start");
  }

  await el("manual-collect-tab").click();
  assert(await el("manual-planner-mode").isDisabled());
  assert(await el("manual-api-key").isDisabled());
  assert.equal(await el("manual-api-key").inputValue(),"");
  assert.deepEqual(await values("#manual-tasks input:checked"),tasks);
  assert.deepEqual(await environment(),cleanEnvironment);
  assert.equal(await el("manual-per-task").inputValue(),"55");
  await el("manual-none").click();
  await el("manual-tasks input[value=inspect]").check();
  await el("manual-per-task").fill("7");
  await el("manual-environment input[name=lighting]").check();
  assert.deepEqual(await environment(),{...cleanEnvironment,lighting:true});
  assert.match(await el("manual-target").textContent(),/총 7회/);
  await el("manual-reset-environment").click();
  assert.deepEqual(await environment(),cleanEnvironment);
  await blocked("manual-collect","manual-collect-start");

  await el("manual-evaluate-tab").click();
  await el("manual-eval-tasks input").first().waitFor();
  assert.deepEqual(await values("#manual-eval-model option"),models);
  assert.deepEqual(await values("#manual-eval-tasks input:checked"),tasks);
  assert.equal(await el("manual-eval-per-task").inputValue(),"100");
  assert.deepEqual(await values("#manual-eval-mode option"),["easy","hard"]);
  assert.equal(await el("manual-eval-mode").inputValue(),"easy");
  assert.match(await el("manual-eval-target").textContent(),/Easy.*총 500회/);
  assert.match(await el("manual-eval-mode-help").textContent(),/기본 지시문/);
  assert(await el("manual-eval-environment").isHidden());
  assert(await el("manual-eval-source").isDisabled());
  assert(await el("manual-eval-results").isHidden());
  await el("manual-eval-model").selectOption("groot");
  await el("manual-eval-none").click();
  await el("manual-eval-tasks input[value=rotate]").check();
  await el("manual-eval-per-task").fill("7");
  assert.match(await el("manual-eval-target").textContent(),/Easy.*총 7회/);
  await blocked("manual-evaluate","manual-evaluate-start");
  await el("manual-eval-mode").selectOption("hard");
  assert.match(await el("manual-eval-target").textContent(),/Hard.*총 7회/);
  assert(await el("manual-eval-environment").isVisible());
  const flags=value=>Object.fromEntries(Object.keys(cleanEnvironment).map(name=>[name,value]));
  assert.deepEqual(await environment("manual-eval"),flags(true));
  for(const key of Object.keys(cleanEnvironment))
    await el("manual-eval-environment input[name="+key+"]").uncheck();
  assert.deepEqual(await environment("manual-eval"),flags(false));
  assert.match(await el("manual-eval-mode-help").textContent(),/학습에 없던 지시문은 유지/);
  assert.deepEqual(await environment(),cleanEnvironment);
  await blocked("manual-evaluate","manual-evaluate-start");
  await el("manual-eval-mode").selectOption("easy");
  assert.match(await el("manual-eval-target").textContent(),/Easy.*총 7회/);
  await el("manual-eval-mode").selectOption("hard");
  assert.deepEqual(await environment("manual-eval"),flags(false));
  await el("manual-eval-reset-environment").click();
  assert.deepEqual(await environment("manual-eval"),flags(true));
  await blocked("manual-evaluate","manual-evaluate-start");
  for(const width of [320,390,1440]){
    await page.setViewportSize({width,height:940});
    const dx=await page.evaluate(()=>document.documentElement.scrollWidth-document.documentElement.clientWidth);
    assert(dx<=1,"preview overflow "+dx+" at "+width);
  }
  console.log(language,"blank results and replays, 4 model presets, collection and evaluation settings, all submits blocked");
}

try{
  await page.goto(base+"/");
  await loaded("ko","");
  await checkLanguage("ko");
  await el("lang-en").click();
  await loaded("en","#manual-evaluate");
  await checkLanguage("en");
  await el("lang-ko").click();
  await loaded("ko","#manual-evaluate");
  await el("preview-banner a").click();
  await el("document h1").waitFor();
  assert.match(await el("document h1").textContent(),/Docker/);
  await page.locator('#document a[href="/reader/README.md"]').first().click();
  await page.locator('#document a[href="/reader/docs/docker.md"]').first().waitFor();
  assert.deepEqual(errors,[]);
  console.log("Both languages, Docker and README navigation passed with no page errors or write attempts.");
}catch(e){
  console.error(page.url(),errors);
  throw e;
}finally{await browser.close();}
