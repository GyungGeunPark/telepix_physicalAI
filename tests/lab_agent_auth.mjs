// Offline Chromium checks. Fulfil every request inside Playwright, including POST.
import assert from "node:assert/strict";
import {execFileSync} from "node:child_process";
import {randomBytes} from "node:crypto";
import {readFileSync} from "node:fs";
import {fileURLToPath} from "node:url";
import {openBrowser,cleanEnvironment} from "./browser_helpers.mjs";

const root=fileURLToPath(new URL("../",import.meta.url));
const fixtures=JSON.parse(execFileSync("/isaac-sim/kit/python/bin/python3",["-IBS","-c",
  "import sys,json; sys.path.insert(0,'.'); from tools.preview import empty_routes; print(json.dumps(empty_routes()))"],
  {cwd:root,encoding:"utf8"}));
const browser=await openBrowser();
const page=await browser.newPage({serviceWorkers:"block"});
page.setDefaultTimeout(5000);
const el=id=>page.locator("#manual-"+id);
const key=el("api-key"),mode=el("planner-mode"),go=el("collect-start");
const fake="sk-"+randomBytes(22).toString("hex");
const posts=[],errors=[];
let preview=false,codex=true,language="ko",origin;
let release;
const firstReply=new Promise(resolve=>{release=resolve;});
page.on("pageerror",()=>errors.push("page"));
page.on("console",msg=>{if(msg.text().includes(fake))errors.push("console");});
await page.route("**/*",async route=>{
  const req=route.request(),url=new URL(req.url()),path=url.pathname;
  const headers=await req.allHeaders();
  if(url.origin!==origin||url.href.includes(fake)){
    errors.push("origin or URL");
    return route.abort();
  }
  if(req.method()==="POST"){
    const payload=req.postData()||"";
    if(payload.includes(fake)){
      errors.push("body");
      return route.abort();
    }
    posts.push({path,api:headers.authorization==="Bearer "+fake,anon:!("authorization" in headers),
      mode:headers["x-telepix-planner"],body:JSON.parse(payload)});
    if(posts.length===1)await firstReply;
    return route.fulfill({status:403,json:{error:"TEST_ONLY_"+posts.length}});
  }
  if(headers.authorization||headers["x-telepix-planner"])errors.push("GET header");
  if(path in fixtures){
    const data={...fixtures[path]};
    if(path.endsWith("/manual"))data.planner={codex,model:"test-planner"};
    else if("preview" in data)data.preview=preview;
    return route.fulfill({json:data});
  }
  const file=path==="/lab"?"lab.html":path.slice(1);
  if(/^[a-z_]+\.(?:js|css|html)$/.test(file)){
    const type={js:"text/javascript",css:"text/css",html:"text/html"}[file.split(".").pop()];
    return route.fulfill({contentType:type+"; charset=utf-8",body:readFileSync(root+"static/"+file)});
  }
  if(path==="/favicon.ico")return route.fulfill({status:204});
  errors.push("unknown");
  return route.abort();
});
async function load(host="127.0.0.1"){
  origin="http://"+host+":18778";
  await page.goto(origin+"/lab?lang="+language+"#manual-collect");
  await el("tasks input").first().waitFor();
  await page.waitForFunction(()=>document.querySelector("#manual-planner-model").textContent==="test-planner"&&
    document.querySelector("#connection").textContent!=="연결 중");
  assert.equal(await mode.inputValue(),"api");
  assert.equal(await key.getAttribute("type"),"password");
  assert.equal(await key.getAttribute("autocomplete"),"off");
  assert.equal(await key.getAttribute("name"),null);
  assert(await go.isDisabled());
}
async function noStoredKey(){
  assert(await page.evaluate(value=>![document.documentElement.outerHTML,document.cookie,
    JSON.stringify(localStorage),JSON.stringify(sessionStorage),JSON.stringify(history.state),
    location.href].some(s=>s?.includes(value)),fake));
}
try{
  await load();
  assert(!(await key.isDisabled()));
  await key.fill("invalid");
  assert(await go.isDisabled());
  await key.fill(fake);
  assert(await go.isEnabled());
  await noStoredKey();
  await el("train-tab").click();
  assert(!(await key.inputValue()));
  await el("collect-tab").click();
  await key.fill(fake);
  await mode.selectOption("codex");
  assert(!(await key.inputValue()));
  assert(await key.isDisabled());
  await mode.selectOption("api");
  assert(await go.isDisabled());
  await key.fill(fake);
  const submitted=page.waitForRequest(r=>r.method()==="POST");
  await go.click();
  await submitted;
  assert(!(await key.inputValue()));
  await noStoredKey();
  assert(await go.isDisabled());
  release();
  await el("notice").filter({hasText:"TEST_ONLY_1"}).waitFor();
  const body={stage:"collect",tasks:["fit","stack","panel","inspect","rotate"],per_task:55,batch:5,environment:cleanEnvironment};
  const path="/api/inspection/ko/manual";
  assert.deepEqual(posts,[{path,body,api:true,anon:false,mode:undefined}]);
  await mode.selectOption("codex");
  await go.click();
  await el("notice").filter({hasText:"TEST_ONLY_2"}).waitFor();
  assert.deepEqual(posts[1],{path,body,api:false,anon:true,mode:"codex"});
  assert.equal(posts.length,2);
  await noStoredKey();

  codex=false;
  language="en";
  await load("localhost");
  assert(await el("planner-mode option[value=codex]").evaluate(o=>o.disabled));
  assert(!(await key.isDisabled()));
  for(const width of [320,390,1024,1440]){
    await page.setViewportSize({width,height:910});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=document.documentElement.clientWidth+1));
  }
  for(const host of ["example.invalid","127.0.0.1"]){
    preview=host==="127.0.0.1";
    codex=true;
    await load(host);
    assert(await key.isDisabled());
    assert(await mode.isDisabled());
    await el("collect").evaluate(form=>form.dispatchEvent(new Event("submit",{bubbles:true,cancelable:true})));
    assert(await go.isDisabled());
  }
  assert.equal(posts.length,2);
  assert.deepEqual(errors,[]);
  console.log("PASS · one-job API, explicit Codex, reset, preview, loopback, responsive layout. No external requests.");
}finally{
  release?.();
  await browser.close();
}
