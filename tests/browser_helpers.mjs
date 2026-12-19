// Read-only check against collected recordings or a completed experiment.
import assert from "node:assert/strict";
import {chromium} from "/workspace/isaaclab/ust_ws/.runtime/isaaclab3/native/browser/node_modules/playwright/index.mjs";
const home="/workspace/isaaclab/ust_ws/.runtime/isaaclab3/native/browser";
export const openBrowser=()=>chromium.launch({headless:true, executablePath:home+"/browsers/chromium-1200/chrome-linux64/chrome",
  args:["--no-sandbox","--disable-gpu"],env:{...process.env,FONTCONFIG_FILE:home+"/fonts.conf",
  LD_LIBRARY_PATH:home+"/os-root/usr/lib/x86_64-linux-gnu:"+(process.env.LD_LIBRARY_PATH||"")}});

// Non-GET requests are blocked at context level, including on manual pages.
// Page-level mocks can fulfil form submissions locally before this guard.
export async function readOnlyPage(browser, base, width=1440, height=960) {
  const page=await browser.newPage({viewport:{width,height},serviceWorkers:"block"});
  page.setDefaultTimeout(10000);
  const errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  await page.context().route("**/*",route=>{
    const req=route.request();
    if(req.method()==="GET" && new URL(req.url()).origin===base)return route.continue();
    errors.push(req.method()+" "+req.url());
    return route.abort();
  });
  return {page,errors};
}

export const cleanEnvironment={object:true,target:true,lighting:false,height:false,texture:false,clutter:false};

