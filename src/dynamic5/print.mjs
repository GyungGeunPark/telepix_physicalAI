// Render only a local, fully offline document. Reject layout overflow before publishing.
import {pathToFileURL} from 'node:url';
import path from 'node:path';
const [input,output,home]=process.argv.slice(2);
const {chromium}=await import(pathToFileURL(path.join(home,'node_modules/playwright/index.mjs')).href);
const browser=await chromium.launch({
  executablePath:path.join(home,'browsers/chromium-1200/chrome-linux64/chrome'),
  args:['--no-sandbox','--disable-gpu'],headless:true,
  env:{...process.env,FONTCONFIG_FILE:home+'/fonts.conf',
       LD_LIBRARY_PATH:home+'/os-root/usr/lib/x86_64-linux-gnu:'+(process.env.LD_LIBRARY_PATH||'')}
});
try {
  const page=await browser.newPage();
  await page.route(/^https?:/,r=>r.abort());
  await page.emulateMedia({media:'print'});
  await page.goto(pathToFileURL(input).href);
  const checks=await page.evaluate(async()=>{
    await document.fonts.ready;
    if(![...document.fonts].some(f=>f.status==='loaded')) throw Error('Korean font unavailable');
    await Promise.all([...document.images].map(i=>i.decode()));
    return [...document.querySelectorAll('section')].map((s,i)=>{
      const f=s.querySelector('footer').getBoundingClientRect();
      const bounds=s.querySelector('main').getBoundingClientRect();
      const wide=[...s.querySelectorAll('td,th,p,figcaption')].filter(t=>t.scrollWidth>t.clientWidth+2);
      return {page:i+1,margin:Math.round(f.y-bounds.bottom),wide:wide.map(t=>t.textContent)};
    });
  });
  console.log('PDF bottom margins in pixels',checks.map(s=>s.margin));
  if(checks.some(s=>s.margin<9||s.wide.length))throw Error(JSON.stringify(checks));
  await page.pdf({path:output,printBackground:true,preferCSSPageSize:true,tagged:true,outline:true});
}finally{await browser.close()}

