// Optional. Uses an existing Playwright installation and browser, never installs either.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");
const { readFile } = require("node:fs/promises");

async function main() {
  const browser = await chromium.launch({channel:process.env.BROWSER_CHANNEL || "msedge"});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:950},reducedMotion:"reduce"});
    const errors = [];
    page.on("pageerror", e=>errors.push(e.message));
    const base = "http://127.0.0.1:"+(process.env.PORT || "8765");
    const click = id=>page.click("#"+id);
    const select = (id,v)=>page.selectOption("#"+id,String(v));
    const wait = selector=>page.waitForSelector(selector,{timeout:30000});
    const text = selector=>page.locator(selector).innerText();
    const exportRows = async ()=>{
      const [download] = await Promise.all([page.waitForEvent("download"),click("export")]);
      return (await readFile(await download.path(),"utf8")).trim().split("\r\n");
    };
    for(const path of ["/api/yellow/7","/api/blue/5","/server.py","/.git/config"]){
      assert.equal((await page.request.get(base+path)).status(),404);
    }
    await page.goto(base);
    await wait(".model-comparison");
    assert.equal(await page.locator("nav a").count(),3);
    assert.equal(await page.locator("#records").count(),0);
    await page.goto(base+"?view=overview&overviewModel=forest&day=2");
    await wait("#plot");
    assert.equal(await page.locator(".ov-card").count(),5);
    assert.equal(await page.locator(".matrix td").count(),240);
    await page.keyboard.press("Tab");
    assert.equal(await page.evaluate(()=>document.activeElement.className),"skip");
    assert.equal((await exportRows()).length,241);
    await page.focus("#plot");
    await page.keyboard.press("End");
    assert.match(await text("#tip"),/23:00/);
    await page.keyboard.press("ArrowLeft");
    assert.match(await text("#tip"),/22:00/);
    await page.keyboard.press("Escape");
    assert.equal(await page.isVisible("#tip"),false);
    await click("mae");
    assert.equal(await page.locator(".graph polyline").count(),1);
    await click("toggleBase");
    assert.equal(await page.locator(".graph polyline.baseline").count(),1);
    await click("toggleBase");
    await click("source");
    assert.match(await text("#mc-body"),/Bốn mô hình/);
    await page.keyboard.press("Escape");
    assert.equal(await page.evaluate(()=>document.activeElement.id),"source");
    await select("heat","bias");
    assert.equal(await page.locator(".matrix td[class^='d']").count(),240);
    await select("heat","pred");
    await select("rank","wape");
    assert.match(await text(".ranking ol li:first-child strong"),/%$/);
    await select("rank","mae");
    await click("all");
    assert.equal(await page.locator("dialog li").count(),10);
    await click("rank-10-132");
    assert.equal(await page.inputValue("#zone"),"132");
    assert.equal(await page.locator(".matrix td").count(),24);
    await select("day",0);
    assert.equal((await exportRows()).length,721);
    await select("zone",0);
    assert.equal(await text(".ov-card[aria-pressed=true] .ov-card-score strong"),"19,75");

    await click("compare");
    await wait(".model-comparison");
    assert.equal(await page.locator(".model-comparison tbody tr").count(),6);
    assert.equal(await page.locator("#mc-period,#mc-zones").count(),0);
    assert.match(await text(".mc-scope"),/Cả tháng/);
    const scores=async()=> {
      const [header,...rows]=await exportRows();
      const fields=line=>line.replace(/^\uFEFF/,"").split(",").map(x=>x.replace(/^"|"$/g,""));
      const keys=fields(header);
      return rows.map(line=>Object.fromEntries(fields(line).map((v,i)=>[keys[i],v])));
    };
    const yellowScores=await scores();
    assert.equal(yellowScores.length,6);
    assert.ok(Math.abs(+yellowScores.find(r=>r.model==="RF–Chronos 50/50").MAE-19.228466855244456)<1e-10);
    await page.locator('[data-mc-model="tree"]').click();
    await wait("#mc-dialog[open]");
    assert.equal(await page.locator("#mc-body .line-chart").count(),1);
    await page.keyboard.press("Escape");
    await select("service","green");
    assert.ok(Math.abs(+(await scores()).find(r=>r.model==="RF–Chronos 50/50").MAE-1.703480169980479)<1e-10);
    await page.locator('[data-mc-variant="basic"]').click();
    assert.equal(await page.inputValue("#month"),"5");
    assert.equal(await page.isDisabled("#month"),true);
    assert.equal(await page.locator(".model-comparison tbody tr").count(),5);
    await page.locator('[data-mc-variant="optimized"]').click();
    await select("month",5);
    await click("overview");
    await wait("#plot");
    await select("month",6);
    await wait("#plot");
    assert.equal(await text(".ov-card[aria-pressed=true] .ov-card-score strong"),"1,74");
    await select("month",5);
    await wait("#plot");
    assert.equal(await page.locator("#model").count(),0);
    assert.match(await text(".modelLabel"),/Random Forest/);
    const scopeResponse=await (await page.request.get(base+"/api/green/5")).json();
    assert.deepEqual(Object.keys(scopeResponse.predictions),["rf"]);
    assert.equal(scopeResponse.baseline.length,scopeResponse.actual.length);
    for(const model of ["linear","ridge","tree","forest","bonus"]){
      await page.locator(`[data-mc-overview="${model}"]`).click();
      await wait("#plot");
      assert.equal(await page.locator(`[data-mc-overview="${model}"]`).getAttribute("aria-pressed"),"true");
      assert.equal((await exportRows()).length,7441);
    }
    await click("reset");
    await wait("#plot");
    await select("day",2);
    await click("plan");
    await wait("#summaryPlan");
    assert.equal(await page.locator(".shiftBars .hourBar").count(),24);
    assert.match(await text("#summaryPlan"),/Thiếu 47 xe/);
    await page.fill("#buffer","10");
    assert.match(await text("#summaryPlan"),/\+10%/);
    await page.fill("#buffer","0");
    assert.match(await text("#summaryPlan"),/Thiếu 47 xe/);
    assert.equal(await page.locator(".allocation tbody tr").count(),10);
    const initial=await exportRows();
    assert.equal(initial.length,11);
    await click("reveal");
    assert.match(await text("#checkPlan"),/3\.785/);
    assert.deepEqual(await exportRows(),initial);
    await page.fill("#cars-161","25");
    assert.match(await text("#move-161"),/8/);
    assert.ok((await page.locator(".transferList li").count())>0);
    await page.fill("#available","24");
    assert.equal(await page.isDisabled("#export"),true);
    assert.match(await text("#planError"),/vượt/);
    await click("clearCars");
    await page.fill("#capacity","0");
    assert.equal(await page.isDisabled("#export"),true);
    await page.fill("#capacity","2");
    for(const available of [0,1,49,166,167,200]){
      await page.fill("#available",String(available));
      const csvPlan=(await exportRows()).slice(1).map(row=>row.split(","));
      assert.equal(csvPlan.reduce((sum,row)=>sum+Number(row[14]),0)+Number(csvPlan[0][10]),available);
      assert.ok(csvPlan.every(r=>Number.isInteger(+r[14]) && +r[14]>=0 && +r[14]<=+r[12]));
    }
    await select("hour",12);
    assert.match(await text("#planTitle"),/12:00/);
    await click("upload");
    assert.equal(await page.isDisabled("#export"),true);
    await click("useSample");
    await wait("#planTitle");
    assert.match(await text("#planTitle"),/18:00 ngày 29\/06\/2023/);
    assert.match(await text("#importStatus"),/CSV mẫu/);
    const example=await exportRows();
    const june=await (await page.request.get(base+"/api/yellow/6")).json();
    assert.equal(example.length,11);
    for(const line of example.slice(1)){
      const row=line.split(",");
      assert.equal(row[3],"Random Forest V2 – F1");
      const index=(28*24+18)*10+june.zones.indexOf(+row[4]);
      assert.equal(+row[6],june.predictions.rf[index]);
    }
    await page.click(".whatIf summary");
    await page.fill("#wi-132","600");
    await click("rerunWhatIf");
    await wait("#resetWhatIf");
    assert.match(await text("#importStatus"),/kịch bản giờ gần nhất/);
    await click("resetWhatIf");
    await wait("#planTitle");
    const [sample]=await Promise.all([page.waitForEvent("download"),click("sample")]);
    const file=await readFile(await sample.path());
    const upload=async buffer=>{
      await page.setInputFiles("#historyFile",{name:"input.csv",mimeType:"text/csv",buffer});
      assert.equal(await page.isDisabled("#export"),true);
      await click("predict");
    };
    await upload(file);
    await wait("#planTitle");
    assert.deepEqual(await exportRows(),example);
    await upload(file.subarray(0,500));
    await wait("#importStatus.warning");
    assert.equal(await page.isVisible("#planTitle"),false);
    await select("service","green");
    await upload(file);
    await wait("#importStatus.warning");
    await click("useSample");
    await wait("#planTitle");
    assert.match((await exportRows())[1],/green,Random Forest V2 – F1/);
    await click("archive");
    await wait("#available");
    await click("reset");
    await wait("#available");
    await click("overview");
    await wait("#plot");
    for(const width of [1920,1440,1280,1024,768,390,320]){
      await page.setViewportSize({width,height:860});
      const failures=await page.evaluate(()=>{
        const failed=[];
        for(const e of document.querySelectorAll("button,select,a")){
          if(!e.getAttribute("aria-label") && !e.innerText.trim())failed.push(e.id);
        }
        if(document.documentElement.scrollWidth>innerWidth)failed.push("overflow");
        const scroll=document.querySelector(".scroll");
        scroll.scrollLeft=scroll.scrollWidth;
        const last=document.querySelector(".matrix td:last-child").getBoundingClientRect();
        if(last.right>scroll.getBoundingClientRect().right+1)failed.push("hour 23");
        return failed;
      });
      assert.deepEqual(failures,[],String(width)+": "+failures.join(","));
    }
    await page.setViewportSize({width:1280,height:800});
    await page.goto(base+"?view=plan&mode=archive&day=2&month=6&service=yellow");
    await wait("#planTitle");
    for(const mode of ["missing","empty","network","partial"]){
      await page.route("**/api/**",async route=>{
        if(mode==="network")return route.abort();
        if(mode==="empty")return route.fulfill({json:{actual:[]}});
        if(mode==="missing")return route.fulfill({status:422,json:{error:"Thiếu tệp"}});
        const json=await (await route.fetch()).json();
        delete json.predictions.rf;
        return route.fulfill({json});
      });
      await page.reload();
      await wait(".empty");
      assert.equal(await page.isDisabled("#export"),true);
      await page.unroute("**/api/**");
      await click("retry");
      await wait("#planTitle");
    }
    assert.deepEqual(errors,[]);
    console.log("PASS: multi-model comparison, RF routes, filters, plots, keyboard, dialogs, CSV, history, 7 widths and 4 failures");
  } finally {
    await browser.close();
  }
}
main().catch(error=>{console.error(error); process.exitCode=1;});
