import {test,expect} from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';
import {readFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
const image=fileURLToPath(new URL('./fixtures/research-fixture.png',import.meta.url));
const mask=(await readFile(new URL('./fixtures/candidate-mask.png',import.meta.url))).toString('base64');
const status={capabilities:{experimental_anatomy:true,supported_image_types:['ColorectalEndoscopy'],experimental_localization_scopes:[{image_type:'ColorectalEndoscopy',target:'Fixture candidate'}]},models:{models:[{model_id:'fixture-model',name:'Fixture research model',version:'fixture-v1',region:'colorectal',experimental_enabled:true,task:'localization',limitations:['Synthetic test fixture only'],evaluation:{metrics:{mean_dice:.7}}}]}};
const result={research_only:true,clinical_use:false,experimental:true,model_version:'fixture-v1',anatomy:{status:'predicted',image_type:'ColorectalEndoscopy',label:'Colorectal endoscopy',model_score:.85},localization:{status:'candidate',model_id:'fixture-highlight',label:'Synthetic candidate',mask_png_base64:mask,boxes:[{x:.44,y:.4,width:.12,height:.15}]},limitations:['Synthetic fixture only. Not a clinical test.']};
async function setup(page){
  await page.route('**/api/status',route=>route.fulfill({json:status}));
  await page.route('**/api/jobs**',route=>route.fulfill({status:503,json:{configured:false,error:'Cloud jobs are not connected.'}}));
  await page.goto('/');await expect(page.locator('#connection-label')).toHaveText('Connected');
}
async function choose(page){await page.locator('#file-input').setInputFiles(image);await expect(page.locator('#file-details')).toContainText('640 × 480');}
test('upload, consent, result, aligned viewer controls, compare and export',async({page},testInfo)=>{
  let submissions=0;await setup(page);
  await page.route('**/api/analyze',async route=>{submissions++;expect(route.request().headers()['x-research-mode']).toBe('experimental');await route.fulfill({json:result});});
  await choose(page);expect(submissions).toBe(0);await expect(page.locator('#inspect-button')).toBeDisabled();
  await expect(page.locator('[data-step=check]')).toHaveAttribute('aria-current','step');
  await page.locator('#research-mode').check();await page.locator('#inspect-button').click();
  await expect(page.locator('#results-section')).toBeVisible();await expect(page.locator('#analysis-overlay')).toBeVisible();expect(submissions).toBe(1);
  await expect(page.locator('#inspection-results')).toContainText('Not assessed:');await expect(page.locator('[data-step=review]')).toHaveAttribute('aria-current','step');
  await page.locator('#zoom-in').click();await expect(page.locator('#zoom-label')).toHaveText('125%');
  const before=await page.locator('#image-layer').getAttribute('style');
  await page.locator('#dropzone').focus();await page.keyboard.press('ArrowDown');
  expect(await page.locator('#image-layer').getAttribute('style')).not.toBe(before);
  const registration=await page.locator('#image-layer').evaluate(el=>{const a=el.querySelector('img').getBoundingClientRect(),b=el.querySelector('canvas').getBoundingClientRect();return Math.abs(a.x-b.x)+Math.abs(a.y-b.y)+Math.abs(a.width-b.width)+Math.abs(a.height-b.height);});expect(registration).toBeLessThan(1);
  await page.locator('#overlay-opacity').fill('35');await expect(page.locator('#analysis-overlay')).toHaveCSS('opacity','0.35');
  await page.locator('#compare-original').click();await expect(page.locator('#analysis-overlay')).toBeHidden();await page.locator('#compare-original').click();await expect(page.locator('#analysis-overlay')).toBeVisible();
  await page.locator('#toggle-overlay').click();await expect(page.locator('#analysis-overlay')).toBeHidden();await page.locator('#toggle-overlay').click();
  await page.locator('#reset-view').click();await expect(page.locator('#zoom-label')).toHaveText('100%');
  await page.locator('.context-details summary').click();await page.locator('#study-notes').fill('Synthetic export note');
  const downloadPromise=page.waitForEvent('download');await page.locator('#export-result').click();const download=await downloadPromise;
  const data=JSON.parse(await readFile(await download.path(),'utf8'));expect(data.clinical_use).toBe(false);expect(data.context.notes).toBe('Synthetic export note');expect(data.model_version).toBe('fixture-v1');
  await page.locator('.result-details summary').click();
  const a11y=await new AxeBuilder({page}).withTags(['wcag2a','wcag2aa','wcag21aa','wcag22aa']).analyze();
  expect(a11y.violations.map(v=>({id:v.id,targets:v.nodes.map(n=>n.target)}))).toEqual([]);
  await page.screenshot({path:testInfo.outputPath('workspace-result.png'),fullPage:true});
  await page.locator('#remove-file').click();await expect(page.locator('#results-section')).toBeHidden();await expect(page.locator('#empty-view')).toBeVisible();
});
test('wheel, pointer pan, keyboard fit and fullscreen',async({page},testInfo)=>{
  await setup(page);await choose(page);
  const stage=page.locator('#dropzone');await stage.hover();await page.mouse.wheel(0,-600);await expect(page.locator('#zoom-label')).not.toHaveText('100%');
  if(testInfo.project.name==='desktop'){
    const box=await stage.boundingBox();const before=await page.locator('#image-layer').getAttribute('style');
    await page.mouse.move(box.x+box.width/2,box.y+box.height/2);await page.mouse.down();await page.mouse.move(box.x+box.width/2+60,box.y+box.height/2+30);await page.mouse.up();expect(await page.locator('#image-layer').getAttribute('style')).not.toBe(before);
    await page.locator('#fullscreen-view').click();await expect.poll(()=>page.evaluate(()=>Boolean(document.fullscreenElement))).toBe(true);await page.keyboard.press('Escape');await expect.poll(()=>page.evaluate(()=>Boolean(document.fullscreenElement))).toBe(false);
  }else{
    await stage.scrollIntoViewIfNeeded();const box=await stage.boundingBox(),before=await page.locator('#image-layer').getAttribute('style');
    const cdp=await page.context().newCDPSession(page),x=box.x+box.width/2,y=box.y+box.height/2;
    await cdp.send('Input.dispatchTouchEvent',{type:'touchStart',touchPoints:[{x,y,id:1}]});
    await cdp.send('Input.dispatchTouchEvent',{type:'touchMove',touchPoints:[{x:x+50,y:y+35,id:1}]});
    await cdp.send('Input.dispatchTouchEvent',{type:'touchEnd',touchPoints:[]});
    expect(await page.locator('#image-layer').getAttribute('style')).not.toBe(before);await cdp.detach();
  }
  await stage.focus();await page.keyboard.press('0');await expect(page.locator('#zoom-label')).toHaveText('100%');
});
test('stop waiting discards late results and removal permits a new image',async({page})=>{
  await setup(page);
  let release;const delayed=new Promise(resolve=>release=resolve);
  await page.route('**/api/analyze',async route=>{await delayed;await route.fulfill({json:result}).catch(()=>{});});
  await choose(page);await page.locator('#research-mode').check();await page.locator('#inspect-button').click();await expect(page.locator('#cancel-analysis')).toBeVisible();
  await page.locator('#cancel-analysis').click();await expect(page.locator('#feedback')).toContainText('Processing may still continue');release();await expect(page.locator('#results-section')).toBeHidden();
  await page.locator('#remove-file').click();await choose(page);await expect(page.locator('#results-section')).toBeHidden();
});
test('abstention and unsupported highlighting never imply a normal image',async({page})=>{
  await setup(page);await page.route('**/api/analyze',route=>route.fulfill({json:{...result,anatomy:{status:'abstained',reason:'Outside model coverage'},localization:{status:'not_supported'}}}));
  await choose(page);await page.locator('#research-mode').check();await page.locator('#inspect-button').click();
  await expect(page.locator('#inspection-results')).toContainText('Identification abstained');await expect(page.locator('#inspection-results')).toContainText('Not assessed');await expect(page.locator('#analysis-overlay')).toBeHidden();await expect(page.locator('#feedback')).toContainText('not a negative medical finding');
});

test('analysis errors permit an explicit retry without automatic replay',async({page})=>{
  await setup(page);let calls=0;
  await page.route('**/api/analyze',route=>{calls++;return calls===1?route.fulfill({status:503,json:{error:'Synthetic service interruption'}}):route.fulfill({json:result});});
  await choose(page);await page.locator('#research-mode').check();await page.locator('#inspect-button').click();await expect(page.locator('#feedback')).toContainText('Synthetic service interruption');expect(calls).toBe(1);await expect(page.locator('#inspect-button')).toBeEnabled();await expect(page.locator('#results-section')).toBeHidden();
  await page.locator('#inspect-button').click();await expect(page.locator('#results-section')).toBeVisible();expect(calls).toBe(2);
});
test('invalid image, offline reconnect and stale catalog handling',async({page})=>{
  await setup(page);await page.locator('#file-input').setInputFiles({name:'scan.dcm',mimeType:'application/dicom',buffer:Buffer.from('not DICOM')});await expect(page.locator('#feedback')).toContainText('PNG or JPEG');
  await page.getByRole('link',{name:'Models',exact:true}).click();await expect(page.locator('#models-content')).toContainText('Fixture research model');
  await page.route('**/api/status',route=>route.fulfill({status:503,json:{error:'Offline fixture'}}));await page.locator('#connection-button').click();await expect(page.locator('#models-content')).toContainText('Service unavailable');await expect(page.locator('#models-content')).not.toContainText('Fixture research model');
  await page.getByRole('link',{name:'Analyze',exact:true}).click();await choose(page);await expect(page.locator('#action-hint')).toContainText('Service disconnected');await expect(page.locator('#research-mode')).toBeDisabled();
  await page.route('**/api/status',route=>route.fulfill({json:status}));await page.locator('#connection-button').click();await expect(page.locator('#research-mode')).toBeEnabled();
});
test('responsive layouts retain controls without horizontal overflow',async({page},testInfo)=>{
  await setup(page);
  for(const width of [320,375,768,1024,1440]){
    await page.setViewportSize({width,height:900});
    expect(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth)).toBe(true);
    await expect(page.locator('#choose-image')).toBeVisible();await expect(page.locator('#inspect-button')).toBeVisible();
    await page.getByRole('link',{name:'Jobs',exact:true}).click();await expect(page.locator('#jobs-feedback')).toContainText('not connected');
    expect(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth)).toBe(true);
    await page.getByRole('link',{name:'Analyze',exact:true}).click();
  }
  await page.setViewportSize(testInfo.project.use.viewport);await page.screenshot({path:testInfo.outputPath('workspace-empty.png'),fullPage:true});
});
