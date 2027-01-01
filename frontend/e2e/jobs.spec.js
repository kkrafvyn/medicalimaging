import {test,expect} from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';
const id='b5a090e8-1391-4604-9956-28b846189455',other='d69ac60d-83f6-453c-a4b6-494ea46281e3';
const model='fixture-model@'+'a'.repeat(64);
const row={id,model,device:'cuda',input_key:'b'.repeat(64),state:'queued',attempts:0,max_attempts:3,result_key:null,created_at:'2027-01-01T00:00:00Z'};
test('operator unlock, live states, pagination, submission, filters and lock',async({page},testInfo)=>{
  await page.addInitScript(()=>Object.defineProperty(navigator,'clipboard',{value:{writeText:async value=>{window.__copiedResult=value;}}}));
  let state='queued',submissions=0;
  await page.route('**/api/status',route=>route.fulfill({json:{capabilities:{},models:{models:[]}}}));
  await page.route('**/api/jobs**',async route=>{
    const req=route.request(),url=new URL(req.url());
    if(url.searchParams.has('connection'))return route.fulfill({json:{configured:true,requires_access:true}});
    expect(req.headers()['x-dashboard-access']).toBe('synthetic-operator-key');
    if(url.searchParams.has('models'))return route.fulfill({json:{models:[{id:model,devices:['cpu','cuda']}]}});
    if(req.method()==='POST'){submissions++;expect(req.postDataJSON()).toEqual({model,device:'cpu',input_key:'c'.repeat(64)});return route.fulfill({status:202,json:{id}});}
    const jobs=url.searchParams.has('before')?[{...row,id:other,state:'done',result_key:'results/fixture/immutable'}]:[{...row,state,attempts:state==='queued'?0:1}];
    return route.fulfill({json:{jobs,next_cursor:url.searchParams.has('before')?null:id}});
  });
  await page.goto('/#jobs');await expect(page.locator('#jobs-access-form')).toBeVisible();await expect(page.locator('#submit-job')).toBeDisabled();
  await page.locator('#jobs-access').fill('synthetic-operator-key');await page.getByRole('button',{name:'Unlock queue'}).click();await expect(page.locator('.job-state')).toHaveText('Queued');
  state='running';await page.locator('#refresh-jobs').click();await expect(page.locator('.job-state')).toHaveText('Running');await expect(page.locator('.job-row')).toContainText('1 / 3');
  await page.locator('#load-more-jobs').click();await expect(page.locator('.job-row')).toHaveCount(2);await expect(page.locator('#jobs-content')).toContainText('results/fixture/immutable');
  await page.locator('#job-filter').selectOption('done');await expect(page.locator('.job-row')).toHaveCount(1);await expect(page.locator('.job-state')).toHaveText('Completed');
  await page.getByRole('button',{name:'Copy result key'}).click();await expect(page.locator('#jobs-feedback')).toContainText('copied');expect(await page.evaluate(()=>window.__copiedResult)).toBe('results/fixture/immutable');
  const a11y=await new AxeBuilder({page}).withTags(['wcag2a','wcag2aa','wcag21aa','wcag22aa']).analyze();expect(a11y.violations.map(v=>({id:v.id,targets:v.nodes.map(n=>n.target)}))).toEqual([]);
  await page.locator('#job-model').selectOption(model);await page.locator('#job-device').selectOption('cpu');await page.locator('#job-input').fill('c'.repeat(64));await expect(page.locator('#submit-job')).toBeDisabled();await page.locator('#job-consent').check();await page.locator('#submit-job').click();await expect(page.locator('#jobs-feedback')).toContainText('accepted');expect(submissions).toBe(1);await expect(page.locator('#job-consent')).not.toBeChecked();
  await page.screenshot({path:testInfo.outputPath('jobs-dashboard.png'),fullPage:true});
  await page.locator('#lock-jobs').click();await expect(page.locator('.job-row')).toHaveCount(0);await expect(page.locator('#jobs-access-form')).toBeVisible();await expect(page.locator('#submit-job')).toBeDisabled();
  expect(await page.evaluate(()=>Object.keys(localStorage).length+Object.keys(sessionStorage).length)).toBe(0);
});
test('queue polling uses live data and stops after leaving the view',async({page})=>{
  await page.clock.install();let reads=0;
  await page.route('**/api/status',route=>route.fulfill({json:{capabilities:{},models:{models:[]}}}));
  await page.route('**/api/jobs**',route=>{
    const url=new URL(route.request().url());
    if(url.searchParams.has('connection'))return route.fulfill({json:{configured:true}});
    if(url.searchParams.has('models'))return route.fulfill({json:{models:[{id:model,devices:['cpu','cuda']}]}});
    reads++;return route.fulfill({json:{jobs:[{...row,state:reads>1?'done':'running',result_key:reads>1?'results/fixture':null}],next_cursor:null}});
  });
  await page.goto('/#jobs');await page.locator('#jobs-access').fill('synthetic-operator-key');await page.getByRole('button',{name:'Unlock queue'}).click();await expect(page.locator('.job-state')).toHaveText('Running');
  await page.locator('#job-model').selectOption(model);await page.locator('#job-device').selectOption('cuda');await page.locator('#job-input').fill('c'.repeat(64));
  await page.clock.fastForward(10001);await expect(page.locator('.job-state')).toHaveText('Completed');await expect(page.locator('#job-device')).toHaveValue('cuda');await expect(page.locator('#job-input')).toHaveValue('c'.repeat(64));
  await page.getByRole('link',{name:'Analyze',exact:true}).click();const before=reads;await page.clock.fastForward(30000);expect(reads).toBe(before);
});
test('unavailable queue never shows fabricated jobs or enabled submit controls',async({page})=>{
  await page.route('**/api/status',route=>route.fulfill({json:{capabilities:{},models:{models:[]}}}));await page.route('**/api/jobs**',route=>route.fulfill({status:503,json:{configured:false,error:'Cloud jobs are not connected.'}}));
  await page.goto('/#jobs');await expect(page.locator('#jobs-feedback')).toContainText('not connected');await expect(page.locator('#submit-job')).toBeDisabled();await expect(page.locator('.job-row')).toHaveCount(0);await expect(page.locator('#jobs-summary')).toBeHidden();
});

test('locking during a submission discards its late response and clears the form',async({page})=>{
  let release,entered;const delayed=new Promise(resolve=>release=resolve),started=new Promise(resolve=>entered=resolve);
  await page.route('**/api/status',route=>route.fulfill({json:{capabilities:{},models:{models:[]}}}));
  await page.route('**/api/jobs**',async route=>{
    const url=new URL(route.request().url());
    if(url.searchParams.has('connection'))return route.fulfill({json:{configured:true}});
    if(url.searchParams.has('models'))return route.fulfill({json:{models:[{id:model,devices:['cpu']}]}});
    if(route.request().method()==='POST'){entered();await delayed;return route.fulfill({status:202,json:{id}}).catch(()=>{});}
    return route.fulfill({json:{jobs:[],next_cursor:null}});
  });
  await page.goto('/#jobs');await page.locator('#jobs-access').fill('synthetic-operator-key');await page.getByRole('button',{name:'Unlock queue'}).click();await expect(page.locator('#job-model')).toBeEnabled();
  await page.locator('#job-model').selectOption(model);await page.locator('#job-input').fill('c'.repeat(64));await page.locator('#job-consent').check();await page.locator('#submit-job').click();await started;
  await page.locator('#lock-jobs').click();release();await expect(page.locator('#jobs-access-form')).toBeVisible();await expect(page.locator('#jobs-feedback')).toBeHidden();await expect(page.locator('#job-input')).toHaveValue('');await expect(page.locator('#job-consent')).not.toBeChecked();await expect(page.locator('#submit-job')).toBeDisabled();
});
