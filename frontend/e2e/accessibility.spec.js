import {test,expect} from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';
test('automated accessibility checks for workspace, catalog, training and locked jobs',async({page})=>{
  await page.route('**/api/status',route=>route.fulfill({json:{capabilities:{experimental_anatomy:true,supported_image_types:['CXR']},models:{models:[{name:'Fixture model',model_id:'fixture',version:'synthetic',region:'chest',experimental_enabled:true,description:'Synthetic model card',evaluation:{metrics:{balanced_accuracy:.8}},limitations:['Not clinically validated']}]}}}));
  await page.route('**/api/jobs**',route=>route.fulfill({json:{configured:true,requires_access:true}}));
  await page.goto('/');await expect(page.locator('#connection-label')).toHaveText('Connected');
  for(const name of ['Analyze','Models','Training','Jobs']){
    await page.getByRole('link',{name,exact:true}).click();
    if(name==='Jobs')await expect(page.locator('#jobs-access-form')).toBeVisible();
    const result=await new AxeBuilder({page}).withTags(['wcag2a','wcag2aa','wcag21aa','wcag22aa']).analyze();
    expect(result.violations.map(v=>({id:v.id,targets:v.nodes.map(n=>({target:n.target,reason:n.failureSummary}))}))).toEqual([]);
  }
});
