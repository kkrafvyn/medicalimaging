import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readdir,readFile} from 'node:fs/promises';
test('production runtime contains no test responses, images or fixture imports',async()=>{
  const root=new URL('../public/',import.meta.url);
  for(const name of await readdir(root)){
    assert.ok(!/fixture|mock|demo/i.test(name),name);
    if(!/\.(js|html|css)$/.test(name))continue;
    const text=await readFile(new URL(name,root),'utf8');
    assert.ok(!/fixture-model|SYNTHETIC TEST IMAGE|e2e\/fixtures|page\.route\(|route\.fulfill\(/.test(text),name);
    assert.ok(!/Â·|â€¦|â†/.test(text),'UTF-8 display text: '+name);
  }
});
test('deployment upload excludes tests and development servers',async()=>{
  const ignore=await readFile(new URL('../.vercelignore',import.meta.url),'utf8');
  assert.ok(ignore.includes('/*'));assert.ok(ignore.includes('!public'));assert.ok(ignore.includes('!api'));
  assert.ok(!ignore.includes('!e2e'));assert.ok(!ignore.includes('!tests'));
  const config=JSON.parse(await readFile(new URL('../vercel.json',import.meta.url),'utf8'));
  assert.equal(config.outputDirectory,'public');assert.equal(config.installCommand,'npm ci --omit=dev');
});
