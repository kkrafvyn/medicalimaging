import { defineConfig } from '@playwright/test';
export default defineConfig({
  testDir:'./e2e', fullyParallel:true, workers:2, timeout:30000,
  reporter:[['list']],outputDir:'./test-results',
  use:{baseURL:'http://127.0.0.1:4173',trace:'retain-on-failure',screenshot:'only-on-failure',
    ...(process.env.PLAYWRIGHT_CHANNEL?{channel:process.env.PLAYWRIGHT_CHANNEL}:{})},
  projects:[
    {name:'desktop',use:{viewport:{width:1440,height:1000}}},
    {name:'mobile',use:{viewport:{width:375,height:812},isMobile:true,hasTouch:true,deviceScaleFactor:1}}
  ],
  webServer:{command:'node dev-server.mjs',url:'http://127.0.0.1:4173',reuseExistingServer:!process.env.CI}
});
