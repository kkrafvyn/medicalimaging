import { backendUrl, json, waitForBackend } from './_backend.js';

export default async function handler(req, res) {
  if (req.method !== 'GET') { res.setHeader('Allow', 'GET'); return json(res, 405, { error: 'Method not allowed' }); }
  try {
    const deadline = Date.now() + 55000;
    const base = backendUrl();
    const health = await waitForBackend(base, deadline - 5000);
    const signal = AbortSignal.timeout(Math.max(1, deadline - Date.now()));
    const [capabilities, models] = await Promise.all([
      fetch(`${base}/v1/capabilities`, { signal, cache: 'no-store' }),
      fetch(`${base}/v1/models`, { signal, cache: 'no-store' })
    ]);
    if (!capabilities.ok) throw new Error('Backend unavailable');
    return json(res, 200, {
      health, capabilities: await capabilities.json(),
      models: models.ok ? await models.json() : { models: [], training_available: false },
      inspection_configured: (process.env.MEDICAL_API_TOKEN || '').length >= 32
    });
  } catch {
    return json(res, 503, { error: 'The backend is waking up or temporarily unavailable. Please retry in a moment.' });
  }
}
