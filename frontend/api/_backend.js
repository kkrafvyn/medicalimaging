export const MAX_BYTES = 4 * 1024 * 1024;

export function backendUrl() {
  const url = new URL(process.env.BACKEND_URL || 'https://medicalimaging-y0jz.onrender.com');
  if (url.protocol !== 'https:') throw new Error('HTTPS backend required');
  return url.origin;
}

export function json(res, status, data) {
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader('Content-Type', 'application/json');
  return res.status(status).json(data);
}

export async function waitForBackend(base, deadline = Date.now() + 50000) {
  // Free Render instances can briefly return gateway errors while waking up.
  // Retry only the read-only health check; never replay an image submission.
  while (Date.now() < deadline) {
    try {
      const health = await fetch(`${base}/health`, {
        signal: AbortSignal.timeout(Math.min(10000, Math.max(1, deadline - Date.now()))),
        cache: 'no-store'
      });
      if (health.ok) return await health.json();
      if (![502, 503, 504].includes(health.status)) throw new Error('Backend health check failed');
    } catch (error) {
      if (error.message === 'Backend health check failed') throw error;
    }
    if (deadline - Date.now() < 2000) break;
    await new Promise(resolve => setTimeout(resolve, 2000));
  }
  throw new Error('Backend wake-up timed out');
}

export async function readBody(req) {
  const length = Number(req.headers['content-length'] || 0);
  if (length > MAX_BYTES) throw new Error('too_large');
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > MAX_BYTES) throw new Error('too_large');
    chunks.push(chunk);
  }
  if (!size) throw new Error('empty');
  return Buffer.concat(chunks);
}
