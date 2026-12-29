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
