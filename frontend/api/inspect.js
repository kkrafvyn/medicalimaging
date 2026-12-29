import { backendUrl, json, readBody, MAX_BYTES, waitForBackend } from './_backend.js';

export const config = { api: { bodyParser: false } };

export default async function handler(req, res) {
  if (req.method !== 'POST') { res.setHeader('Allow', 'POST'); return json(res, 405, { error: 'Method not allowed' }); }
  const origin = req.headers.origin;
  if (origin) {
    try {
      if (new URL(origin).host !== req.headers.host) return json(res, 403, { error: 'Origin not allowed' });
    } catch { return json(res, 403, { error: 'Origin not allowed' }); }
  }
  const token = process.env.MEDICAL_API_TOKEN || '';
  if (token.length < 32) return json(res, 503, { error: 'Image inspection is awaiting a secure backend connection. The image has not been uploaded.' });
  const type = (req.headers['content-type'] || '').split(';')[0];
  if (!['image/png', 'image/jpeg'].includes(type)) return json(res, 415, { error: 'Choose a PNG or JPEG image.' });
  try {
    const data = await readBody(req);
    const deadline = Date.now() + 55000;
    const base = backendUrl();
    await waitForBackend(base, deadline - 5000);
    const response = await fetch(`${base}/v1/images/inspect`, {
      method: 'POST', redirect: 'error', signal: AbortSignal.timeout(Math.max(1, deadline - Date.now())),
      headers: { 'Content-Type': type, Authorization: `Bearer ${token}` }, body: data
    });
    if (!response.ok) {
      const status = [413, 415, 422].includes(response.status) ? response.status : 502;
      return json(res, status, { error: status === 422 ? 'The backend could not validate this image. Try another PNG or JPEG.' : 'Image inspection is unavailable. Please try again.' });
    }
    const result = await response.json();
    return json(res, 200, { research_only: true, format: result.format, width: result.width, height: result.height,
      anatomy_identification: 'unavailable', findings_available: false,
      message: 'Image inspected. Automated anatomy identification and lesion localization require reviewed models.' });
  } catch (error) {
    if (error.message === 'too_large') return json(res, 413, { error: `Images must be no larger than ${MAX_BYTES / 1024 / 1024} MB.` });
    if (error.message === 'empty') return json(res, 422, { error: 'The image is empty.' });
    return json(res, 503, { error: 'The backend may be waking up. Please retry in a moment.' });
  }
}
