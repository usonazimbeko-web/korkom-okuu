// GitHub Pages өзү COOP/COEP аталыштарын бербейт. Бул service worker аларды кошот:
// ошондо браузер «crossOriginIsolated» болуп, кеп таануучу модель бир нече агымда 2–3 эсе тез иштейт.
// Иштебесе да программа иштей берет (бир агымда, жайыраак).
const ua = self.navigator.userAgent || '';
// Safari «credentialless» режимин билбейт.
const COEP = /Safari/.test(ua) && !/Chrome|Chromium|CriOS|Android|Edg/.test(ua) ? 'require-corp' : 'credentialless';

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));

self.addEventListener('fetch', (e) => {
  const r = e.request;
  if (r.cache === 'only-if-cached' && r.mode !== 'same-origin') return;
  const req = COEP === 'credentialless' && r.mode === 'no-cors' ? new Request(r, { credentials: 'omit' }) : r;
  e.respondWith(
    fetch(req).then((res) => {
      if (res.status === 0) return res;
      const h = new Headers(res.headers);
      h.set('Cross-Origin-Embedder-Policy', COEP);
      h.set('Cross-Origin-Opener-Policy', 'same-origin');
      h.set('Cross-Origin-Resource-Policy', 'cross-origin');
      return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
    }).catch((err) => {
      console.error('coi-sw', err);
      throw err;
    }),
  );
});
