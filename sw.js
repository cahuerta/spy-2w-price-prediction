// Siempre busca lo más nuevo en internet; si no hay conexión, muestra lo último que se vio.
const CACHE = "predictiva-v3";
self.addEventListener("install", e => self.skipWaiting());
self.addEventListener("activate", e => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET") return;
  const clave = e.request.url.split("?")[0];
  e.respondWith(fetch(e.request, { cache: "no-cache" }).then(r => {
    const copia = r.clone();
    caches.open(CACHE).then(c => c.put(clave, copia));
    return r;
  }).catch(() => caches.match(clave)));
});
