const SHORT_TTL_KEYS = new Set(["v1/manifest.json", "v1/reports/weekly_index.json"]);

function jsonError(status: number, body: Record<string, unknown>, extraHeaders?: Record<string, string>): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "X-Content-Type-Options": "nosniff",
      "Cache-Control": "no-store",
      ...(extraHeaders ?? {}),
    },
  });
}

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    const url = new URL(request.url);

    if (!url.pathname.startsWith("/data/")) {
      return env.ASSETS.fetch(request);
    }

    if (request.method !== "GET" && request.method !== "HEAD") {
      return jsonError(405, { error: "Method Not Allowed" }, { Allow: "GET, HEAD" });
    }

    let key: string;
    try {
      key = decodeURIComponent(url.pathname.slice("/data/".length)).replace(/^\/+/, "");
    } catch {
      return jsonError(400, { error: "Malformed URL encoding in shard path" });
    }

    if (!key || !key.startsWith("v1/") || key.includes("..")) {
      return jsonError(400, { error: "Invalid shard path" });
    }

    const cacheControl = SHORT_TTL_KEYS.has(key)
      ? "public, max-age=60, stale-while-revalidate=300"
      : "public, max-age=300, stale-while-revalidate=3600";

    const cache = (caches as unknown as { default: Cache }).default;
    const isConditional = request.headers.has("If-None-Match") || request.headers.has("If-Modified-Since");
    const cacheKey = new Request(url.toString(), { method: "GET" });

    try {
      if (request.method === "GET" && !isConditional) {
        const cached = await cache.match(cacheKey);
        if (cached) {
          return cached;
        }
      }

      if (request.method === "HEAD") {
        const headObj = await env.ECONWATCH_DATA.head(key);
        if (!headObj) {
          return new Response(null, {
            status: 404,
            headers: { "X-Content-Type-Options": "nosniff" },
          });
        }
        const headers = new Headers();
        headObj.writeHttpMetadata(headers);
        if (!headers.has("Content-Type")) {
          headers.set("Content-Type", "application/json; charset=utf-8");
        }
        headers.set("X-Content-Type-Options", "nosniff");
        headers.set("ETag", headObj.httpEtag);
        headers.set("Cache-Control", cacheControl);
        headers.set("Content-Length", String(headObj.size));
        return new Response(null, { status: 200, headers });
      }

      const object = await env.ECONWATCH_DATA.get(key, {
        onlyIf: request.headers,
      });

      if (object === null) {
        return jsonError(404, { error: "Data shard not found", key });
      }

      const headers = new Headers();
      object.writeHttpMetadata(headers);
      if (!headers.has("Content-Type")) {
        headers.set("Content-Type", "application/json; charset=utf-8");
      }
      headers.set("X-Content-Type-Options", "nosniff");
      headers.set("ETag", object.httpEtag);
      headers.set("Cache-Control", cacheControl);

      if (!("body" in object) || object.body === null) {
        return new Response(null, { status: 304, headers });
      }

      const response = new Response(object.body, { status: 200, headers });
      if (!isConditional) {
        ctx.waitUntil(cache.put(cacheKey, response.clone()));
      }
      return response;
    } catch (err) {
      console.error(
        JSON.stringify({
          message: "R2 shard fetch failed",
          key,
          error: err instanceof Error ? err.message : String(err),
        }),
      );
      return jsonError(502, { error: "Upstream storage error" });
    }
  },
} satisfies ExportedHandler<Env>;
