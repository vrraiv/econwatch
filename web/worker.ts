const SHORT_TTL_KEYS = new Set(["v1/manifest.json", "v1/reports/weekly_index.json"]);

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);

    if (!url.pathname.startsWith("/data/")) {
      return env.ASSETS.fetch(request);
    }

    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response(JSON.stringify({ error: "Method Not Allowed" }), {
        status: 405,
        headers: {
          "Content-Type": "application/json; charset=utf-8",
          Allow: "GET, HEAD",
        },
      });
    }

    const key = decodeURIComponent(url.pathname.slice("/data/".length)).replace(/^\/+/, "");
    if (!key || key.includes("..")) {
      return new Response(JSON.stringify({ error: "Invalid shard path" }), {
        status: 400,
        headers: { "Content-Type": "application/json; charset=utf-8" },
      });
    }

    const cacheControl = SHORT_TTL_KEYS.has(key)
      ? "public, max-age=60, stale-while-revalidate=300"
      : "public, max-age=300, stale-while-revalidate=3600";

    try {
      if (request.method === "HEAD") {
        const headObj = await env.ECONWATCH_DATA.head(key);
        if (!headObj) {
          return new Response(null, { status: 404 });
        }
        const headers = new Headers();
        headObj.writeHttpMetadata(headers);
        if (!headers.has("Content-Type")) {
          headers.set("Content-Type", "application/json; charset=utf-8");
        }
        headers.set("ETag", headObj.httpEtag);
        headers.set("Cache-Control", cacheControl);
        headers.set("Content-Length", String(headObj.size));
        return new Response(null, { status: 200, headers });
      }

      const object = await env.ECONWATCH_DATA.get(key, {
        onlyIf: request.headers,
      });

      if (object === null) {
        return new Response(JSON.stringify({ error: "Data shard not found", key }), {
          status: 404,
          headers: {
            "Content-Type": "application/json; charset=utf-8",
            "Cache-Control": "no-store",
          },
        });
      }

      const headers = new Headers();
      object.writeHttpMetadata(headers);
      if (!headers.has("Content-Type")) {
        headers.set("Content-Type", "application/json; charset=utf-8");
      }
      headers.set("ETag", object.httpEtag);
      headers.set("Cache-Control", cacheControl);

      if (!("body" in object) || object.body === null) {
        return new Response(null, { status: 304, headers });
      }

      return new Response(object.body, { status: 200, headers });
    } catch (err) {
      console.error(
        JSON.stringify({
          message: "R2 shard fetch failed",
          key,
          error: err instanceof Error ? err.message : String(err),
        }),
      );
      return new Response(JSON.stringify({ error: "Upstream storage error" }), {
        status: 502,
        headers: {
          "Content-Type": "application/json; charset=utf-8",
          "Cache-Control": "no-store",
        },
      });
    }
  },
} satisfies ExportedHandler<Env>;
