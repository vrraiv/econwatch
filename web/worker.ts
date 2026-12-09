const SHORT_TTL_KEYS = new Set(["v1/manifest.json", "v1/reports/weekly_index.json"]);
const DEFAULT_GH_REPO = "vrraiv/econwatch";
const DEFAULT_GH_WORKFLOW = "econwatch-refresh.yml";

interface WorkerEnv extends Env {
  GH_WORKFLOW_TOKEN?: string;
  GH_REPO?: string;
  GH_WORKFLOW_FILE?: string;
}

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
  async fetch(request: Request, env: WorkerEnv, ctx: ExecutionContext): Promise<Response> {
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

    const isShortTtl = SHORT_TTL_KEYS.has(key);
    const cacheControl = isShortTtl
      ? "public, max-age=0, must-revalidate"
      : "public, max-age=300, stale-while-revalidate=3600";

    const cache = (caches as unknown as { default: Cache }).default;
    const isConditional = request.headers.has("If-None-Match") || request.headers.has("If-Modified-Since");
    const cacheKey = new Request(url.toString(), { method: "GET" });

    try {
      if (request.method === "GET" && !isConditional && !isShortTtl) {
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
      if (!isConditional && !isShortTtl) {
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

  async scheduled(controller: ScheduledController, env: WorkerEnv, _ctx: ExecutionContext): Promise<void> {
    const token = env.GH_WORKFLOW_TOKEN?.trim();
    if (!token) {
      console.warn(
        JSON.stringify({
          message: "Skipping scheduled GitHub workflow dispatch: GH_WORKFLOW_TOKEN secret not configured",
          cron: controller.cron,
        }),
      );
      return;
    }

    const repo = env.GH_REPO?.trim() || DEFAULT_GH_REPO;
    const workflow = env.GH_WORKFLOW_FILE?.trim() || DEFAULT_GH_WORKFLOW;
    const endpoint = `https://api.github.com/repos/${repo}/actions/workflows/${workflow}/dispatches`;

    const resp = await fetch(endpoint, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        Accept: "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
        "User-Agent": "econwatch-cloudflare-worker",
      },
      body: JSON.stringify({
        ref: "main",
        inputs: {
          mode: "markets_only",
          edition: "auto",
          open_pr: "false",
        },
      }),
    });

    if (!resp.ok) {
      const errText = await resp.text();
      console.error(
        JSON.stringify({
          message: "GitHub workflow_dispatch failed",
          cron: controller.cron,
          status: resp.status,
          repo,
          workflow,
          body: errText.slice(0, 500),
        }),
      );
      throw new Error(`GitHub workflow_dispatch failed with HTTP ${resp.status}`);
    }

    console.log(
      JSON.stringify({
        message: "Dispatched GitHub Actions markets_only refresh",
        cron: controller.cron,
        repo,
        workflow,
        status: resp.status,
      }),
    );
  },
} satisfies ExportedHandler<WorkerEnv>;
