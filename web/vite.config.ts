import { rmSync } from "node:fs";
import { resolve } from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

/** Keep `web/public/data/` for local `vite dev`, but exclude local shards from production `dist/` (served from R2). */
function excludeLocalDataShardsFromDist() {
  return {
    name: "exclude-local-data-shards-from-dist",
    apply: "build" as const,
    closeBundle() {
      rmSync(resolve(__dirname, "dist/data"), { recursive: true, force: true });
    },
  };
}

export default defineConfig({
  plugins: [react(), tailwindcss(), excludeLocalDataShardsFromDist()],
  build: {
    outDir: "dist",
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks: {
          echarts: ["echarts"],
          react_vendor: ["react", "react-dom", "@tanstack/react-table"],
        },
      },
    },
  },
});
