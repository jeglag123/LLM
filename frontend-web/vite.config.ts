import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

function manualChunks(id: string): string | undefined {
  const normalized = id.replace(/\\/g, "/");
  if (!normalized.includes("/node_modules/")) return undefined;
  const pkgPath = normalized.split("/node_modules/").pop() ?? "";
  const parts = pkgPath.split("/");
  const pkgName = parts[0].startsWith("@") ? `${parts[0]}/${parts[1] ?? ""}` : parts[0];

  if (pkgName === "echarts" || pkgName === "zrender") {
    return "vendor-echarts";
  }
  if (pkgName === "d3-force" || pkgName.startsWith("d3-")) {
    return "vendor-d3";
  }
  if (
    pkgName === "react" ||
    pkgName === "react-dom" ||
    pkgName === "react-router" ||
    pkgName === "react-router-dom" ||
    pkgName === "scheduler" ||
    pkgName.startsWith("@remix-run/")
  ) {
    return "vendor-react";
  }
  if (pkgName === "lucide-react") {
    return "vendor-icons";
  }
  return undefined;
}

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const proxy = {
    "/api": { target: env.VITE_PROXY_TARGET || "http://127.0.0.1:8000", changeOrigin: true },
  };
  return {
    plugins: [react()],
    server: {
      port: 5173,
      proxy,
    },
    preview: {
      proxy,
    },
    build: {
      rollupOptions: {
        output: {
          manualChunks,
        },
      },
    },
  };
});
