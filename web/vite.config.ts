import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Build straight into app/static so the FastAPI process serves the UI itself:
// one server, one URL, no separate frontend deployment.
export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "../app/static",
    emptyOutDir: true,
  },
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/health": "http://127.0.0.1:8000",
      "/ready": "http://127.0.0.1:8000",
    },
  },
});
