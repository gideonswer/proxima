import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// During development the site runs on :5173 and forwards API calls to the
// FastAPI server on :8000. In production FastAPI serves the built files itself.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/docs": "http://127.0.0.1:8000",
      "/openapi.json": "http://127.0.0.1:8000",
    },
  },
  build: { outDir: "dist", emptyOutDir: true },
});
