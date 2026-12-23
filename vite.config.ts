import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
export default defineConfig({
  plugins: [react()],
  // Three.js alone is about 500 kB. It loads after the panels.
  build: { chunkSizeWarningLimit: 600 },
  server: { proxy: { "/api": "http://127.0.0.1:8791" } },
});
