import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In Docker, BACKEND_URL points at the backend service; locally it falls back to localhost.
const backend = process.env.BACKEND_URL || "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "0.0.0.0",
    port: 5173,
    proxy: {
      "/api": { target: backend, changeOrigin: true },
    },
  },
});
