import { defineConfig } from 'vite';

// Used by viz/render/render.mjs: no HMR and no file watching, so editing sources cannot reload the page mid-render.
export default defineConfig({
  server: { hmr: false, watch: null },
  logLevel: 'warn',
});
