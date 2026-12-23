import { defineConfig } from 'vite';

export default defineConfig({
  appType: 'mpa',                              // a missing file is a 404, not the start page
  base: './',                                  // the build also runs from a sub-path or a sandboxed page
  server: { port: 5173, strictPort: false, proxy: { '/ws': { target: 'ws://localhost:8787', ws: true }, '/times': 'http://localhost:8787', '/rooms': 'http://localhost:8787' } },
  build: { target: 'es2022', assetsDir: 'app', assetsInlineLimit: 0, chunkSizeWarningLimit: 2000, sourcemap: false },
  assetsInclude: ['**/*.glb'],
});
