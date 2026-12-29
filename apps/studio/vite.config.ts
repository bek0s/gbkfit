// The page is built into the Python package (src/gbkfit_studio/page), with
// relative paths: the server serves it under a path of its own (/studio/).
// In development (npm run dev), the API goes to a server on this machine:
// the one of GBKFIT_SERVER (e.g. http://127.0.0.1:8766), or by default
// gbkfit-server --port 8765.
import process from 'node:process';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

export default defineConfig({
  plugins: [react()],
  base: './',
  // (the alias @/ of tsconfig.json)
  resolve: { tsconfigPaths: true },
  build: {
    outDir: 'src/gbkfit_studio/page',
    emptyOutDir: true,
    // (of the packages and the fonts that the page has in it)
    license: { fileName: 'licenses.md' },
    rolldownOptions: {
      output: {
        // (what several screens use is one file, not one for each part)
        codeSplitting: { groups: [{ name: 'parts', test: /\/web\//, minShareCount: 2 }] },
      },
    },
  },
  server: {
    proxy: { '/api': { target: process.env.GBKFIT_SERVER ?? 'http://127.0.0.1:8765', ws: true } },
  },
  // The tests read the styles as they are written
  test: { css: { include: /\.css/ } },
});
