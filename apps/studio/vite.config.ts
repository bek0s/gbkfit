// The page is built into the Python package, in src/gbkfit_studio/page. Its paths are relative,
// because the server serves the page below /studio/. `npm run dev` sends the requests of the API to
// a server on this machine, by default to the one on port 8765. GBKFIT_SERVER can name another,
// e.g. http://127.0.0.1:8766.
import process from 'node:process';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

export default defineConfig({
  plugins: [react()],
  base: './',
  // The alias @/ comes from tsconfig.json
  resolve: { tsconfigPaths: true },
  build: {
    outDir: 'src/gbkfit_studio/page',
    emptyOutDir: true,
    // The licenses of the packages and fonts in the built page
    license: { fileName: 'licenses.md' },
    rolldownOptions: {
      output: {
        // Code that several screens use goes into one file, not into a file for each part
        codeSplitting: { groups: [{ name: 'parts', test: /\/web\//, minShareCount: 2 }] },
      },
    },
  },
  server: {
    proxy: { '/api': { target: process.env.GBKFIT_SERVER ?? 'http://127.0.0.1:8765', ws: true } },
  },
  // Some tests read the stylesheets
  test: { css: { include: /\.css/ } },
});
