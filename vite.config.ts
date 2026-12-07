import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import fs from 'fs';
import path from 'path';
import {defineConfig} from 'vite';

export default defineConfig(() => {
  const dashboardStaticDir = path.resolve(__dirname, 'dashboard/static');
  return {
    plugins: [
      react(),
      tailwindcss(),
      // Serve dashboard/static/* at /static/* in dev and copy into dist/static/ on build
      // so the AI Studio preview renders the exact plain HTML + vanilla JS FastAPI dashboard.
      {
        name: 'serve-odc-dashboard-static',
        configureServer(server) {
          server.middlewares.use('/static', (req, res, next) => {
            const rel = (req.url || '/').split('?')[0].replace(/^\/+/, '');
            const filePath = path.resolve(dashboardStaticDir, rel);
            if (!filePath.startsWith(dashboardStaticDir) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
              return next();
            }
            const ext = path.extname(filePath).toLowerCase();
            const mime: Record<string, string> = {
              '.css': 'text/css; charset=utf-8',
              '.js': 'application/javascript; charset=utf-8',
              '.json': 'application/json; charset=utf-8',
              '.html': 'text/html; charset=utf-8',
            };
            res.setHeader('Content-Type', mime[ext] || 'application/octet-stream');
            fs.createReadStream(filePath).pipe(res);
          });
        },
        closeBundle(error?: Error): void {
          if (error) return;
          const distDir = path.resolve(__dirname, 'dist');
          const distStatic = path.resolve(distDir, 'static');
          if (fs.existsSync(distDir) && fs.existsSync(dashboardStaticDir)) {
            fs.cpSync(dashboardStaticDir, distStatic, {recursive: true, force: true});
          }
        },
      },
      {
        name: 'copy-unbundled-src-assets',
        apply: 'build',
        closeBundle(error?: Error): void {
          if (error) {
            return;
          }
          const distDir = path.resolve(__dirname, 'dist');
          const srcAssets = path.resolve(__dirname, 'src/assets');
          const distAssets = path.resolve(distDir, 'src/assets');
          if (fs.existsSync(distDir) && fs.existsSync(srcAssets)) {
            fs.cpSync(srcAssets, distAssets, {recursive: true, force: true});
          }
        },
      },
    ],
    resolve: {
      alias: {
        '@': path.resolve(__dirname, '.'),
      },
    },
    server: {
      hmr: process.env.DISABLE_HMR !== 'true',
      watch: process.env.DISABLE_HMR === 'true' ? null : {},
    },
  };
});
