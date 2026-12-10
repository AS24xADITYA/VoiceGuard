import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'path';
// https://vitejs.dev/config/
export default defineConfig({
    plugins: [react()],
    resolve: {
        alias: {
            '@': path.resolve(__dirname, './src'),
        },
    },
    server: {
        port: 5173,
        proxy: {
            '/api': {
                target: 'http://localhost:8000',
                changeOrigin: true,
                configure: function (proxy) {
                    proxy.on('error', function (_err, _req, res) {
                        if (res && 'writeHead' in res && !res.headersSent) {
                            res.writeHead(503, { 'Content-Type': 'application/json' });
                            res.end(JSON.stringify({ error: 'Backend offline or unavailable' }));
                        }
                    });
                },
            },
            '/docs': {
                target: 'http://localhost:8000',
                changeOrigin: true,
                configure: function (proxy) {
                    proxy.on('error', function (_err, _req, res) {
                        if (res && 'writeHead' in res && !res.headersSent) {
                            res.writeHead(503, { 'Content-Type': 'text/plain' });
                            res.end('FastAPI docs unavailable while backend is offline.');
                        }
                    });
                },
            },
            '/openapi.json': {
                target: 'http://localhost:8000',
                changeOrigin: true,
                configure: function (proxy) {
                    proxy.on('error', function (_err, _req, res) {
                        if (res && 'writeHead' in res && !res.headersSent) {
                            res.writeHead(503, { 'Content-Type': 'application/json' });
                            res.end(JSON.stringify({ error: 'Backend offline' }));
                        }
                    });
                },
            },
        },
    },
});
