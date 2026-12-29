# Vendored front-end assets

Pinned, self-hosted third-party libraries for the admin dashboard. **No CDN, no data-URI, no Node build**
— files are committed here and served by the backend at `/admin/vendor/<name>` (whitelisted, long-cached).
To upgrade: drop in the new versioned file, update the whitelist in `backend/server.py` (`_VENDOR_ASSETS`),
update the `<script>` filename in `frontend/admin.html`, and update this manifest.

| asset | library | version | license | source | sha256 |
|---|---|---|---|---|---|
| `echarts-5.5.1.min.js` | Apache ECharts | 5.5.1 | Apache-2.0 | https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js | `e84270bd0cd5bdf60fefc26d00c2a391cb2e81f4d26a7a9ee16185a54773a3cf` |

ECharts is Apache-2.0; its full license header is preserved at the top of the minified file.
