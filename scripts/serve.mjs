// Serves web/ with the cross-origin isolation headers that shared memory requires, and gives the
// emulated phone its network connection.
// Usage: node scripts/serve.mjs [port]
import { createServer } from "node:http";
import { createReadStream } from "node:fs";
import { realpath, stat } from "node:fs/promises";
import { extname, join, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { attachProxy } from "./proxy.mjs";

const root = await realpath(fileURLToPath(new URL("../web", import.meta.url)));
const types = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json",
  ".wasm": "application/wasm",
};
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
  "Cross-Origin-Resource-Policy": "same-origin",
  "X-Content-Type-Options": "nosniff",
  "Cache-Control": "no-store",
};

/** Resolves a request path to a regular file inside web/, following links; null when there is none. */
async function find(url) {
  try {
    let path = join(root, decodeURIComponent(new URL(url, "http://localhost").pathname));
    if ((await stat(path)).isDirectory()) path = join(path, "index.html");
    path = await realpath(path);
    const info = await stat(path);
    return path.startsWith(root + sep) && info.isFile() ? { path, size: info.size, modified: info.mtime } : null;
  } catch {
    return null;
  }
}

const server = createServer(async (request, response) => {
  if (request.method !== "GET" && request.method !== "HEAD") {
    response.writeHead(405, { ...isolation, Allow: "GET, HEAD" }).end();
    return;
  }
  const file = await find(request.url);
  if (!file) {
    response.writeHead(404, { ...isolation, "Content-Type": "text/plain" }).end("Not found\n");
    return;
  }
  response.writeHead(200, {
    ...isolation,
    "Content-Type": types[extname(file.path)] ?? "application/octet-stream",
    "Content-Length": file.size,
    "Last-Modified": file.modified.toUTCString(),
  });
  if (request.method === "HEAD") response.end();
  else createReadStream(file.path).on("error", () => response.destroy()).pipe(response);
});

attachProxy(server);
const port = Number(process.argv[2] ?? 8080);
server.on("error", (error) => {
  console.error(`error: ${error.message}`);
  process.exit(1);
});
server.listen(port, "127.0.0.1", () => console.log(`http://localhost:${server.address().port}/`));
