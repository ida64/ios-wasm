// Makes network connections for the emulated phone, because a web page cannot open its own.
// The page talks to it over a WebSocket at /net; crates/net/src/lib.rs describes the messages.
// scripts/serve.mjs includes it. For a page from another server, run it by itself on the computer with the browser.
// Usage: node proxy.mjs <origin of the page, such as https://example.com>
import { createHash } from "node:crypto";
import { createSocket } from "node:dgram";
import { getServers } from "node:dns";
import { realpathSync } from "node:fs";
import { createServer } from "node:http";
import { BlockList, connect, isIPv4 } from "node:net";
import { fileURLToPath } from "node:url";

/** Keep in step with web/runtime.js. */
const PORT = 8042;

const OPEN = 1;
const DATA = 2;
const END = 3;
const ABORT = 4;
const TAKEN = 5;
const DATAGRAM = 6;
/** Stop reading from the network with this much under way to the page; below WINDOW in lib.rs. */
const HIGH_WATER = 128 << 10;
const MAX_MESSAGE = 1 << 20;
const MAX_CONNECTIONS = 256;
const MAX_UDP_PORTS = 128;
const UDP_IDLE_MS = 60_000;
/** The router's address stands for this computer's name server. */
const ROUTER = "10.0.2.2";
const DNS_PORT = 53;

// Programs in the phone may reach the internet, but not this computer or the network it is in.
const blocked = new BlockList();
for (const [net, bits] of [
  ["0.0.0.0", 8], ["10.0.0.0", 8], ["100.64.0.0", 10], ["127.0.0.0", 8], ["169.254.0.0", 16], ["172.16.0.0", 12],
  ["192.0.0.0", 24], ["192.168.0.0", 16], ["198.18.0.0", 15], ["224.0.0.0", 4], ["240.0.0.0", 4],
]) blocked.addSubnet(net, bits);

/** Where a connection to `host` really goes; null if it is not allowed. */
export function destination(host, port, nameServers = getServers()) {
  if (host === ROUTER) return port === DNS_PORT ? { host: nameServers.find((s) => isIPv4(s)) ?? "1.1.1.1", port } : null;
  return port === 0 || blocked.check(host) ? null : { host, port };
}

/** Only pages from this server or `origin` may use the proxy, and only under a local name (DNS rebinding). */
export function allowed({ headers }, origin) {
  const host = headers.host ?? "";
  return /^(localhost|127\.0\.0\.1)(:\d+)?$/.test(host) && (headers.origin === `http://${host}` || (origin !== undefined && headers.origin === origin));
}

/** Splits a stream into WebSocket messages. Calls `onMessage`, `onPing` and `onClose`. */
export function frameReader({ onMessage, onPing, onClose }) {
  let pending = Buffer.alloc(0);
  let parts = [];
  let size = 0;
  let closed = false;
  const close = () => ((closed = true), onClose());
  return (chunk) => {
    pending = pending.length ? Buffer.concat([pending, chunk]) : chunk;
    while (!closed && pending.length >= 2) {
      const [first, second] = pending;
      let length = second & 0x7f;
      let at = 2;
      if (length === 126) {
        if (pending.length < 4) return;
        length = pending.readUInt16BE(2);
        at = 4;
      } else if (length === 127) {
        if (pending.length < 10) return;
        length = Number(pending.readBigUInt64BE(2));
        at = 10;
      }
      // Browsers always mask, and nothing here needs large messages.
      if (!(second & 0x80) || length > MAX_MESSAGE) return close();
      if (pending.length < at + 4 + length) return;
      const mask = pending.subarray(at, at + 4);
      const data = Buffer.from(pending.subarray(at + 4, at + 4 + length));
      for (let i = 0; i < length; i++) data[i] ^= mask[i & 3];
      pending = pending.subarray(at + 4 + length);
      const kind = first & 0x0f;
      if (kind === 8) return close();
      if (kind === 9) onPing(data);
      else if (kind <= 2) {
        parts.push(data);
        size += length;
        if (size > MAX_MESSAGE) return close();
        if (first & 0x80) {
          onMessage(parts.length === 1 ? data : Buffer.concat(parts));
          parts = [];
          size = 0;
        }
      }
    }
  };
}

function frame(kind, data) {
  const head = Buffer.alloc(data.length < 126 ? 2 : data.length < 65536 ? 4 : 10);
  head[0] = 0x80 | kind;
  if (head.length === 2) head[1] = data.length;
  else if (head.length === 4) {
    head[1] = 126;
    head.writeUInt16BE(data.length, 2);
  } else {
    head[1] = 127;
    head.writeBigUInt64BE(BigInt(data.length), 2);
  }
  return Buffer.concat([head, data]);
}

const u16 = (value) => Buffer.from([value & 0xff, value >> 8]);
const u32 = (value) => {
  const out = Buffer.alloc(4);
  out.writeUInt32LE(value);
  return out;
};
const address = (bytes) => bytes.join(".");

/** One page's connections. `send` delivers a message to the page. */
class Connections {
  #tcp = new Map();
  #udp = new Map();

  constructor(send) {
    this.send = (kind, ...parts) => send(Buffer.concat([Buffer.from([kind]), ...parts]));
  }

  message(data) {
    if (data[0] === DATAGRAM) {
      if (data.length >= 9) this.#datagram(data.readUInt16LE(1), address(data.subarray(3, 7)), data.readUInt16LE(7), data.subarray(9));
      return;
    }
    if (data.length < 5) return;
    const id = data.readUInt32LE(1);
    const rest = data.subarray(5);
    if (data[0] === OPEN) {
      if (rest.length === 6 && !this.#tcp.has(id)) this.#open(id, address(rest.subarray(0, 4)), rest.readUInt16LE(4));
      return;
    }
    const connection = this.#tcp.get(id);
    if (!connection) return;
    const { socket } = connection;
    if (data[0] === DATA) socket.write(rest, (error) => error || this.send(TAKEN, u32(id), u32(rest.length)));
    else if (data[0] === END) socket.end();
    else if (data[0] === ABORT) {
      this.#tcp.delete(id);
      socket.destroy();
    } else if (data[0] === TAKEN && rest.length === 4) {
      connection.ahead -= rest.readUInt32LE(0);
      if (connection.ahead < HIGH_WATER) socket.resume();
    }
  }

  #open(id, host, port) {
    const target = this.#tcp.size < MAX_CONNECTIONS ? destination(host, port) : null;
    if (!target) return this.send(ABORT, u32(id));
    const socket = connect({ ...target, allowHalfOpen: true, noDelay: true });
    const connection = { socket, ahead: 0 };
    this.#tcp.set(id, connection);
    socket.on("data", (data) => {
      connection.ahead += data.length;
      if (connection.ahead >= HIGH_WATER) socket.pause();
      this.send(DATA, u32(id), data);
    });
    socket.on("end", () => this.#tcp.has(id) && this.send(END, u32(id)));
    socket.on("error", () => {}); // "close" follows
    socket.on("close", (failed) => {
      if (this.#tcp.delete(id) && failed) this.send(ABORT, u32(id));
    });
  }

  #datagram(guestPort, host, port, data) {
    const target = destination(host, port);
    if (!target) return;
    let entry = this.#udp.get(guestPort);
    if (!entry) {
      // Name lookups may each use a new port, so the one unused for longest makes room.
      if (this.#udp.size === MAX_UDP_PORTS) this.#closeUdp(this.#udp.keys().next().value);
      const socket = createSocket("udp4");
      entry = { socket, peers: new Map(), timer: setTimeout(() => this.#closeUdp(guestPort), UDP_IDLE_MS) };
      const { peers } = entry;
      socket.on("error", () => this.#closeUdp(guestPort));
      socket.on("message", (reply, from) => {
        // Answers come from the address that the phone asked; nobody else gets in.
        const peer = peers.get(`${from.address}:${from.port}`);
        if (peer) this.send(DATAGRAM, u16(guestPort), Buffer.from(peer.host.split(".").map(Number)), u16(peer.port), reply);
      });
    }
    // Last in the map is the one used last.
    this.#udp.delete(guestPort);
    this.#udp.set(guestPort, entry);
    entry.timer.refresh();
    entry.peers.set(`${target.host}:${target.port}`, { host, port });
    entry.socket.send(data, target.port, target.host, () => {});
  }

  #closeUdp(guestPort) {
    const entry = this.#udp.get(guestPort);
    if (!entry) return;
    this.#udp.delete(guestPort);
    clearTimeout(entry.timer);
    entry.socket.close();
  }

  close() {
    for (const { socket } of this.#tcp.values()) socket.destroy();
    this.#tcp.clear();
    for (const port of [...this.#udp.keys()]) this.#closeUdp(port);
  }
}

/** Handles WebSocket requests for /net on an HTTP server, from its own pages and those of `origin`. */
export function attachProxy(server, origin) {
  server.on("upgrade", (request, socket, head) => {
    socket.on("error", () => {});
    const key = request.headers["sec-websocket-key"];
    if (request.url !== "/net" || !key || !allowed(request, origin)) {
      socket.end("HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n");
      return;
    }
    const accept = createHash("sha1").update(`${key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`).digest("base64");
    socket.write(`HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`);
    socket.setNoDelay(true);
    const connections = new Connections((data) => socket.writable && socket.write(frame(2, data)));
    const read = frameReader({
      onMessage: (data) => connections.message(data),
      onPing: (data) => socket.write(frame(10, data)),
      onClose: () => socket.end(frame(8, Buffer.alloc(0))),
    });
    // A page that vanished without a word leaves the socket half open.
    socket.on("end", () => socket.end());
    socket.on("close", () => connections.close());
    socket.on("data", read);
    if (head.length) read(head);
  });
}

function main([page]) {
  const url = URL.canParse(page) ? new URL(page) : null;
  if (!/^https?:$/.test(url?.protocol)) {
    console.error("usage: node proxy.mjs <origin of the page, such as https://example.com>");
    process.exit(2);
  }
  const server = createServer((_, response) => response.writeHead(404).end());
  attachProxy(server, url.origin);
  server.on("error", (error) => {
    console.error(`error: ${error.message}`);
    process.exit(1);
  });
  server.listen(PORT, "127.0.0.1", () => console.log(`Connecting phones on ${url.origin} to the internet. Press Ctrl+C to stop.`));
}

if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) main(process.argv.slice(2));
