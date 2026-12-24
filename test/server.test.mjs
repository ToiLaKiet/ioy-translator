import assert from "node:assert/strict";
import { once } from "node:events";
import { afterEach, test } from "node:test";
import { createServer } from "../server.mjs";

const servers = [];

async function serve(options) {
  const server = createServer(options);
  servers.push(server);
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  return `http://127.0.0.1:${server.address().port}`;
}

afterEach(async () => {
  await Promise.all(servers.splice(0).map((server) => new Promise((resolve) => server.close(resolve))));
});

test("serves the translator app", async () => {
  const origin = await serve();
  const response = await fetch(origin);
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type"), /text\/html/);
  assert.match(await response.text(), /Live Translator/);
});

test("validates text before calling the translation service", async () => {
  let called = false;
  const origin = await serve({
    translateUrl: "https://translator.example/translate",
    fetchImpl: async () => {
      called = true;
      return Response.json({ translatedText: "Hola" });
    },
  });
  const response = await fetch(`${origin}/api/translate`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ q: "", source: "en", target: "es" }),
  });
  assert.equal(response.status, 400);
  assert.equal(called, false);
});

test("forwards valid text and keeps the translation API key server-side", async () => {
  let received;
  const origin = await serve({
    translateUrl: "https://translator.example/translate",
    apiKey: "test-key",
    fetchImpl: async (url, options) => {
      received = { url, options };
      return Response.json({ translatedText: "Hola" });
    },
  });
  const response = await fetch(`${origin}/api/translate`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ q: " Hello ", source: "en", target: "es" }),
  });
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { translatedText: "Hola" });
  assert.equal(received.url, "https://translator.example/translate");
  assert.deepEqual(JSON.parse(received.options.body), {
    q: "Hello",
    source: "en",
    target: "es",
    format: "text",
    api_key: "test-key",
  });
});

test("returns a clear error if translation is not configured", async () => {
  const origin = await serve();
  const response = await fetch(`${origin}/api/translate`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ q: "Hello", source: "en", target: "es" }),
  });
  assert.equal(response.status, 503);
  assert.match((await response.json()).error, /not configured/);
});
