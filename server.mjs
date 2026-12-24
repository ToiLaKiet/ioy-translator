import { createServer as createHttpServer } from "node:http";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
const publicFiles = new Map([
  ["/", ["index.html", "text/html; charset=utf-8"]],
  ["/app.js", ["app.js", "text/javascript; charset=utf-8"]],
  ["/styles.css", ["styles.css", "text/css; charset=utf-8"]],
]);
const maxBodyBytes = 10_000;

function sendJson(response, status, value) {
  response.writeHead(status, { "content-type": "application/json; charset=utf-8" });
  response.end(JSON.stringify(value));
}

async function readJson(request) {
  let body = "";
  for await (const chunk of request) {
    body += chunk;
    if (Buffer.byteLength(body) > maxBodyBytes) {
      const error = new Error("Request body is too large.");
      error.status = 413;
      throw error;
    }
  }
  try {
    return JSON.parse(body);
  } catch {
    const error = new Error("Request body must be valid JSON.");
    error.status = 400;
    throw error;
  }
}

export function createServer({
  fetchImpl = fetch,
  translateUrl = process.env.TRANSLATE_URL,
  apiKey = process.env.LIBRETRANSLATE_API_KEY,
} = {}) {
  return createHttpServer(async (request, response) => {
    const pathname = new URL(request.url, "http://localhost").pathname;

    if (pathname === "/api/translate") {
      if (request.method !== "POST") {
        response.setHeader("allow", "POST");
        sendJson(response, 405, { error: "Method not allowed." });
        return;
      }

      try {
        const { q, source, target } = await readJson(request);
        if (
          typeof q !== "string" ||
          q.trim().length === 0 ||
          q.length > 5_000 ||
          typeof source !== "string" ||
          typeof target !== "string" ||
          (!/^[a-z]{2,3}(?:-[A-Z]{2})?$/.test(source) && source !== "auto") ||
          !/^[a-z]{2,3}$/.test(target)
        ) {
          sendJson(response, 400, { error: "Provide text (up to 5,000 characters), a valid source, and a valid target language." });
          return;
        }
        if (!translateUrl) {
          sendJson(response, 503, { error: "Translation is not configured. Set TRANSLATE_URL on the server." });
          return;
        }

        const upstreamResponse = await fetchImpl(translateUrl, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({
            q: q.trim(),
            source,
            target,
            format: "text",
            ...(apiKey ? { api_key: apiKey } : {}),
          }),
        });
        if (!upstreamResponse.ok) {
          sendJson(response, 502, { error: "The translation service could not process this text." });
          return;
        }

        const result = await upstreamResponse.json();
        if (typeof result.translatedText !== "string") {
          sendJson(response, 502, { error: "The translation service returned an invalid response." });
          return;
        }
        sendJson(response, 200, { translatedText: result.translatedText });
      } catch (error) {
        sendJson(response, error.status ?? 502, {
          error: error.status ? error.message : "Could not reach the translation service.",
        });
      }
      return;
    }

    if (request.method !== "GET" || !publicFiles.has(pathname)) {
      response.writeHead(404);
      response.end("Not found");
      return;
    }

    const [fileName, contentType] = publicFiles.get(pathname);
    try {
      const content = await readFile(new URL(`./public/${fileName}`, import.meta.url));
      response.writeHead(200, {
        "content-type": contentType,
        "x-content-type-options": "nosniff",
      });
      response.end(content);
    } catch {
      response.writeHead(500);
      response.end("Could not load the app.");
    }
  });
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const port = Number(process.env.PORT ?? 3000);
  if (!Number.isInteger(port) || port < 1 || port > 65_535) {
    throw new Error("PORT must be an integer between 1 and 65535.");
  }
  createServer().listen(port, "127.0.0.1", () => {
    console.log(`Live Translator is ready at http://localhost:${port}`);
  });
}
