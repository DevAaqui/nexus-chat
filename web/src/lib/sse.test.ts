import assert from "node:assert/strict";
import { test } from "node:test";

import { SSEParser, readSSE } from "./sse.ts";

test("parses frames split across arbitrary chunk boundaries", () => {
  const parser = new SSEParser();
  const raw =
    'event: token\ndata: {"text":"Hel"}\n\nevent: token\ndata: {"text":"lo"}\n\nevent: done\ndata: {}\n\n';
  const out = [];
  for (let i = 0; i < raw.length; i += 7) out.push(...parser.push(raw.slice(i, i + 7)));
  assert.deepEqual(
    out.map((m) => [m.event, JSON.parse(m.data)]),
    [
      ["token", { text: "Hel" }],
      ["token", { text: "lo" }],
      ["done", {}],
    ],
  );
});

test("ignores comments, joins multi-line data and handles CRLF", () => {
  const parser = new SSEParser();
  const out = parser.push(": keep-alive\r\n\r\ndata: line one\r\ndata: line two\r\n\r\n");
  assert.deepEqual(out, [{ event: "message", data: "line one\nline two" }]);
});

test("readSSE drains a ReadableStream including a final unterminated frame", async () => {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(encoder.encode("event: meta\ndata: 1\n\n"));
      controller.enqueue(encoder.encode("event: done\ndata: 2"));
      controller.close();
    },
  });
  const seen: string[] = [];
  await readSSE(body, (m) => seen.push(`${m.event}:${m.data}`));
  assert.deepEqual(seen, ["meta:1", "done:2"]);
});
