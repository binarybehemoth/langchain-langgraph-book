// The engine that useStream binds to React, run in Node: the
// page's transport against the real server on 127.0.0.1:21670.
import { serve } from "@hono/node-server";
import {
  CustomStreamOrchestrator, FetchStreamTransport,
} from "@langchain/langgraph-sdk/ui";
import { shop } from "./agent.ts";
import { app } from "./server.ts";

let cookie = "";                      // what a browser would keep
async function browser(url: string, init: RequestInit) {
  const sent = Object.keys(JSON.parse(String(init.body)));
  console.log("posts:", sent.join(", "));
  const headers = { ...(init.headers as object), cookie };
  const response = await fetch(url, { ...init, headers });
  const set = response.headers.get("set-cookie");
  if (set) cookie = set.split(";")[0];
  return response;
}

const engine = new CustomStreamOrchestrator({
  transport: new FetchStreamTransport({
    apiUrl: "http://127.0.0.1:21670/api/stream",
    fetch: browser }),
  onThreadId: (id) =>
    console.log("thread id from the page:", id.length, "chars"),
});

function show(from = 0) {             // what the page would draw
  for (const m of engine.messages.slice(from)) {
    const name = m.type === "tool" ? ` ${m.name}` : "";
    const text = m.text === "" ? "(no text)" : m.text;
    console.log(`  ${m.type}${name}: ${text}`.slice(0, 64));
  }
}

const idle = () => new Promise<void>((done) => {
  const check = () => {
    if (!engine.isLoading) { off(); done(); }
  };
  const off = engine.subscribe(check);
  check();
});

const server = serve(
  { fetch: app.fetch, port: 21670, hostname: "127.0.0.1" });
try {
  const words = { type: "human", content: "Refund my stove." };
  await engine.submit({ messages: [words] });
  show();
  const keys = Object.keys(engine.interrupt?.value ?? {});
  console.log("waits:", keys.join(" "));
  await engine.respond({ decisions: [{ type: "approve" }] });
  await idle();
  show(4);                            // the two new messages
  console.log(shop.refunds("LL-10423"));
} finally {
  server.close();                     // nothing left listening
}
