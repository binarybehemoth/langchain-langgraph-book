// A chat client for the terminal: node client.ts URL
import { events } from "./sse.ts";
import { empty, reduce, type View } from "./view.ts";

const url = process.argv[2];             // http://127.0.0.1:21580
if (!url) {
  console.error("usage: node client.ts http://127.0.0.1:21580");
  process.exit(2);
}
const ASK = "Please refund the dented stove of order LL-10423."
  + " My email is maya.ortiz@fernmail.example";

function post(path: string, body: unknown): Promise<Response> {
  return fetch(url + path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
}

function show(view: View, count: number): void {
  for (const call of view.calls) {
    console.log(`  tool ${call.name}: ${call.status}`);
  }
  for (const wish of view.waiting) {
    console.log(`  approve? ${wish.name}`);
    console.log(`  ${JSON.stringify(wish.args)}`);
  }
  for (const text of Object.values(view.text)) {
    console.log(`  assistant: ${text.slice(0, 48)}...`);
  }
  console.log(`  (${count} events)`);
}

async function run(thread: string, body: object): Promise<View> {
  const response = await post(`/threads/${thread}/runs/stream`, {
    assistant_id: "support",
    stream_mode: ["messages-tuple", "updates"],
    ...body,                             // input, or command
  });
  let view = empty();
  let count = 0;
  for await (const event of events(response)) {
    view = reduce(view, event);          // a page would render it
    count += 1;
  }
  show(view, count);                     // the terminal: the last
  return view;
}

const created = await post("/threads", {});       // a new thread
const thread: string = (await created.json()).thread_id;
console.log("Maya asks");
const input = { messages: [{ role: "user", content: ASK }] };
const view = await run(thread, { input });
if (view.waiting.length > 0) {
  console.log("Lena approves");
  const resume = { decisions: [{ type: "approve" }] };
  await run(thread, { command: { resume } });
}
