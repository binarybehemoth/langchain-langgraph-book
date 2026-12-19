// The server: one route that streams a run, and the built page.
import { randomUUID } from "node:crypto";
import { serve } from "@hono/node-server";
import { serveStatic } from "@hono/node-server/serve-static";
import { Command } from "@langchain/langgraph";
import { Hono } from "hono";
import { getCookie, setCookie } from "hono/cookie";
import { z } from "zod";
import { agentFor } from "./agent.ts";

const Body = z.object({                 // what a page may send
  input: z.object({ messages: z.array(
    z.object({ content: z.string() })).min(1) }).nullish(),
  command: z.object({ resume: z.unknown() }).nullish(),
  config: z.object({
    configurable: z.object({ thread_id: z.string().min(1) }) }),
});                                     // other keys are dropped
const owners = new Map<string, string>();   // thread -> session
export const app = new Hono();

app.post("/api/stream", async (c) => {
  let session = getCookie(c, "sid");
  if (session === undefined) {
    session = randomUUID();
    setCookie(c, "sid", session,
      { httpOnly: true, sameSite: "Strict", path: "/api" });
  }
  const body = Body.safeParse(await c.req.json());
  if (!body.success) return c.json({ error: "bad_request" }, 400);
  const { input, command, config } = body.data;
  const thread = config.configurable.thread_id;
  if ((owners.get(thread) ?? session) !== session) {
    return c.json({ error: "not_found" }, 404);     // not yours
  }
  const words = input?.messages.at(-1)?.content;
  if (command?.resume === undefined && words === undefined) {
    return c.json({ error: "bad_request" }, 400);
  }
  owners.set(thread, session);          // the first one owns it
  const agent = await agentFor(thread);
  const stream = await agent.stream(
    command?.resume !== undefined
      ? new Command({ resume: command.resume })    // an answer
      : { messages: [{ role: "user", content: String(words) }] },
    { configurable: { thread_id: thread },        // nothing else
      streamMode: ["values", "messages", "updates"],
      encoding: "text/event-stream",
      signal: c.req.raw.signal });      // stop() aborts the run
  return c.body(stream, 200, {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no" });       // proxies: do not buffer
});

if (import.meta.main) {                 // node server.ts 21670
  const port = Number(process.argv[2]);
  if (!port) {
    console.log("usage: node server.ts <port>");
    process.exit(2);
  }
  app.use("/*", serveStatic({ root: "./web/dist" }));  // the page
  serve({ fetch: app.fetch, port, hostname: "127.0.0.1" },
    () => console.log(`listening on http://127.0.0.1:${port}`));
}
