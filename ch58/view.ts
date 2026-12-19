// From the server's events to what a chat page shows.
import type { ServerEvent } from "./sse.ts";

export type Call = { id: string; name: string; status: string };
export type Request = { name: string; args: unknown };
export type View = {
  text: Record<string, string>;      // message id -> text so far
  calls: Call[];                     // tool calls, in order
  waiting: Request[];                // what a person must decide
  error: string | null;
};

export const empty = (): View =>
  ({ text: {}, calls: [], waiting: [], error: null });

type Message = {
  id: string; type: string; content: string; status?: string;
  tool_call_id?: string; tool_calls?: { id: string; name: string }[];
};
type Step = { messages?: Message[] } | null;
type Wait = { value: { action_requests: Request[] } };

export function reduce(view: View, e: ServerEvent): View {
  const next: View = { ...view, text: { ...view.text },
                       calls: view.calls.map((c) => ({ ...c })) };
  if (e.event === "metadata") {              // a run starts
    next.waiting = [];
    next.error = null;
  } else if (e.event === "messages") {       // a piece of text
    const [piece] = e.data as [Message, unknown];
    if (piece.type === "AIMessageChunk" && piece.content) {
      const before = next.text[piece.id] ?? "";
      next.text[piece.id] = before + piece.content;
    }
  } else if (e.event === "updates") {        // a step has ended
    const update = e.data as Record<string, unknown>;
    for (const wait of (update.__interrupt__ ?? []) as Wait[]) {
      next.waiting = wait.value.action_requests;
    }
    for (const step of Object.values(update) as Step[]) {
      for (const m of step?.messages ?? []) {
        for (const { id, name } of m.tool_calls ?? []) {
          if (next.calls.some((c) => c.id === id)) continue;
          next.calls.push({ id, name, status: "running" });
        }
        for (const c of next.calls) {          // a result arrived
          if (c.id !== m.tool_call_id) continue;
          c.status = m.status === "error" ? "failed" : "done";
        }
      }
    }
  } else if (e.event === "error") {          // the run failed
    next.error = (e.data as { message: string }).message;
  }
  return next;
}
