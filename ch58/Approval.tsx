// What waits for a person, and the two answers the server allows.
import type { UseStreamReturn } from "@langchain/react";

type Args = { order_id: string; amount: number };
type Ask = { name: string; args: Args };
export type Review = { action_requests: Ask[] };  // Python's keys
type Stream = UseStreamReturn<Record<string, unknown>, Review>;

export function Approval({ stream, staff }:
                         { stream: Stream; staff: boolean }) {
  const ask = stream.interrupt?.value?.action_requests[0];
  if (!ask) return null;
  if (!staff) return <p>A colleague is checking this.</p>;
  const decide = (decision: object) =>
    void stream.respond({ decisions: [decision] });
  const { order_id, amount } = ask.args;
  return (
    <section>
      <p>{ask.name} on {order_id}: USD {amount.toFixed(2)}</p>
      <button onClick={() => decide({ type: "approve" })}>
        Approve
      </button>
      <button onClick={() => decide({ type: "reject",
          message: "Please send the stove back first." })}>
        Reject
      </button>
    </section>
  );
}
