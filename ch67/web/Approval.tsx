// The question that waits, with the two answers the agent allows.
import type { UseStreamReturn } from "@langchain/react";
import type { HITLRequest } from "langchain";
import type { State } from "./App.tsx";

type Stream = UseStreamReturn<State, HITLRequest>;

export function Approval({ stream }: { stream: Stream }) {
  const ask = stream.interrupt?.value;       // a HITLRequest
  if (!ask) return null;
  const { orderId, amount } = ask.actionRequests[0].args;
  const answer = (type: "approve" | "reject") =>
    void stream.respond({ decisions: [{ type }] });
  return (
    <aside className="card">
      <p>Refund USD {amount} on {orderId}?</p>
      <button onClick={() => answer("approve")}>Approve</button>
      <button onClick={() => answer("reject")}>Reject</button>
    </aside>
  );
}
