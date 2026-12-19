// The page: the conversation, an order card, an approval.
import type { Message } from "@langchain/langgraph-sdk";
import {
  FetchStreamTransport,
} from "@langchain/langgraph-sdk/ui";
import { useStream } from "@langchain/react";
import type { HITLRequest } from "langchain";
import { useState } from "react";
import { Approval } from "./Approval.tsx";
import { Turn } from "./Turn.tsx";

const transport = new FetchStreamTransport(
  { apiUrl: "/api/stream" });            // the page's own origin
export type State = { messages: Message[] };   // as on the wire

export function App() {
  const stream = useStream<State, HITLRequest>({ transport });
  const [text, setText] = useState("");
  const send = () => {
    void stream.submit(                  // one run per message
      { messages: [{ type: "human", content: text }] });
    setText("");
  };
  return (
    <main>
      {stream.messages.map((m, i) =>
        <Turn key={m.id ?? i} m={m} />)}
      <Approval stream={stream} />
      <input value={text}
        onChange={(e) => setText(e.target.value)} />
      <button onClick={send} disabled={!text}>Send</button>
      {stream.isLoading &&
        <button onClick={() => void stream.stop()}>Stop</button>}
    </main>
  );
}
