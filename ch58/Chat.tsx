// The chat page: useStream does the work of sse.ts and view.ts.
import { useStream } from "@langchain/react";
import { useState } from "react";

const apiUrl = "http://127.0.0.1:21580";     // always say where
const query = new URLSearchParams(location.search);

export function Chat() {
  const [threadId, setThreadId] = useState(query.get("thread"));
  const [text, setText] = useState("");
  const stream = useStream({
    apiUrl,
    assistantId: "support",
    threadId,                                 // null: a new one
    onThreadId: (id) => {                     // survives a reload
      setThreadId(id);
      history.replaceState(null, "", `?thread=${id}`);
    },
  });
  const send = () => {
    const words = { type: "human", content: text };
    void stream.submit({ messages: [words] });
    setText("");
  };
  const shown = stream.messages.filter(   // no tool results, no
    (m) => m.type !== "tool" && m.text);  // turns without text
  return (
    <main>
      {shown.map((m, i) => (
        <p key={m.id ?? i} className={m.type}>{m.text}</p>
      ))}
      {stream.error ? <p role="alert">Try again.</p> : null}
      <input value={text}
             onChange={(e) => setText(e.target.value)} />
      <button onClick={send} disabled={!text}>Send</button>
      {stream.isLoading &&
        <button onClick={() => void stream.stop()}>Stop</button>}
    </main>
  );
}
