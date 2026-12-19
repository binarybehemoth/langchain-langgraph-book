// One message as the page draws it: words, a card, or nothing.
import type { BaseMessage } from "langchain";

type Order = { order_id: string; status: string; total: number };

function OrderCard({ json }: { json: string }) {
  const order: Order | string = JSON.parse(json);
  if (typeof order === "string") return <p>No such order.</p>;
  return (
    <aside className="card">
      <b>{order.order_id}</b> {order.status}, USD {order.total}
    </aside>
  );
}

export function Turn({ m }: { m: BaseMessage }) {
  if (m.type === "tool") {             // the model chose a tool,
    return m.name === "get_order"      // the page the component
      ? <OrderCard json={m.text} /> : null;
  }
  return m.text ? <p className={m.type}>{m.text}</p> : null;
}
