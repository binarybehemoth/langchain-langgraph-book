// A graph with a typed state: StateSchema and zod.
import {
  END, ReducedValue, START, StateGraph, StateSchema,
} from "@langchain/langgraph";
import { z } from "zod";
import { Shop } from "./shop.ts";

const shop = new Shop();
const Refund = new StateSchema({
  orderId: z.string(),
  amount: z.number(),
  outcome: z.string().default(""),
  log: new ReducedValue(z.array(z.string()).default(() => []), {
    inputSchema: z.string(),                  // what nodes write
    reducer: (all, one) => [...all, one],
  }),
});
type State = typeof Refund.State;

const check: typeof Refund.Node = (state) => ({
  log: `found ${shop.order(state.orderId)?.status ?? "nothing"}`,
});
const pay: typeof Refund.Node = (state) => ({
  outcome: shop.refund(state.orderId, state.amount),
  log: "paid",
});
const ticket: typeof Refund.Node = () => ({
  outcome: "ticket opened for a supervisor",
  log: "escalated",
});

const route = (state: State) =>
  state.amount <= 100 ? "pay" : "ticket";
const graph = new StateGraph(Refund)
  .addNode("check", check)
  .addNode("pay", pay)
  .addNode("ticket", ticket)
  .addEdge(START, "check")
  .addConditionalEdges("check", route, ["pay", "ticket"])
  .addEdge("pay", END)
  .addEdge("ticket", END)
  .compile();

for (const [orderId, amount] of [["LL-10423", 54],
  ["LL-10877", 349]] as const) {
  const out = await graph.invoke({ orderId, amount });
  console.log(out.outcome, "|", out.log.join(", "));
}
try {
  const wrong = { orderId: "LL-10423", amount: "54" };
  await graph.invoke(wrong as any);
} catch (error) {
  console.log((error as Error).message.split(": ")[0]);
}
