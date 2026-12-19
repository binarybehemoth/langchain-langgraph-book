// A pause for a person, a checkpoint, and two stream modes.
import {
  Command, END, MemorySaver, START, StateGraph, StateSchema,
  interrupt, isInterrupted,
} from "@langchain/langgraph";
import { z } from "zod";
import { Shop } from "./shop.ts";

const shop = new Shop();
const Refund = new StateSchema({
  orderId: z.string(),
  amount: z.number(),
  outcome: z.string().default(""),
});

const graph = new StateGraph(Refund)
  .addNode("approve", (state) => {
    const { orderId, amount } = state;
    const by = interrupt({ ask: "approve?", amount });
    return { outcome: shop.refund(orderId, amount, by) };
  })
  .addEdge(START, "approve")
  .addEdge("approve", END)
  .compile({ checkpointer: new MemorySaver() });

const config = { configurable: { thread_id: "LL-10877" } };
const paused = await graph.invoke(
  { orderId: "LL-10877", amount: 349 }, config);
if (isInterrupted(paused)) {                // narrows the type
  const [pause] = paused.__interrupt__;
  console.log(pause.value, pause.id?.length);
}
console.log((await graph.getState(config)).next);
const stream = await graph.stream(
  new Command({ resume: "ST-03" }),
  { ...config, streamMode: ["updates", "values"] });
for await (const [mode, chunk] of stream) {
  const shown = mode === "values" ? Object.keys(chunk) : chunk;
  console.log(mode, JSON.stringify(shown));
}
console.log(shop.refunds("LL-10877"));
