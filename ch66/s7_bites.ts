// Two differences that bite, shown: the step limit and a promise.
import {
  END, GraphRecursionError, START, StateGraph, StateSchema,
} from "@langchain/langgraph";
import { initChatModel } from "langchain";
import { z } from "zod";

const Count = new StateSchema({ n: z.number().default(0) });
const loop = new StateGraph(Count)
  .addNode("step", (state) => ({ n: state.n + 1 }))
  .addEdge(START, "step")
  .addConditionalEdges(
    "step", (state) => (state.n < 30 ? "step" : END),
    ["step", END])
  .compile();
try {
  await loop.invoke({ n: 0 });
} catch (error) {
  console.log(error instanceof GraphRecursionError);
  console.log((error as Error).message.split(". ")[0]);
}
console.log(await loop.invoke({ n: 0 }, { recursionLimit: 40 }));

const pending = initChatModel("openai:gpt-6-luna",
  { apiKey: "made-up" });                  // no await: a promise
console.log(pending instanceof Promise, "bindTools" in pending);
const model = await pending;               // never called here
console.log(model.constructor.name, "bindTools" in model);
