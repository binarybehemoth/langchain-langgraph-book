// The project's agent: the two tools of 66, a pause for refunds.
import { MemorySaver } from "@langchain/langgraph";
import {
  AIMessage, createAgent, fakeModel, humanInTheLoopMiddleware,
  initChatModel,
} from "langchain";
import { Shop } from "../ch66/shop.ts";
import { makeTools } from "../ch66/tools.ts";

export const shop = new Shop();
export const ASK_ABOVE = 50;          // USD: the desk's rule (63)
const MODEL = process.env.LARCH_MODEL;   // "openai:gpt-6-luna"
const memory = new MemorySaver();     // every thread, in memory

const call = (id: string, name: string, args: object) =>
  new AIMessage({ content: "",       // no text, one tool call
    tool_calls: [{ id, name, args }] });

function script() {                   // stands for a model
  const order = { orderId: "LL-10423" };
  return fakeModel()
    .respond(call("call-1", "get_order", order))
    .respond(call("call-2", "refund_order",
      { ...order, amount: 54 }))
    .respond(new AIMessage(
      "I have refunded USD 54.00 for the stove on LL-10423."));
}

export async function build(model = MODEL) {
  return createAgent({
    model: model ? await initChatModel(model) : script(),
    tools: [...makeTools(shop)],
    systemPrompt: "You are the shop assistant of Larch & Lantern."
      + " Look an order up before you act on it.",
    checkpointer: memory,
    middleware: [humanInTheLoopMiddleware({
      interruptOn: {
        refund_order: {
          allowedDecisions: ["approve", "reject"],
          when: (request) =>          // asked again on resume
            Number(request.toolCall.args.amount) > ASK_ABOVE,
        },
      },
    })],
  });
}

type Agent = Awaited<ReturnType<typeof build>>;
const agents = new Map<string, Promise<Agent>>();

export function agentFor(thread: string): Promise<Agent> {
  const key = MODEL ? "all" : thread;  // a script is used up
  if (!agents.has(key)) agents.set(key, build());
  return agents.get(key)!;
}
