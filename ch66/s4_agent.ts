// createAgent with one middleware written here.
import {
  AIMessage, createAgent, createMiddleware, fakeModel,
} from "langchain";
import { Shop } from "./shop.ts";
import { makeTools } from "./tools.ts";

const shop = new Shop();
const audit: string[] = [];
const Audit = createMiddleware({
  name: "Audit",
  wrapToolCall: async (request, handler) => {
    const result = await handler(request);
    const { name, args } = request.toolCall;
    audit.push(`${name} ${JSON.stringify(args)}`);
    return result;
  },
  wrapModelCall: (request, handler) =>
    handler({                          // a copy: no override()
      ...request,
      systemPrompt: `${request.systemPrompt} Be brief.`,
    }),
});

const model = fakeModel()
  .respondWithTools([{ name: "get_order",
    args: { orderId: "LL-10423" } }])
  .respondWithTools([{ name: "refund_order",
    args: { orderId: "LL-10423", amount: 54 } }])
  .respond(new AIMessage("I have refunded USD 54.00."));
const agent = createAgent({
  model,
  tools: [...makeTools(shop)],
  systemPrompt: "You are the shop assistant of Larch & Lantern.",
  middleware: [Audit],
});
const out = await agent.invoke({
  messages: [{ role: "user", content: "Refund my stove." }],
});
console.log(out.messages.map((m) => m.type).join(" "));
console.log(model.calls[0].messages[0].text);
console.log(audit, shop.refunds("LL-10423"));
console.log(Object.keys(agent.graph.nodes));
