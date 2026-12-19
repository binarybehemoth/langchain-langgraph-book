// A model call with a tool, on the library's scripted model.
import { AIMessage, HumanMessage, fakeModel } from "langchain";
import { Shop } from "./shop.ts";
import { makeTools } from "./tools.ts";

const [getOrder] = makeTools(new Shop());
const model = fakeModel()
  .respondWithTools([{ name: "get_order",
    args: { orderId: "LL-10423" } }])
  .respond(new AIMessage("It was delivered on November 22."));

const ask = new HumanMessage("Where is my order LL-10423?");
const first = await model.bindTools([getOrder]).invoke([ask]);
const call = first.tool_calls![0];            // Python's field
console.log(first.type, call.name, call.args, call.id);
const result = await getOrder.invoke(call);   // a ToolMessage
console.log(result.type, result.tool_call_id,
  String(result.content).slice(0, 38));
const last = await model.invoke([ask, first, result]);
console.log(last.text, "| calls:", model.callCount);
