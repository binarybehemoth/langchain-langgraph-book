// Two tools over the shop, for the agents of Chapters 66 and 67.
import { tool } from "langchain";
import { z } from "zod";
import type { Shop } from "./shop.ts";

export function makeTools(shop: Shop) {
  const getOrder = tool(
    async ({ orderId }) =>
      JSON.stringify(shop.order(orderId) ?? "not_found"),
    {
      name: "get_order",
      description: "Look up one order by its id.",
      schema: z.object({
        orderId: z.string().describe("like LL-10423"),
      }),
    },
  );
  const refundOrder = tool(
    async ({ orderId, amount }) => shop.refund(orderId, amount),
    {
      name: "refund_order",
      description: "Refund an amount in USD on one order.",
      schema: z.object({
        orderId: z.string(),
        amount: z.number().positive(),
      }),
    },
  );
  return [getOrder, refundOrder] as const;
}
