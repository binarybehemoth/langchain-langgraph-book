// The same shop from Node: no package, only node:sqlite.
import { Shop } from "./shop.ts";

const shop = new Shop();
console.log(Object.values(shop.order("LL-10423")!).join(" "));
for (const item of shop.items("LL-10423")) {
  console.log(` ${item.sku} ${item.name} USD ${item.unit_price}`);
}
console.log(shop.refund("LL-10423", 54));
console.log(shop.refund("LL-10423", 54),
  "(same key, no new row)");
console.log(shop.refunds("LL-10423"));
console.log(shop.refund("LL-10877", 349));
