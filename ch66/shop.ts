// The shop for TypeScript: the same database, Node's own SQLite.
import { copyFileSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";

export type Row = Record<string, string | number | null>;
const MASTER = process.env.LARCH_DB
  ?? join(import.meta.dirname, "..", "ts", "shop.db");
const AGENT_LIMIT = 100;              // hb-042, in USD
const NOW = "2026-12-01T09:00:00";    // the book's clock

export class Shop {
  readonly db: DatabaseSync;

  constructor(master: string = MASTER) {
    const folder = mkdtempSync(join(tmpdir(), "larch-ts-"));
    const copy = join(folder, "shop.db");
    copyFileSync(master, copy);       // every run starts fresh
    this.db = new DatabaseSync(copy);
    process.once("exit", () => {      // and leaves nothing behind
      this.db.close();
      rmSync(folder, { recursive: true, force: true });
    });
  }

  refund(orderId: string, amount: number, by?: string): string {
    if (this.order(orderId) === undefined) {
      return "not_found: no such order";
    }
    if (amount > AGENT_LIMIT && by === undefined) {
      return "needs_approval: above USD 100.00";
    }
    const count = this.db.prepare(
      "SELECT COUNT(*) AS n FROM refunds").get() as Row;
    this.db.prepare(                  // one payment per key
      "INSERT OR IGNORE INTO refunds"
      + " VALUES (?, ?, ?, ?, ?, ?, ?)")
      .run(`RF-${10001 + Number(count.n)}`, orderId, amount,
        "customer request", by ?? null,
        `${orderId}:${amount}`, NOW);
    return `refunded USD ${amount.toFixed(2)} on ${orderId}`;
  }

  order(orderId: string): Row | undefined {
    return this.db.prepare(
      "SELECT order_id, email, status, total FROM orders"
      + " WHERE order_id = ?").get(orderId) as Row | undefined;
  }

  items(orderId: string): Row[] {
    return this.db.prepare(
      "SELECT i.sku, p.name, i.quantity, i.unit_price"
      + " FROM order_items i JOIN products p USING (sku)"
      + " WHERE i.order_id = ?").all(orderId) as Row[];
  }

  refunds(orderId: string): Row[] {
    return this.db.prepare(
      "SELECT amount, approved_by FROM refunds"
      + " WHERE order_id = ? AND created_at = ?")
      .all(orderId, NOW) as Row[];
  }
}
