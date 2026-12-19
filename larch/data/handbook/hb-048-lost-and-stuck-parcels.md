---
id: hb-048
title: Lost and Stuck Parcels
category: support-internal
audience: internal
owner: Logistics
updated: 2026-02-02
version: 2.0
status: current
---
# Lost and Stuck Parcels

For "where is my parcel" cases that go beyond normal tracking. Last reviewed February 2026. What customers see is in Tracking Your Order (hb-010).

## When a parcel counts as stuck

A parcel is stuck when tracking shows **no new scan for 5 business days**. Count business days only (Monday to Friday, not holidays). A parcel that moved yesterday is late, not stuck.

A shipment status of `exception` (address problem, damaged label, refused delivery) is not the same thing. Read the carrier's note and fix what can be fixed with the customer; it is stuck only if it then sits for 5 business days.

## Procedure

1. Verify identity (Verifying Customer Identity, hb-043).
2. Check the last scan date and count the business days since then.
3. **Fewer than 5 business days:** tell the customer the date you will check again, and set a reminder on the ticket.
4. **5 business days or more:** open a carrier trace with the carrier (Pinecrest Parcel, Bluejay Express or Northstar Global Post). Create or update the ticket with **high** priority and note the trace date.
5. Tell the customer: "I've asked the carrier to search for your parcel. A trace takes up to 3 business days, and I'll update you as soon as we hear back."
6. When the trace ends, one of three things has happened:
   - **Found and moving:** share the new scan and close the trace.
   - **Delivered late or found damaged:** handle as Damaged, Missing or Wrong Items (hb-013).
   - **Lost, or no answer after 3 business days:** offer the customer a choice of a **reship** of the same items at no charge, or a **refund** of what they paid for the shipment, including any shipping charge.
7. A refund above USD 100.00 still needs a supervisor (Lena Marsh, Tomasz Wilk or Aisha Benn); above USD 500.00 a manager. Lost parcels after a trace go to the supervisor queue in any case. See Refund Authority and Approvals (hb-042).

## Worked example

| Date (2026) | What happens |
|---|---|
| Tuesday, October 20 | Last scan: "in transit" at the regional hub |
| Wednesday, October 21 to Tuesday, October 27 | No scans for 5 business days (October 21, 22, 23, 26, 27) |
| Wednesday, October 28 | Customer writes in; agent opens the trace, high priority |
| Monday, November 2 | Third business day of the trace; carrier reports the parcel lost |
| Monday, November 2 | Customer chooses a refund. The order was one Larch Line Ridgeline 65 Pack (PCK-3022) at USD 269.00 with free standard shipping, so the refund is USD 269.00: supervisor approval required |

## Edge cases

- **Express parcel that is only late, not lost.** The USD 14.95 express fee may be refunded as goodwill, within an agent's authority.
- **Fuel canisters.** A reship of Emberline Isobutane Fuel 230 g (ACC-9001) or Emberline Isobutane Fuel 450 g (ACC-9008) goes by standard ground to the contiguous US only, as always.
- **Item now out of stock.** Offer the refund, or a reship of the in-stock items plus a refund for the rest.
- **Tracking says delivered, customer says no.** That is not a stuck parcel. Ask the customer to check with neighbors, wait one business day, then open a trace. Repeated cases on one account are a fraud signal (Fraud Signals and Suspicious Requests, hb-047).
- **Trip coming up.** A trip within 7 days keeps the ticket at high priority; never promise a delivery date the carrier has not given.
