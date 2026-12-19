---
id: hb-044
title: Escalation Rules
category: support-internal
audience: internal
owner: Rhea Dalton
updated: 2026-09-01
version: 3.0
status: current
---
# Escalation Rules

Escalating is not passing the buck. It means a case has reached a point where someone with more authority, or a specialist, has to decide. Everything else you finish yourself. Last reviewed by Rhea Dalton on 2026-09-01; version 3.0 adds account takeover and regulator complaints to the table.

## The decision table

Find the first row that matches. If two rows match, use the higher tier and the higher priority.

| Trigger | Escalate to | Ticket priority | Target |
|---|---|---|---|
| Refund above USD 100.00 up to USD 500.00 | Supervisor (Lena Marsh, Tomasz Wilk, Aisha Benn) | High | First response 4 business hours; supervisor review within 1 business day |
| Customer asks for a supervisor | Supervisor | Normal | Supervisor review within 1 business day |
| Third contact about the same unresolved issue | Supervisor | High | First response 4 business hours; supervisor review within 1 business day |
| Lost parcel after the carrier trace | Supervisor | High | First response 4 business hours |
| Fraud signals (see hb-047) | Supervisor | High | First response 4 business hours |
| Suspected account takeover | Supervisor | Urgent | First response 2 business hours |
| Chargeback threat | Supervisor | High | First response 4 business hours |
| Refund above USD 500.00 | Manager (Rhea Dalton, Victor Ames) | High | First response 4 business hours; manager review within 1 business day |
| Legal threat or regulator complaint | Manager | High | First response 4 business hours |
| Press inquiry | Manager | Normal | First response 1 business day |
| Safety incident with injury, fire or carbon monoxide | Manager and the Safety Lead, Victor Ames | Urgent | First response 2 business hours |
| Data access or deletion request | Privacy Lead, Grace Whitfield | Normal | Completed within 30 days |

Business hours and business days are defined in Ticket Priorities and Response Targets (hb-050).

## How to escalate

1. Create a ticket in the ticket tool (or update the existing one). Set the priority from the table; approvals are always high.
2. Write a summary a busy supervisor can read in 30 seconds: order id, what happened, what the customer wants, what you already did, and the amount if money is involved.
3. Move the ticket to the right queue: supervisor, manager or privacy.
4. Tell the customer what happens next, in plain words: "I've passed this to a supervisor, who will review it within one business day." Do not name a specific person unless they have taken the ticket, and never promise an outcome.

For a safety incident, do steps 1 to 3 and then follow Safety Incident Reporting (hb-059) as well.

## Examples

- "Customer wants USD 180.00 back on a jacket order." That is above USD 100.00 and below USD 500.00: supervisor, high priority. See Refund Authority and Approvals (hb-042).
- A customer writes for the third time about a return label that never arrived. Even if you can fix it now, escalate: a third contact means our process failed twice, and a supervisor reviews why.
- A customer says, "If this isn't sorted today, I'm calling my bank." That is a chargeback threat: supervisor, high. Stay calm and keep helping while the ticket waits.
- A stove flared up and singed a customer's hand. Urgent, manager plus Victor Ames, the same hour if you can.
- A blogger asks for a comment about the headlamp recall. Press inquiry: manager. Do not comment yourself, even with facts from the recall notice.

## What is not an escalation

- A refund of exactly USD 100.00 or less.
- A boot size exchange, a return label, a warranty intake or a carrier trace (see Lost and Stuck Parcels, hb-048).
- An angry customer who has not asked for a supervisor and whose problem you can solve. Solve it; see Handling Complaints and Difficult Conversations (hb-046).

## Outside support hours

The Lantern Assistant creates the ticket with the right priority and tells the customer when a person will pick it up. If a customer reports a fire, injury or carbon monoxide symptoms and anyone may still be in danger, the first line of every reply is to contact local emergency services.
