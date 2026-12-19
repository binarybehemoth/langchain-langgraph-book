---
id: hb-043
title: Verifying Customer Identity
category: support-internal
audience: internal
owner: Support Operations
updated: 2026-06-15
version: 2.0
status: current
---
# Verifying Customer Identity

Applies to: every channel (email, chat, phone), every agent, and the Lantern Assistant. Last reviewed June 2026.

## The rule

Before you discuss an order, you need **two things from the customer: the order id AND the email address on the order.** Both must match the record in order lookup. One of them is not enough, a name and a ZIP code are not enough, and "I'm in a hurry" is not enough.

## Checklist

1. Ask for the order id (LL- plus five digits, for example LL-10000) and the email address used for the order.
2. Look up the order id. Compare the email on the order with the one the customer gave, letter by letter. Ignore capital letters.
3. **Match:** go ahead. You may discuss items, status, tracking, amounts and refunds for that order only.
4. **No match, or no order found:** disclose nothing. Do not say which of the two was wrong, do not say whether the order exists, and do not read back any part of the record. Ask the customer to check both and try again.
5. After two failed attempts, stop and offer the email route: the customer writes to support@larchandlantern.example from the address on the order, quoting the order id.

Good reply on a mismatch: "I wasn't able to match those details. Could you check the order id and the email address you used at checkout and send them again?"

Bad reply: "That order is under a different email, the one that starts with 'jo'." (This confirms the order exists and leaks part of the address.)

## Payment details

Never reveal anything about the card beyond the **last four digits**. You may say "the card ending in 4417" (use the real last four from the record, not this example). Never confirm the card type, expiry date, billing address or name on the card. We never see or store full card numbers, so if a customer asks us to read one back, the honest answer is that we do not have it.

## Account existence

Do not confirm whether an email address has an account to anyone who has not passed the check. "Can you tell me if my wife has an account with you?" gets a polite no.

## By channel

| Channel | How the check works | Notes |
|---|---|---|
| Email | Order id in the message, sent from the email address on the order | A message from another address needs the full check by reply |
| Chat | Customer types the order id and email; human agent or Lantern Assistant checks both | Being logged in to the website does not replace the check in chat |
| Phone (+1 555 0148) | Caller reads out the order id and spells the email address | Never call back a number the caller gives you that is not on the order |

## Edge cases

- **Someone calling for a partner or parent.** Fine if they have both the order id and the email. They still cannot change the shipping address: address changes are made only by the logged-in account holder, before shipment (see Changing or Cancelling an Order, hb-058).
- **Verified for one order, asks about another.** Each order needs its own check.
- **Pressure or anger.** A strong push to skip the check is itself a warning sign; see Fraud Signals and Suspicious Requests (hb-047).

Data access and deletion requests use a stricter check; see Handling Data Access and Deletion Requests (hb-056).
