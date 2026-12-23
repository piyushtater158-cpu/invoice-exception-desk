# Invoice Exception Desk — stakeholder summary

*Written for a non-technical reader. If you want the engineering detail,
see `README.md`; if you want the architectural decisions and tradeoffs, see
the design doc.*

## The problem

An accounts-payable team gets invoices from vendors and has to check three
things line up before paying: the invoice, the purchase order, and the
goods-receipt note (proof the goods actually arrived). Most of the time
everything matches and the invoice should just get paid. Sometimes it
doesn't — wrong price, wrong quantity, a vendor billing twice, a scan too
blurry to read — and someone has to catch that before money goes out the
door.

Doing this by hand, invoice by invoice, doesn't scale. This tool automates
the reading and the checking, and only asks a human to step in when
something's actually wrong.

## How it works, in plain terms

1. **Read the invoice.** An AI model reads the invoice text and pulls out
   the 7 things that matter: vendor, invoice number, date, PO number,
   quantity, price, and tax rate.
2. **Check it against the paperwork.** Plain, deterministic code — not the
   AI — compares those numbers against the purchase order and the goods
   receipt. This is on purpose: the AI never gets to decide whether an
   invoice passes or fails. A fixed set of rules does, so every decision
   can be explained and audited.
3. **Explain what's wrong, if anything is.** If something doesn't match,
   a second AI call writes a plain-English note: what's wrong, by how
   much, and what to do about it. If that AI call fails for any reason,
   the invoice still shows up with a safe fallback message — it never just
   disappears or crashes the page.
4. **A person makes the call.** Everything that doesn't cleanly pass shows
   up in a review queue. A human approves it, rejects it, or asks a
   question and waits for a reply. Every decision is logged.

## What "done" looks like right now

- All 15 test invoices (9 clean, 6 with a planted problem — wrong price,
  wrong quantity, double-billing, a missing purchase order, wrong tax, and
  one scan too garbled to read automatically) run through the real
  pipeline end to end.
- The review page is live: a queue, a detail view per invoice, approve /
  reject / comment actions, and a scorecard page showing what fraction of
  invoices needed no human at all (the "straight-through rate").
- 116 automated tests, built test-first throughout — meaning for every
  piece of this, a test was written to describe what "working" meant
  *before* the code that makes it pass.

## What's deliberately not done yet, and why that's not hidden

- The tool hasn't been pointed at a real document-scanning service yet —
  it's been tested against realistic sample text instead. The one garbled
  scan case is simulated the same way a real bad scan would behave.
- The "how good is the AI's reading" and "how good is its explanation"
  scorecards only show real numbers once the tool is run against a live AI
  model (versus the free offline demo mode, which is clearly labeled as
  such). No fabricated numbers are shown either way.
- It's not deployed to a public link yet, and the prompt hasn't been
  improved past its first version — on purpose. The plan was to collect
  *real* rejections from an actual reviewer using the actual review page
  before changing the prompt, rather than guessing what needs fixing.

## The honest version of the pitch

The interesting part of this project isn't that an AI can read an invoice —
it's the discipline around it: the AI never gets final say on money moving,
every exception has a traceable reason, failures degrade gracefully instead
of crashing, and nothing on the scorecard is a number that was faked to
look better than the system actually performed.
