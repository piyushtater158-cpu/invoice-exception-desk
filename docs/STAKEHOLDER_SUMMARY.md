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

1. **Read the invoice.** A real upload goes through Docling, which recovers
   the page text, headers, and tables. An AI model then pulls out the
   identity fields that matter: vendor, invoice number, date, PO number,
   and tax rate. Quantity and unit price on a multi-line page are blended
   in code from the recovered line items when the arithmetic closes.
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
  pipeline end to end. Those 15 still use labeled sample text, not a
  scanned PDF.
- The review page is live: a queue, a detail view per invoice, approve /
  reject / comment actions, a document-ingestion page that accepts a real
  PDF or image, and a scorecard page showing what fraction of invoices
  needed no human at all (the "straight-through rate"). The deployed
  service runs on Google Cloud Run and reads documents with a local
  Phi-4-mini model on CPU — no external AI API call.
- The automated test suite is built test-first throughout — meaning for
  every piece of this, a test was written to describe what "working" meant
  *before* the code that makes it pass. The current count is in the README.

## What's deliberately not done yet, and why that's not hidden

- The 15 seeded demo invoices still use labeled sample text. Only a
  document you actually upload on the Document Ingestion page goes through
  real Docling scanning.
- Five real template invoices and purchase orders are scored separately
  from the 15-invoice demo. That score is about reading a scanned page,
  not about the golden-set 14/14 match bar. On 2026-12-27 the five files
  converted and routed as expected; mean labeled extraction was 0.76.
  Two weaker scans still fail line-item arithmetic and stay unverified
  rather than posting a guessed total. The latest figures are in
  `docs/MODEL_EVAL_LOG.md`.
- The "how good is the AI's reading" and "how good is its explanation"
  scorecards only show real numbers once the tool is run against a live AI
  model (versus the free offline demo mode, which is clearly labeled as
  such). No fabricated numbers are shown either way.
- Three-way match still compares one blended quantity and one blended unit
  price. Line-by-line matching is not in this build.
- A recorded demo video still needs a person with a screen recorder.

## The honest version of the pitch

The interesting part of this project isn't that an AI can read an invoice —
it's the discipline around it: the AI never gets final say on money moving,
every exception has a traceable reason, failures degrade gracefully instead
of crashing, and nothing on the scorecard is a number that was faked to
look better than the system actually performed.
