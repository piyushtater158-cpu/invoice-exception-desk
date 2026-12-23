# State machines in the Invoice Exception Desk

Written before implementing extraction/match/explainer, so the code is built to
an explicit spec rather than growing implicit states no one wrote down. Four
distinct state machines exist in this system; they interact but are not the
same machine.

## 1. Invoice Lifecycle (the core one)

```
                    ┌─────────────┐
                    │  extracted  │  (LLM extraction ran on raw_text)
                    └──────┬──────┘
                           │
              confidence check (Docling OCR confidence,
              simulated_confidence in the golden set)
                           │
          ┌────────────────┼────────────────┐
          │ avg >= 0.5     │ avg < 0.5       │ extraction raised
          │ AND no         │                 │ an exception
          │ exception      │                 │ (hard parse failure)
          ▼                ▼                 ▼
   ┌─────────────┐   ┌──────────────────────────┐
   │  matching   │   │      manual_entry        │  <- terminal-ish: needs a
   └──────┬──────┘   │ (confidence_0 for scan,  │     human to actually read
          │          │  or a caught exception)  │     the document
          │          └──────────────────────────┘
   three-way match (Match Tolerances)
          │
   ┌──────┴───────┐
   │              │
   ▼              ▼
┌───────┐   ┌──────────────┐
│ clean │   │   flagged    │  (one of: price_mismatch, quantity_mismatch,
│(auto- │   │ (exception_  │   duplicate_invoice, missing_po, tax_mismatch)
│passed)│   │    type)     │
└───────┘   └──────┬───────┘
                    │
            human reviews it
                    │
     ┌──────────────┼──────────────┐
     ▼              ▼              ▼
┌─────────┐   ┌──────────┐  ┌──────────────────────┐
│ approved│   │ rejected │  │ pending_clarification │
│(terminal)│  │(terminal)│  │  (comment sent to     │
└─────────┘   └──────────┘  │   vendor, awaiting    │
                             │   reply)              │
                             └──────────┬────────────┘
                                        │ vendor replies
                                        ▼
                              back to "human reviews it"
                              (approved or rejected)
```

**Invariant:** `clean` and `manual_entry` never transition to `flagged`/`approved`/`rejected`
automatically — `manual_entry` requires a human to re-key the data, which re-enters
the machine at `extracted` (not shown above to keep the diagram readable; it is a
loop back to the top, not a dead end).

**Where this lives in code:** `ExceptionType` enum in `golden_set.py` (will move to
`extraction.py`/`match.py` once those exist) names every non-initial state;
`expected_match.status` in each golden case names `clean` / `flagged` / `manual_entry`.

## 2. Extraction Confidence Routing (a sub-machine of step 1's first transition)

```
┌────────────┐
│ extracting │
└─────┬──────┘
      │
 ┌────┴─────┬──────────────────┐
 │ success  │ raised exception  │
 │          │ (hard parse       │
 │          │  failure)         │
 ▼          ▼                   │
┌──────────────────┐            │
│ confidence        │            │
│ computed per field│            │
│ (Docling OCR conf,│            │
│ never LLM self-   │            │
│ report — D5)      │            │
└─────┬─────────────┘            │
      │                          │
 ┌────┴─────┐                    │
 │avg>=0.5  │avg<0.5             │
 ▼          ▼                    ▼
┌────────┐ ┌─────────────────────────┐
│proceed │ │      manual_entry        │
│to match│ │ (same terminal state     │
└────────┘ │  reached from either     │
           │  low confidence or a     │
           │  caught exception —      │
           │  deliberately merged:    │
           │  the match stage never   │
           │  needs to know which)    │
           └─────────────────────────┘
```

**Why this is a separate machine from #1:** the *reason* for landing in
`manual_entry` (low confidence vs. a hard exception) is diagnostic information
for the runbook, but the *downstream* state machine (matching, review) treats
both identically. Conflating them in one enum would leak an implementation
detail into the review UI's state.

## 3. Review-Action Button (UI-level, per design-review Pass 2)

```
┌──────┐   click    ┌─────────┐   response received   ┌──────────┐
│ idle │ ─────────► │ saving  │ ─────────────────────►│ settled  │
└──────┘            │(disabled,│                       │(re-enabled│
                     │"Saving..│                       │ or perma-│
                     │  .")     │                       │ disabled,│
                     └─────────┘                       │ depending│
                                                        │ on which │
                                                        │ action)  │
                                                        └──────────┘
```

Three instances of this machine exist per flagged invoice (Approve / Reject /
Comment), and they are **mutually exclusive once one reaches `settled` in a
terminal way** — e.g. once Approve settles, Reject and Comment become
permanently disabled (see the wireframe's `approved`/`rejected` case data:
all three buttons `disabled:true`). `pending_clarification`'s Comment button
settles to a *non-terminal* disabled state (comment sent, but Approve/Reject
stay live) — this is the one case where the button state and the invoice
lifecycle state (#1) are coupled.

## 4. Audit-Log Append Ordering (an invariant, not a state enum — still a machine)

This isn't a state *of* an invoice; it's a state the *whole run* passes through,
and it's the one an AI agent extending this code is most likely to break
by "optimizing" the loop:

```
run start: audit_log = seed_audit_log (prior history)
for each invoice in golden_cases, IN ORDER:
    check (vendor, invoice_number) against current audit_log state
    if found -> flag as duplicate_invoice
    else     -> proceed to match / extraction as normal
    append this invoice's outcome to audit_log   <-- must happen before the
                                                       next invoice is checked
```

**Invariant:** processing must be sequential with an incremental check-then-append
per invoice. Batch-loading all 15 invoices and checking each against a single
snapshot of `audit_log` would silently break same-run duplicate detection
(this exact bug was an eng-review finding — see Match Tolerances, "Duplicate").
Any future parallelization of extraction/matching must still serialize the
audit-log check+append step.
