# Task 3: proposed evaluation task

**Domain:** AI agents that answer business questions over uploaded enterprise
files.

**Task.** The agent receives an invoice ledger (CSV, ~150,000 rows) and a
payments workbook (XLSX, three sheets, ~100,000 rows). It must list every
unpaid, underpaid or overpaid invoice ID with its gap, and report the net
outstanding amount. For any invoice it cannot settle, it may answer "cannot
determine" and say why.

**Why a frontier agent would likely fail.**

* **The files do not fit in context.** Agents sample or retrieve a few
  chunks and extrapolate, which gives a confident total built from a fraction
  of the rows.
* **The data has traps that each break a naive join silently:**
  * IDs with trailing spaces or dropped leading zeros
  * a header on row 3
  * amounts stored as text ("1,234.50")
  * ambiguous day/month dates
  * instalments split across sheets
  * credit notes
  * duplicate payment rows
* **Agents report success anyway.** When a code tool truncates or times
  out, agents tend to summarise what they saw instead of saying the result is
  incomplete.

**Automatic verification.** A seeded generator writes both files and an answer
key, so every run is a fresh instance with nothing to memorise.

* **Score:** precision and recall on the flagged IDs, each gap within 0.01, and
  the net within 0.01.
* **Per-trap check:** each injected trap is tagged and scored separately.
* **Penalty:** a confidently wrong amount costs more than "cannot determine",
  the same asymmetry as dangerous vs. safe errors in the medicine task.

**Two ways to pass without solving it.**

1. **Compute only the net.** Total invoiced minus total paid gives the right
   net with no row matching at all. Defence: every instance plants offsetting
   errors (an overpayment and an equal underpayment). The net then hides the
   mismatches, and it is only credited when the per-ID list is correct.
2. **Flag by a surface rule.** "Flag every invoice whose payment reference
   is blank" scores well if blanks occur only on unpaid invoices. Defence:
   also blank the reference on paid invoices that match by amount and date.
   Accept the task only once such rule-based baselines score near zero.
