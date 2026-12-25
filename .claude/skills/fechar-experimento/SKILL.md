---
name: fechar-experimento
description: Close a finished experiment - apply its decision rule, record the claim in the ledger and note what it does not show. Use when the run of a frozen card has finished and the user wants its result recorded. Not for a quick look at numbers.
argument-hint: [card-id]
allowed-tools: Read, Glob, Grep, Write, Edit, Bash
---

Close experiment `$ARGUMENTS` and record what it settled.

1. Read `bodysite_xproject/cards/$ARGUMENTS.md`. If `Status` is not `frozen`, stop and say so: an
   unfrozen card has no criterion to apply.
2. Hand the run to the `estatistico` subagent, which applies the card's decision rule and returns
   the full metric set with paired differences and intervals.
3. Hand it to the `verificador` subagent for the negative controls. If a control failed as that
   subagent defines failure, the claim is recorded as `not trustworthy`,
   whatever the headline metric says.
4. Write the result into `bodysite_xproject/cards/$ARGUMENTS.result.md`, never into the frozen card: the numbers with their CSV paths, the verdict
   (`criterion met` / `criterion not met` / `inconclusive`), and the controls that ran.
5. Add one row to `bodysite_xproject/LEDGER.md`: the claim in one sentence, the card id, the CSVs,
   the status, and the counter-evidence found. One claim per row. A claim that contradicts an
   earlier row does not replace it: add the new row and mark the old one superseded, with both
   visible.
6. Write the README section in English, following the README's own round structure, with every
   number citing its CSV.
7. End with the line the README and any email to Prof. Rosen must carry: **what this does not
   show**. An arm that improves the study control while costing LOPO is a trade and is written as a
   trade.

Report to the user in Portuguese. Do not commit, and do not draft an email unless asked.
