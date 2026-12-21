---
name: grill-me
description: Turn a task into an approved spec by questioning the human until it is clear. Use at the start of every non-trivial task, before any code is written.
---

# grill-me

Step 1 of the workflow in `CLAUDE.md`: spec before code.

## Hard rule

**Do not write, edit or generate any code, tests, configs or data during this skill.**
The only file you may create or edit is the spec in `docs/specs/`. Implementation
starts only after the human explicitly approves the spec (for example "approved").

## Steps

1. **Read first.** Read `CLAUDE.md`, everything in `docs/` (ADRs, existing specs, `experiments.md`). Note what is already decided.
2. **Restate the task** in one or two sentences and say what you think is unclear.
3. **Grill.** Ask questions in small batches (3 to 5 at a time), most important
   first. For each question, offer a recommended answer or options when you can.
   Cover, as relevant:
   - goal and why it matters (project goals, user of the result)
   - definitions and edge cases
   - inputs, data sources, and privacy constraints (synthetic/anonymized only)
   - outputs and interfaces
   - success metrics and thresholds; which error type costs more
   - evals and baselines; how data is split (by template/source)
   - scope: what is explicitly out
   - risks and open questions
   Keep going until there are no open questions that would change the design.
   If an answer contradicts an earlier decision or an ADR, point it out.
4. **Draft the spec.** Pick the next number `NNN` (zero-padded, after the highest in
   `docs/specs/`). Copy `docs/specs/template.md` to `docs/specs/NNN-short-title.md`
   and fill it in, recording decisions with dates. Status: Draft. Keep the
   `## Deviations` section (write "None").
5. **Ask for approval.** Show a short summary and ask the human to approve or change it.
   Revise until approved, then set Status to Approved with the date.
6. **Suggest ADRs** for any decision that will outlive this task, and log the session
   in `docs/ai-use-log.md`.

Only after approval may implementation (step 2 of the workflow) begin.
