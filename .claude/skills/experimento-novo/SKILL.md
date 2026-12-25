---
name: experimento-novo
description: Open a new experiment card and freeze its success criterion before anything runs. Use when the user describes a new method, arm or test they want to run, even without naming this skill. Not for a question about an existing result.
argument-hint: [short-name]
allowed-tools: Read, Glob, Grep, Write
---

Open a new experiment card for `$ARGUMENTS`. Nothing runs until the card is written and the user
has confirmed it.

Pick the next id: `NNN-$ARGUMENTS`, where NNN continues the numbering in
`bodysite_xproject/cards/`. Copy `bodysite_xproject/cards/_template.md` to
`bodysite_xproject/cards/NNN-$ARGUMENTS.md` and fill every field. Read
`bodysite_xproject/README.md` and the standing method table in CLAUDE.md first, so the card says
where this sits relative to what is already tested.

Two fields decide whether the experiment is worth anything, so do not accept a vague answer for
either:

- **Primary metric**: exactly one, named, on a named target (PRIME body site, or Compendium world
  region).
- **Decision rule**: a number, fixed now. For example, "success = mean paired LOPO difference over
  seeds 0-4 above +0.010 with a bootstrap interval excluding zero, with the study control no worse
  than -0.010". If the user cannot state a number, say that the experiment cannot be judged and ask
  for one before going further.

Then hand the card to the `critico` subagent. If the verdict blocks, fix the design and send it
again. Only when the verdict is clear and
the user has confirmed the metric and the decision rule, set `Status: frozen` and the freeze date in the card, and
tell the user the card is frozen and what will run.

A frozen card is never edited, not even to add the result, which goes in `<id>.result.md`. If the
design has to change after freezing, open a new card, name the old one in it, and record why the
old one was abandoned in `<old-id>.result.md`. Never quietly change the metric or the
rule after seeing a number.
