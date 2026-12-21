# ADR-000: Use Architecture Decision Records

- Status: Accepted
- Date: 2026-12-11

## Context

Decisions (data sources, splits, model choices, metrics) get made over weeks and
are easy to forget. Future contributors (human or AI) need to know
why things are the way they are.

## Decision

Record each significant decision as a short ADR in `docs/adr/NNN-title.md`, using
`docs/adr/template.md`. Numbers are sequential and never reused. An ADR is not
edited after acceptance except to change its status; a new ADR supersedes it.

Specs (`docs/specs/`) describe a task. ADRs describe a decision that outlives a task.

## Consequences

A little writing per decision, in exchange for a clear history the report can cite.
