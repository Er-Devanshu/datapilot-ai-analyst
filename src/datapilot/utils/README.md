# Shared Utilities

The `utils` package is reserved for small, reusable functionality shared across DataPilot.

Its purpose is to provide common supporting functionality without taking ownership of domain-specific behavior.

## Current Status

The package currently contains its package initializer and this README.

No dedicated utility modules are currently implemented.

New functionality should be added only when it represents a genuinely shared concern.

## Intended Responsibilities

The package may contain reusable helpers for:

- Common formatting.
- Small data-independent transformations.
- Shared validation helpers that are not domain-specific.
- Reusable low-level functionality.
- Common constants or lightweight supporting abstractions.

These are potential responsibilities, not claims of current implementation.

## Architectural Boundaries

Domain-specific logic must remain in the package that owns it.

| Responsibility | Correct package |
|---|---|
| Agent workflow and graph state | `agents` |
| Analytical calculations | `analytics` |
| Evidence and claim grounding | `analytics` |
| Database and schema access | `data` |
| Model inference and prompts | `llm` |
| SQL generation and execution | `sql` |
| Visualization selection and rendering | `visualization` |

For example, evidence-fact construction should not be moved into `utils`, and SQL policy enforcement should remain in the SQL layer.

## Design Principles

### Reusability

A utility should have more than one meaningful consumer or a clearly reusable low-level purpose.

### Small responsibilities

Each module should have a narrow, well-defined responsibility.

### Minimal coupling

Utilities should avoid importing high-level application components such as the agent graph or runtime.

### No domain ownership

Business rules, analytical semantics, and security policies should remain in their respective domain packages.

### Avoid premature abstraction

Do not create generic helper frameworks for one-off operations.

## Adding a Utility

Before introducing a new utility:

1. Confirm that the behavior is shared or genuinely reusable.
2. Check whether an existing domain package already owns the responsibility.
3. Keep dependencies minimal.
4. Add focused tests.
5. Document the public interface.

For the overall architecture, see the [root README](../../../../README.md).