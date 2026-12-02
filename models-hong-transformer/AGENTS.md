# Agent Instructions for models-hong-transformer

## Design Principles

This is your project and your codebase: you will maintain it for a long time, over
which a high volume of changes will be made. When making a change for a particular
purpose, consider how maintainability would be affected if hundreds of similar changes
were made every week. It is crucial to keep the design clean and complexity to a
minimum.

## New Features and Functionality

Avoid "bolting on" new functionality to the existing structure; think deeply about how
it can be incorporated in the cleanest and least invasive way. For example, would it
make sense to generalize something existing that is similar or analogous? Look for
unification opportunities. Use abstractions sparingly, where they provide a significant
benefit.

Treat core parts and paths of the code much more carefully than others. Changes for
uncommon or non-default functionality must introduce no, or extremely minimal, code in
the core files below; encapsulate the corresponding logic separately.

Core files:

- `data.py`: loading, grouping, and the train/validation/test split shared by every
  model.
- `run.py`: the single entry point that trains and evaluates every model.

## Bug Fixes

When diagnosing and fixing bugs, it is crucial to deeply understand the underlying
reason for the problem and address it, rather than just fixing the symptoms. This could
be a flaw or oversight in the design. Often the best place for the fix is a different
component or layer than the one in which the bug materializes.

Once the root cause is properly understood, consider whether it is a specific case of
something more general that should be fixed, and check for similar or analogous
occurrences of the same problem elsewhere in the codebase.

## All Changes

For features, fixes, and optimizations alike, make changes as minimal and simple as
possible. This applies both to the design and approach, which should be as elegant as
possible, and to the actual lines of code and syntax. Choose syntax that minimizes the
number of lines of code without hurting readability, taking the formatter rules and the
88-character line limit into account. Minimal means the simplest resulting codebase, not
the smallest diff: a small refactor that removes a special case beats a shorter patch
that adds one.

Code on the steady-state model execution path must not add CPU/GPU synchronization
(host reads of GPU tensors, blocking transfers, boolean-tensor indexing).

Use code comments and docstrings sparingly and keep them minimal; in particular, avoid
any historical context or decisions made while developing the change, which belong in
the PR description.

## Data Rules

- Model inputs come from the sequence only. UniProt annotation fields
  (`protein_existence`, `database`, `protein_name`, `gene_name`, `sequence_version`,
  `is_fragment`, `sequence_updated`) encode the label or the pipeline and must never be
  features.
- Every pseudogene stays in the same split as its parent and that parent's family.

## Workflow

Before editing, for anything beyond a trivial change, state the root cause or need, the
existing mechanism you will extend, and any core files affected. If core files must
change, first look for a design where they don't; when working interactively, agree on
substantial core changes with the user before making them.

Before finishing, reread the full diff and remove anything not needed. Every line added
to a core file must be justified.

Before opening a PR (drafts included) or requesting re-review, run the smoke test in
`README.md` and make sure every model still trains and evaluates.
