# Knowledge Graph And Analytics Contract

## Knowledge Graph Role

The knowledge graph is a derived view, not the canonical data store.

Use the graph for:

- patient-centric visualization
- concept traversal
- relation inspection
- cohort query ergonomics

Do not use the graph as the only persistence layer for raw extraction outputs.

## Graph Integrity Requirements

- No orphan edges.
- Concept nodes should merge by code system and code.
- Every node or edge derived from text should preserve provenance.
- The graph loader should be repeatable without creating duplicate concept nodes.

## Analytics Layer Role

The analytics layer demonstrates downstream value from structured clinical records.

It may include:

- cohort table construction
- descriptive clinical analytics
- a semi-synthetic causal demo
- DoWhy identification and refutation reports
- EconML ATE/CATE estimates when data supports them

## Safety Boundary

Causal analytics outputs are methodological demos unless backed by a properly designed clinical dataset. Reports must not present them as medical recommendations or clinical claims.
