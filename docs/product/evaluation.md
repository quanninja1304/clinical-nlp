# Evaluation Contract

## Required Metrics

NER:

- entity-level micro F1
- entity-level macro F1
- F1 by entity type
- boundary error vs type error review

Entity linking:

- Accuracy@1
- Accuracy@5
- retrieval failure rate
- rerank failure rate

Context reasoning:

- negation F1
- experiencer accuracy or F1
- temporality accuracy or F1

Relation extraction:

- precision, recall, and F1 by relation type
- confusion matrix including `no_relation`
- gold entity pair vs predicted entity pair comparison when possible

End-to-end:

- batch crash rate
- latency per note
- error propagation from NER into linking and relation extraction

## Acceptance Gates

- NER macro F1 target: `>= 0.75`; investigate any entity type below `0.60`.
- Entity linking Accuracy@5 target: `>= 0.90`; investigate if below `0.80`.
- Context negation F1 target: `>= 0.80`; investigate if below `0.70`.
- Relation extraction average F1 target: `>= 0.60`; reduce scope if below `0.40`.
- End-to-end crash rate target: `<= 5%` on the selected test batch.

## Verification Philosophy

Each story should have the cheapest useful proof first, then a stronger proof once the implementation exists. A failing verification command is acceptable for a planned story; it becomes blocking only when the story is marked implemented.

## Manual Review

Manual spot checks are valid evidence when labels are missing, but they must name:

- sample count
- selection method
- reviewed fields
- observed failure modes
- whether the evidence is gold, silver, or exploratory
