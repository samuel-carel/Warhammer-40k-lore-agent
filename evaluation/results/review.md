# Qualitative spot check

The reported success rates are structural proxies, not factual accuracy scores.
The benchmark does not establish that either assistant gives reliable lore.

- In `lore-02`, the baseline incorrectly identifies Sanguinius as an Ultramarines
  primarch and explicitly rejects the correct answer. The current basic negation
  check catches this example; it cannot detect every contradiction.
- In `lore-03`, the harness faithfully reproduces graph claims that Angron belongs
  to the Blood Angels and originates from Signus Prime. These claims are incorrect,
  even though the graph citations and structural checks pass.
- In `compare-01`, the harness presents the graph's incorrect claim that Horus
  belongs to the Blood Angels. Passing the comparison proxy only means both subjects
  and citations appeared, not that the comparison was useful or true.

The supplied graph needs independent curation before this agent can be relied on
for canonical lore. See `raw.jsonl` for the full outputs and `traces.json` for
representative execution traces. This is a spot check, not a complete manual audit.
