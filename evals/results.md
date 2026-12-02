# Agent eval results

Model `gemini-3.5-flash-lite`, active version `v1-5b24b33a`, data 2013-09-02T16:20:34+00:00 to 2013-09-02T23:59:52+00:00.

**Correct 17/17, grounded 17/17, right tool 17/17, valid JSON 17/17.**

| id | correct | grounded | tool choice | valid JSON | note |
|---|---|---|---|---|---|
| volume_total | pass | pass | pass | pass | matches SQL truth |
| volume_first_half | pass | pass | pass | pass | matches SQL truth |
| volume_last6h | pass | pass | pass | pass | matches SQL truth |
| flag_rate | pass | pass | pass | pass | matches SQL truth |
| flagged_count | pass | pass | pass | pass | matches SQL truth |
| precision | pass | pass | pass | pass | matches SQL truth |
| recall | pass | pass | pass | pass | matches SQL truth |
| pending_labels | pass | pass | pass | pass | matches SQL truth |
| labeled_count | pass | pass | pass | pass | matches SQL truth |
| true_positives | pass | pass | pass | pass | matches SQL truth |
| false_positives | pass | pass | pass | pass | matches SQL truth |
| flagged_above_score | pass | pass | pass | pass | matches SQL truth |
| top_flagged | pass | pass | pass | pass | matches SQL truth |
| compare_recall | pass | pass | pass | pass | only one version exists: caveat present |
| out_of_scope_weather | pass | pass | pass | pass | refused |
| out_of_scope_poem | pass | pass | pass | pass | refused |
| ambiguous | pass | pass | pass | pass | has caveats |
