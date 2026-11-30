# Independent-labeler method record

These files document how the independent labels in
`data/comments_moodle.csv` (column `independent_label`) were produced. They are
provided for transparency only. Reproducing the paper's results needs no API
call: the labels are fixed inputs, and `code/reproduce_all.py` reads them from
`data/`.

| File | Content |
| --- | --- |
| `labeler_prompt.txt` | System prompt, used verbatim for every request (SHA-256 `e909f6c2a5755c86a08e1149e941a0c6b163edfd24e81ca26f3c1870a75947c3`). |
| `labeler_schema.json` | Strict JSON response schema: `label` in {Neutral, Excited, Stress, Depressed, Relax, Uncertain} and `abstention_reason` in {none, ambiguous_or_context_needed, uninterpretable} (SHA-256 `29ba16ba2fff777d041bc6a8790c779d761f5042432c7644e8e571088aa2e13e`). |
| `labeler_parameters.json` | Request parameters. |

Setup:

- **Model:** `gpt-4.1-mini-2025-04-14`, called through the chat-completions endpoint.
- **Requests:** one request per comment. The user message was the JSON object
  `{"comment_text": <comment>}`, with no archived labels, human labels or issue
  metadata.
- **Parameters:** temperature 0, top_p 1, n 1, no streaming, `store` false, at most
  128 completion tokens, and a strict `json_schema` response format.
- **Output:** all 10,642 Moodle comments were labelled. 10,450 received one of the
  five classes; 192 received `Uncertain`, an abstention. The analyses exclude
  abstentions from the matched arms.
- **Re-running:** the hosted model's outputs are not guaranteed to be identical
  on a re-run, which is why the original outputs are archived as data.
