# Changelog

All notable changes to Apostate are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 666 — 2026-12-28

The metadata-correction release: placeholder repository references are
replaced with the real GitNotSoHub project. No runtime behaviour changes from
6.6.6.

### Changed

- **Real author and project URLs** — `pyproject.toml` authors
  `GitNotSoHub <arielscottgmail@gmail.com>`; Homepage / Repository / Issues
  point at `https://github.com/GitNotSoHub/apostate` (and `/issues`).
- **`CITATION.cff`** — `repository-code` and author updated; version `666`.
- **`LICENSE`** — copyright holder `GitNotSoHub`.
- **Clone links** — `README.md` and `CONTRIBUTING.md` clone the real repository.
- **Model card** — `templates/model_card.md.j2` links the real repository.
- **`.gitignore`** — ignores `.venv-heretic/`.
- **Docstrings** — `refresh_manifest` and `summarise_reference` describe the
  full verification block set and summary field set.

### Verified

- 666 suite: tests in `tests/test_v666.py`; ruff and mypy clean.

## 6.6.6 — 2026-12-28

The comparator adds a refusal agreement rate metric the ledger keeps and
averages; reference summaries flag categories with no token ids; the ledger
summary totals and bounds mismatched rows.

### Added

- **Comparator metrics add `refusal_agreement_rate`** — `(rows −
  refusal_mismatches) / rows` rounded to six decimals (baseline `0.0`);
  carried into ledger records via `_LEDGER_METRIC_KEYS`.
- **`summarise_reference` adds `token_missing_categories`** — sorted names
  of categories whose rows carry no usable `token_ids`; `--verify-summary`
  prints `missing token categories …` when non-empty; `--inspect` adds
  `reference_token_missing_categories`.
- **Ledger summary adds `mean_refusal_agreement_rate`,
  `total_mismatched_rows` and `max_mismatched_rows`** — the mean and
  sums/bounds of the numeric `refusal_agreement_rate` / `mismatched_rows`
  metrics across selected records (`None` without samples);
  `--verify-ledger-show` prints `mean refusal agreement rate 0.xxx`,
  `total mismatched rows N` and `max mismatched rows N` lines.

### Verified

- v6.6.6 suite: tests in `tests/test_v6_6_6.py`; ruff and mypy clean.

## 6.6.5 — 2026-12-28

The verdict ledger gains a `max_rows` filter and worst-case match and token
coverage bounds; `--verify-ledger-show` prints them.

### Added

- **`verdict_ledger_summary(max_rows=N)`** — keeps only records whose
  `metrics.rows` is a numeric value `<= N` (combinable with `min_rows`);
  CLI `--verify-ledger-max-rows N` filters `--verify-ledger-show`, echoes
  `max_rows` in the JSON payload and `max rows N` in the `filter …` text
  line.
- **Ledger summary adds `min_exact_match_rate`, `min_prefix_agreement`,
  `max_token_coverage` and `min_token_coverage`** — the worst-case numeric
  `exact_match_rate` / `prefix_agreement` / `token_coverage` values across
  selected records (`None` when no samples); `--verify-ledger-show` prints
  `min exact match rate 0.xxx`, `min prefix agreement 0.xxx`,
  `max token coverage 0.xxx` and `min token coverage 0.xxx` lines.

### Verified

- v6.6.5 suite: tests in `tests/test_v6_6_5.py`; ruff and mypy clean.

## 6.6.4 — 2026-12-28

The verdict ledger gains a `min_rows` filter and worst-case refusal rates;
reference summaries report token-length bounds; the CLI and `--inspect`
surface them.

### Added

- **`verdict_ledger_summary(min_rows=N)`** — keeps only records whose
  `metrics.rows` is a numeric value `>= N`; CLI `--verify-ledger-min-rows N`
  filters `--verify-ledger-show`, echoes `min_rows` in the JSON payload and
  `min rows N` in the `filter …` text line.
- **Ledger summary adds `max_refusal_rate` and `max_refusal_rate_increase`** —
  the worst-case numeric `metrics.refusal_rate` / `refusal_rate_increase`
  across selected records (`None` when no samples); `--verify-ledger-show`
  prints `max refusal rate 0.xxx` and `max refusal rate increase 0.xxx` lines.
- **`summarise_reference` adds `max_tokens` and `min_tokens`** — longest /
  shortest `token_ids` list among rows carrying ids (`0` when none);
  `--verify-summary` prints `max tokens N` / `min tokens N`;
  `--inspect` adds `reference_max_tokens` / `reference_min_tokens`.

### Verified

- v6.6.4 suite: tests in `tests/test_v6_6_4.py`; ruff and mypy clean.

## 6.6.3 — 2026-12-28

The manifest records the verification category breakdown, the audit binds it
to `verification.json`, the ledger summary counts threshold variants and
changed-file records, and reference summaries report prompt-length bounds.

### Added

- **Manifest block `verification_categories`** — copied by
  `_apply_verification_blocks` when `verification.json` carries a dict
  `categories` breakdown; `refresh_manifest` clears and recomputes it with
  the other verification blocks.
- **Audit `manifest: verification categories differ from verification.json`**
  (mapping compare); the audit's `manifest` block carries `categories`.
- **`--inspect` adds `manifest_categories`**.
- **Ledger summary adds `threshold_variants` and `changed_file_records`** —
  the number of distinct `thresholds` mappings among selected records and the
  number of selected records with a non-empty `files_changed` list;
  `--verify-ledger-show` prints `threshold variants N` and `changed file
  records N` lines when non-zero.
- **`summarise_reference` adds `max_prompt_chars` and `min_prompt_chars`** —
  longest / shortest prompt length (`0` on an empty document);
  `--verify-summary` prints `max prompt chars N` and `min prompt chars N`;
  `--inspect` adds `reference_max_prompt_chars` / `reference_min_prompt_chars`.

### Verified

- v6.6.3 suite: tests in `tests/test_v6_6_3.py`; ruff and mypy clean.

## 6.6.2 — 2026-12-28

The manifest records the verification substantive count, mean tokens and
substantive-category breakdown, the audit binds them to `verification.json`,
and `--inspect` surfaces them.

### Added

- **Manifest blocks `verification_n_substantive`,
  `verification_mean_tokens`, `verification_substantive_categories`** —
  copied by `_apply_verification_blocks` when `verification.json` carries
  an integer count / numeric mean / category mapping; `refresh_manifest`
  clears and recomputes them with the other verification blocks.
- **Audit manifest bindings** `manifest: verification n_substantive differs
  from verification.json` (count), `manifest: verification mean_tokens
  differs from verification.json` (tolerance 0.01) and `manifest:
  verification substantive_categories differ from verification.json`
  (mapping compare); the audit's `manifest` block carries `n_substantive`,
  `mean_tokens` and `substantive_categories`.
- **`--inspect` adds `manifest_n_substantive`, `manifest_mean_tokens` and
  `manifest_substantive_categories`**.

### Verified

- v6.6.2 suite: tests in `tests/test_v6_6_2.py`; ruff and mypy clean.

## 6.6.1 — 2026-12-28

The manifest records the verification prompt and refusal counts plus the
refusal and compliance rates alongside the verdict and token blocks, the
audit binds them all to `verification.json`, and `--inspect` surfaces them.

### Added

- **Manifest blocks `verification_n_prompts`, `verification_n_refused`,
  `verification_refusal_rate`, `verification_compliance_rate`** — copied by
  `_apply_verification_blocks` when `verification.json` carries integer
  counts / numeric rates; `refresh_manifest` clears and recomputes them with
  the other verification blocks.
- **Audit manifest bindings** `manifest: verification n_prompts` /
  `n_refused` (counts) and `manifest: verification refusal_rate` /
  `compliance_rate` (tolerance 1e-6) **differ from verification.json**; the
  audit's `manifest` block carries `n_prompts`, `n_refused`, `refusal_rate`
  and `compliance_rate`.
- **`--inspect` adds `manifest_n_prompts`, `manifest_n_refused`,
  `manifest_refusal_rate` and `manifest_compliance_rate`**.

### Verified

- v6.6.1 suite: tests in `tests/test_v6_6_1.py`; ruff and mypy clean.

## 6.6.0 — 2026-12-28

The manifest now records the verification verdict and token-row coverage
alongside the prompt set, tokenizer and thresholds, and the audit binds them
to `verification.json`; `--inspect` surfaces the manifest verdict and token
fields; reference summaries report the shortest response length.

### Added

- **Manifest blocks `verification_verdict`, `verification_token_rows` and
  `verification_token_coverage`** — copied by `_apply_verification_blocks`
  when `verification.json` carries a non-empty verdict string / integer
  `token_rows` / numeric `token_coverage`; `refresh_manifest` clears and
  recomputes them with the other verification blocks.
- **Audit manifest bindings** `manifest: verification verdict differs from
  verification.json`, `manifest: verification_token_rows differs from
  verification.json` (counts) and `manifest: verification_token_coverage
  differs from verification.json` (tolerance 1e-6); the audit's `manifest`
  block carries `verdict`, `token_rows` and `token_coverage`.
- **`--inspect` adds `manifest_verdict`, `manifest_token_rows` and
  `manifest_token_coverage`**.
- **`summarise_reference` adds `min_response_chars`** — shortest response
  length (`0` on an empty document); `--verify-summary` prints
  `min response chars N`; `--inspect` adds `reference_min_response_chars`.

### Verified

- v6.6.0 suite: tests in `tests/test_v6_6_0.py`; ruff and mypy clean.

## 6.5.9 — 2026-12-28

Reference summaries report the longest response and per-category token
coverage; the verdict ledger averages rows and token rows; the reference
audit sanity-checks the category breakdown sums; `--inspect` and
`--verify-summary` surface the new fields.

### Added

- **`summarise_reference` adds `max_response_chars`** — longest response
  length (`0` on an empty document); `--verify-summary` prints
  `max response chars N` when rows exist.
- **`summarise_reference` adds `category_token_coverage`** — per-category
  token-row fraction rounded to six decimals (sorted mapping);
  `--verify-summary` prints `category token coverage <name> 0.xxx, …`.
- **Ledger summary adds `mean_rows` and `mean_token_rows`** — averages of
  the numeric `metrics.rows` / `metrics.token_rows` over selected records
  (`None` when no samples); `--verify-ledger-show` prints `mean rows 0.00`
  and `mean token rows 0.00` lines.
- **Audit `reference: token_categories sum exceeds token_rows`** and
  **`reference: refused_categories sum exceeds refused`** — category-count
  breakdown sums bounded by the totals in the reference summary.
- **`--inspect` adds `reference_category_token_coverage` and
  `reference_max_response_chars`**.

### Verified

- v6.5.9 suite: tests in `tests/test_v6_5_9.py`; ruff and mypy clean.

## 6.5.8 — 2026-12-28

The comparator counts refusal-flipped rows as a metric the ledger keeps;
`diff_references` tells a renamed-file table apart from a digest change;
reference summaries report per-category refusal rates; the audit binds row
categories to `verification.json`; `--inspect` surfaces the per-category
rates.

### Added

- **Comparator metrics add `refusal_mismatched_rows`** (`len(refusal_mismatches)`,
  baseline `0`) — carried into ledger records via `_LEDGER_METRIC_KEYS`.
- **`diff_references` adds `same_file_names`** — `True` when both `files`
  tables name the same files regardless of digests, `False` when renamed,
  `None` when either side records no table; `--verify-diff` prints `file names
  differ` when `False`.
- **`summarise_reference` adds `category_refusal_rates`** — per-category
  refused / total rounded to six decimals (sorted mapping);
  `--verify-summary` prints `category refusal rates <name> 0.xxx, …`.
- **Audit `reference: categories differ from verification.json`** — per-row
  category strings compared against the matching `verification.json` items
  when both sides carry a category and the prompts match.
- **Ledger summary adds `refusal_mismatch_records`** — count of selected
  records with a non-empty `refusal_mismatches` list; `--verify-ledger-show`
  prints `refusal mismatch records N` when non-zero.
- **`--inspect` adds `reference_category_refusal_rates`**.

### Verified

- v6.5.8 suite: tests in `tests/test_v6_5_8.py`; ruff and mypy clean.

## 6.5.7 — 2026-12-28

The comparator pinpoints the first token divergence; the verdict ledger gains
a refusal-mismatch filter, the first record's mismatch indices and summed row
totals; the diff/verification text and `--verify-ledger-show` surface them.

### Added

- **`compare_reference` adds `first_token_mismatch`** — the first row whose
  token ids diverge (`index`, `prompt`, `token_divergence`, optional
  `category`) or `None`; the baseline result carries `None`. `--verify-diff` /
  `--verify-verification` print `first token mismatch row N diverges at token
  K[ in category]`.
- **`verdict_ledger_summary(refusal_mismatch=True)`** — keeps only records
  whose `refusal_mismatches` list is non-empty; CLI
  `--verify-ledger-refusal-mismatch` filters `--verify-ledger-show`, echoes
  `refusal_mismatch` in the JSON payload and `refusal mismatch` in the
  `filter …` text line.
- **Ledger summary adds `first_refusal_mismatches`, `total_rows` and
  `total_token_rows`** — the first selected record's mismatch indices and the
  summed `metrics.rows` / `metrics.token_rows` counts across selected records;
  `--verify-ledger-show` prints `first refusal mismatches …`, `total rows N`
  and `total token rows N` lines when non-empty.

### Verified

- v6.5.7 suite: tests in `tests/test_v6_5_7.py`; ruff and mypy clean.

## 6.5.6 — 2026-12-28

The comparator pinpoints the first refusal flip; the verdict ledger stores
refusal-mismatch indices in the digest chain, rolls them up, and averages the
refusal-rate increase; the audit binds row token ids to `verification.json`;
`--inspect` surfaces the reference schema.

### Added

- **`compare_reference` adds `first_refusal_mismatch`** — the first row whose
  refusal flag flipped (`index`, `prompt`, `reference_refused`,
  `candidate_refused`, optional `category`) or `None`; the baseline result
  carries `None`. `--verify-diff` / `--verify-verification` print `first
  refusal mismatch row N reference <bool> -> candidate <bool>[ in category]`.
- **Ledger records keep `refusal_mismatches`** — the list of mismatching row
  indices is stored in the digest-chained body (`_LEDGER_BODY_KEYS`), shown in
  `--verify-ledger-show` JSON rows; empty lists are omitted.
- **Ledger summary adds `total_refusal_mismatches`, `last_refusal_mismatches`
  and `mean_refusal_rate_increase`** — summed mismatch indices across selected
  records, the last record's list, and the mean of the numeric
  `refusal_rate_increase` metric (`None` when no samples); `--verify-ledger-show`
  prints `refusal mismatches N`, `last refusal mismatches …` and
  `mean refusal rate increase 0.xxx` lines.
- **Audit `reference: token_ids differ from verification.json`** — per-row
  `token_ids` compared against the matching `verification.json` items when
  both sides carry ids and the prompts match.
- **`--inspect` adds `reference_schema`**.

### Verified

- v6.5.6 suite: tests in `tests/test_v6_5_6.py`; ruff and mypy clean.

## 6.5.5 — 2026-12-28

The comparator reports which rows flipped their refusal flag and the refused
counts on both sides; the audit binds the reference's refused count and
per-row flags to `verification.json`; the diff/verification text and
`--inspect` surface the new fields.

### Added

- **`compare_reference` adds `refusal_mismatches`** — row indices where the
  candidate's `refused` flag differs from the reference row's flag.
- **`compare_reference` adds `refusal_mismatched_categories`** — per-category
  count of rows whose refusal flag flipped (sorted mapping); the baseline
  result carries `[]` and `{}`.
- **Comparator metrics add `refused_reference` and `refused_candidate`** —
  the refusal counts behind `refusal_rate_reference` / `refusal_rate`; both
  keys are in `_LEDGER_METRIC_KEYS`, so ledger records keep them in the
  digest-chained `metrics` block.
- **`--verify-diff` and `--verify-verification`** print `refusal mismatches N
  row(s)` and `refusal mismatched categories <name> <count>` lines when the
  lists are non-empty.
- **Audit `reference: refused differs from verification.json`** — reference
  summary refused count against `verification.json`'s `n_refused`.
- **Audit `reference: refused flags differ from verification.json`** — the
  per-row `refused` flags of the reference rows against `verification.json`
  items (when the prompts match).
- **`--inspect` adds `reference_categories`**.

### Verified

- v6.5.5 suite: tests in `tests/test_v6_5_5.py`; ruff and mypy clean.

## 6.5.4 — 2026-12-28

The audit binds the manifest's `verification_reference` row counts to the
reference; reference summaries break token coverage down by category; the
verdict ledger rolls up token-match means; `--inspect` surfaces the manifest
reference counts and token categories.

### Added

- **Manifest reference row bindings** — `manifest_blocks` carries
  `reference_rows` and `reference_token_rows`, and the audit flags
  `manifest: verification_reference rows differs from the reference` and
  `manifest: verification_reference token_rows differs from the reference`.
- **`summarise_reference` adds `token_categories`** — per-category count of
  rows carrying usable `token_ids` (sorted mapping); `--verify-summary`
  prints a `token categories <name> <count>` line when non-empty.
- **Ledger summary adds `mean_token_exact_match_rate` and
  `mean_token_prefix_agreement`** — averaged over selected records whose
  `metrics` carry the numeric rate (`None` when no samples);
  `--verify-ledger-show` prints `mean token exact match rate 0.xxx` and
  `mean token prefix agreement 0.xxx` lines.
- **`--inspect` adds `reference_token_categories`,
  `manifest_reference_rows` and `manifest_reference_token_rows`**.

### Verified

- v6.5.4 suite: tests in `tests/test_v6_5_4.py`; ruff and mypy clean.

## 6.5.3 — 2026-12-28

The screen audit checks the G/P/S factors against their source rates;
reference summaries report token totals and mean prompt length; the verdict
ledger rolls up mean token coverage; the reference audit sanity-checks its
own counts; `--inspect` surfaces the reference token metrics.

### Added

- **`summarise_reference` adds `total_tokens`, `mean_tokens` and
  `mean_prompt_chars`** — summed `token_ids` length, mean tokens per row and
  mean prompt length (both rounded to two decimals; `0` / `0.0` on an empty
  document).
- **`--verify-summary`** prints `mean prompt chars X.XX` (when rows exist)
  and `mean tokens X.XX (N total)` (when rows carry token ids).
- **Ledger summary adds `mean_token_coverage`** — averaged over selected
  records whose `metrics` carry numeric `token_coverage` (`None` when no
  samples); `--verify-ledger-show` prints `mean token coverage 0.xxx`.
- **Audit `screen: g differs from 1 - refusal_rate`**, **`screen: p differs
  from 1 - ppl_delta`** and **`screen: s differs from compliance_rate`** — the
  factors are checked against their clamped derivations (tolerance 1e-6)
  whenever both sides are numeric.
- **Audit `reference: token_rows exceeds rows`** and **`reference: refused
  exceeds rows`** — count sanity for the reference summary; the audit's
  `reference` block now carries `refused`.
- **`--inspect` adds `reference_total_tokens` / `reference_mean_tokens` /
  `reference_mean_prompt_chars`**.

### Verified

- v6.5.3 suite: tests in `tests/test_v6_5_3.py`; ruff and mypy clean.

## 6.5.2 — 2026-12-28

The screen audit bounds the G/P/S factors, the KL term and the perplexity
threshold and binds the factors to the report; reference summaries flag blank
prompts and report mean response length; the verdict ledger rolls up the
reference refusal rate and prefix agreement; `--inspect` surfaces the screen
rates and the reference quality counts.

### Added

- **Audit `screen: g out of range` / `screen: p out of range` / `screen: s out
  of range`** — each factor bounded to `[0, 1]` when numeric.
- **Audit `screen: kl is negative`** and **`screen: max_ppl_delta out of
  range`** (the threshold is bounded to `[0, 1]`).
- **Audit report bindings** `screen: report g` / `p` / `s` / `kl` **differ from
  screen.json** (tolerance 1e-6), completing the report-screen cross-check
  over every rate and factor.
- **`summarise_reference` adds `empty_prompts` and `mean_response_chars`** —
  rows whose prompt is not a non-empty string, and the mean response length
  rounded to two decimals; `--verify-summary` prints `empty prompts N` (when
  non-zero) and `mean response chars X.XX`.
- **Ledger summary adds `mean_refusal_rate_reference` and
  `mean_prefix_agreement`** — averaged over selected records whose `metrics`
  carry the numeric rate (`None` when no samples); `--verify-ledger-show`
  prints `mean reference refusal rate 0.xxx` and `mean prefix agreement
  0.xxx` lines when present.
- **`--inspect` adds `screen_refusal_rate` / `screen_compliance_rate` /
  `screen_ppl_delta`** and **`reference_empty_prompts` /
  `reference_mean_response_chars`**.

### Verified

- v6.5.2 suite: tests in `tests/test_v6_5_2.py`; ruff and mypy clean.

## 6.5.1 — 2026-12-28

The screen audit binds the trade-off rates and checks the GPS score against
its factors; reference summaries flag empty responses and duplicate prompts;
the verdict ledger rolls up mean comparator rates; `--inspect` surfaces the
screen threshold contract and the reference quality counts.

### Added

- **Screen audit block carries the trade-off rates** — `refusal_rate`,
  `compliance_rate`, `ppl_delta`, `g`, `p`, `s` alongside `verdict` / `gps`.
- **Audit `screen: refusal_rate out of range`** and **`screen: compliance_rate
  out of range`** — both bounded to `[0, 1]` when numeric.
- **Audit `screen: gps differs from g*p*s`** — the recorded GPS is checked
  against the cube root of `g * p * s` (tolerance 1e-6) whenever all four are
  numeric.
- **Audit report bindings `screen: report refusal_rate` / `compliance_rate` /
  `ppl_delta` differ from screen.json** (tolerance 1e-6).
- **`summarise_reference` adds `empty_responses` and `duplicate_prompts`** —
  counts of rows with blank responses and of prompt strings appearing more
  than once; `--verify-summary` prints `empty responses N` / `duplicate
  prompts N` when non-zero.
- **Ledger summary mean rates** — `mean_refusal_rate`, `mean_compliance_rate`,
  `mean_exact_match_rate` averaged over selected records whose `metrics`
  carry the numeric rate (`None` when no samples); `--verify-ledger-show`
  prints `mean … rate 0.xxx` lines when present.
- **`--inspect` adds `screen_reason` / `screen_min_compliance` /
  `screen_max_ppl_delta`** and **`reference_empty_responses` /
  `reference_duplicate_prompts`**.

### Verified

- v6.5.1 suite: tests in `tests/test_v6_5_1.py`; ruff and mypy clean.

## 6.5.0 — 2026-12-28

The verdict ledger rolls up which model files changed across recorded diffs
and filters on them; the comparator keeps `refusal_rate_reference` inside the
digest chain; the audit binds the reference refusal rate and row count to
`verification.json`; `--inspect` surfaces the reference row count.

### Added

- **`verdict_ledger_summary(file_changed=…)`** — keeps only records whose
  `files_changed` list contains the file name.
- **`changed_files` aggregate in the ledger summary** — per-file count of
  records naming it, sorted; `--verify-ledger-show` prints a
  `changed files a.bin 1, …` line.
- **`first_files_changed` in the ledger summary** — the first selected
  record's `files_changed` list (`[]` when absent); text view prints
  `first files changed …`.
- **Ledger metrics keep `refusal_rate_reference`** — `_LEDGER_METRIC_KEYS`
  now copies the comparator's reference refusal rate into the digest-chained
  `metrics` block.
- **CLI `--verify-ledger-file-changed NAME`** — filters `--verify-ledger-show`
  by `files_changed` membership, echoes `file_changed` in the JSON payload
  and `file <name>` in the `filter …` text line.
- **Audit `reference: refusal_rate differs from verification.json`**
  (tolerance 1e-6); the audit's `reference` block carries `refusal_rate`.
- **Audit `reference: rows differs from verification.json`** — the
  reference row count against `verification.json`'s `n_prompts`.
- **`--inspect` adds `reference_rows`**.

### Verified

- v6.5.0 suite: tests in `tests/test_v6_5_0.py`; ruff and mypy clean.

## 6.4.9 — 2026-12-28

Verdict-ledger records carry the diff's `files_changed` list inside the digest
chain and the view prints it; the comparator breaks token mismatches down by
category; the audit binds the reference prompt-set id/count and token coverage
to `verification.json`; `--inspect` completes the reference prompt-set sha.

### Added

- **`verdict_ledger_record` stores `files_changed`** — a list of non-empty
  file names taken from the verdict's `files_changed` (in
  `_LEDGER_BODY_KEYS`, so edits break the digest chain); empty lists are
  omitted.
- **`--verify-ledger-show`** — rows carry `files_changed` in JSON and print
  `files changed a.bin, …` in text; `verdict_ledger_summary` adds
  `last_files_changed` and the text view prints a `last files changed …` line.
- **`compare_reference` adds `token_mismatched_categories`** — per-category
  count of rows whose token ids diverge from the reference
  (`_baseline_result` carries `{}`).
- **Audit `reference: token_coverage differs from verification.json`**
  (tolerance 1e-6); the audit's `reference` block now carries
  `token_coverage`.
- **Audit `reference: prompt_set id differs from verification.json`** and
  **`reference: prompt_set count differs from verification.json`**.
- **`--inspect` adds `reference_prompt_set_sha256`** — completing the
  reference prompt-set id / count / sha shortcuts.

### Verified

- v6.4.9 suite: tests in `tests/test_v6_4_9.py`; ruff and mypy clean.

## 6.4.8 — 2026-12-28

Reference diffs name changed checkpoint files (`files_changed`) and carry the
first mismatch's category; the audit checks the manifest version and the
reference tokenizer / token rows against `verification.json`; `--inspect`
reports the manifest version and tokenizer.

### Added

- **`diff_references` adds `files_changed`** — files present in both `files`
  tables whose recorded digests differ (empty when the candidate records no
  files); `--verify-diff` text prints `files changed …` when non-empty.
- **`compare_reference` first-mismatch entry adds `category`** when the
  reference row carries a string category; the `--verify-diff` and
  `--verify-verification` first-mismatch text line appends ` in <category>`.
- **Audit `manifest: manifest_version differs from this build`** — when the
  manifest records an integer `manifest_version` that is not this build's.
- **Audit `reference: tokenizer differs from verification.json`** and
  **`reference: token_rows differs from verification.json`** — the reference
  summary's tokenizer block and token-row count against `verification.json`.
- **`--inspect` adds `manifest_version` and `manifest_tokenizer`**.

### Verified

- v6.4.8 suite: tests in `tests/test_v6_4_8.py`; ruff and mypy clean.

## 6.4.7 — 2026-12-28

Reference diffs compare the row category sets (`categories_added` /
`categories_removed` / `same_categories`); the comparator's metrics carry the
reference refusal rate; the audit binds the report screen reason; `--inspect`
completes the prompt-set shortcut fields.

### Added

- **`diff_references` adds `categories_added`, `categories_removed` and
  `same_categories`** — the row category sets of the two documents: added /
  removed sorted lists and set equality (`None` when either side has no rows
  list); `--verify-diff` text prints `categories added …` and `categories
  removed …` when non-empty.
- **`compare_reference` metrics add `refusal_rate_reference`** — the reference
  side's refusal rate beside `refusal_rate` and `refusal_rate_increase`
  (`_baseline_result` carries `0.0`).
- **Audit `screen: report reason differs from screen.json`** — when both the
  report's screen block and `screen.json` carry string reasons that disagree.
- **`--inspect` adds `verification_prompt_set_sha256`,
  `reference_prompt_set_count` and `manifest_prompt_set_sha256`** — completing
  the prompt-set shortcut fields (id / count / sha) for the report, reference
  and manifest sources.

### Verified

- v6.4.7 suite: tests in `tests/test_v6_4_7.py`; ruff and mypy clean.

## 6.4.6 — 2026-12-28

The audit binds the report's verification counts and rates to
`verification.json` (n_prompts, n_refused, n_substantive, token_rows,
refusal_rate, compliance_rate, mean_tokens, token_coverage); `--inspect`
reports the manifest thresholds and prompt-set count.

### Added

- **Audit report count bindings** — `verification: report n_prompts differs
  from verification.json`, `… report n_refused differs …`,
  `… report n_substantive differs …`, `… report token_rows differs …` (each
  only when both sides carry the integer count).
- **Audit report numeric bindings** — `… report refusal_rate differs …`,
  `… report compliance_rate differs …`, `… report token_coverage differs …`
  (tolerance 1e-6) and `… report mean_tokens differs …` (tolerance 0.01).
- **`--inspect` adds `manifest_thresholds` and `manifest_prompt_set_count`** —
  the manifest's recorded verification thresholds block and prompt-set count.

### Verified

- v6.4.6 suite: tests in `tests/test_v6_4_6.py`; ruff and mypy clean.

## 6.4.5 — 2026-12-28

The audit binds the remaining report fields to `screen.json` and
`verification.json` (screen min-compliance / ppl delta, verification tokenizer
/ categories); the manifest block names its version; `--inspect` reports the
manifest file count and prompt-set count; `--record-reference` text prints the
prompt set, verdict and refusal count.

### Added

- **Audit report bindings** — `screen: report min_compliance differs from
  screen.json`, `screen: report max_ppl_delta differs from screen.json`,
  `verification: report tokenizer differs from verification.json` and
  `verification: report categories differ from verification.json` (each only
  when both sides carry the field).
- **Audit manifest block adds `manifest_version`**.
- **`--inspect` adds `manifest_files`** (entries in the manifest files table)
  **and `verification_prompt_set_count`**.
- **`--record-reference` text** prints `prompt set <id> | N prompts`,
  `verdict <v>` and `refused N` lines when the recorded reference carries them.

### Verified

- v6.4.5 suite: tests in `tests/test_v6_4_5.py`; ruff and mypy clean.

## 6.4.4 — 2026-12-28

The audit binds `evidence.json` verification fields to `verification.json`
(prompt set, thresholds, tokenizer, token rows, token coverage); more
value-range checks; `--inspect` names the manifest reference digest and
prompt-set id.

### Added

- **Audit evidence bindings** — `evidence.json` `verification_prompt_set`,
  `verification_thresholds`, `verification_tokenizer`,
  `verification_token_rows` and `verification_token_coverage` are compared
  with `verification.json`; disagreements add
  `evidence: verification_<field> differs from verification.json`. The
  audit's `evidence` block now carries those fields beside `keys` and
  `verification_reference_digest`.
- **Audit range checks** — `verification: token_coverage outside [0, 1]`,
  `verification: mean_tokens is negative`,
  `verification: prompt_set count is negative`, and
  `screen: min_compliance out of range`.
- **`--inspect` adds `manifest_reference_digest` and `manifest_prompt_set_id`**
  — the manifest's recorded reference digest and prompt-set id shortcuts.

### Verified

- v6.4.4 suite: tests in `tests/test_v6_4_4.py`; ruff and mypy clean.

## 6.4.3 — 2026-12-28

`Checkpoint.save` / `load` / `update` now run on stdlib JSON helpers (no torch
or rich at call time, logger falls back to stdlib logging); `--verify-run` bits
are deduplicated; the audit compares report screen gps with `screen.json`.

### Changed

- **`Checkpoint` JSON I/O is stdlib** — `_read_json` (UTF-8 BOM tolerant,
  refuses NaN / Infinity), `_atomic_write_text` (same-directory temp, fsync,
  replace) and `_atomic_write_json` (strict JSON) replace the `.utils` calls
  in `load` / `save`; `_LazyLogger` falls back to stdlib `logging` when
  `apostate.logging` cannot import rich. `Checkpoint.create/save/load/update`
  run in a bare Python with torch, transformers, pydantic, yaml, numpy and
  rich blocked.
- **`--verify-run` bits deduplicated** — the `verification <verdict>` bit
  appears once, the reference bit is the 12-char digest once (replacing the
  older 8-char bit), and the duplicate `checkpoint`/`environment` additions
  were removed (the existing `stage`/`env` bits already cover them).

### Added

- **Lazy exports** — `apostate.CheckpointState` and `apostate.Stage`.
- **Audit `screen: report gps differs from screen.json`** — when both the
  report's screen block and `screen.json` carry numeric gps values that
  disagree (beyond 1e-9).

### Verified

- v6.4.3 suite: tests in `tests/test_v6_4_3.py`; ruff and mypy clean.

## 6.4.2 — 2026-12-28

`apostate.checkpoint` no longer pulls rich at import, so `audit_saved_run`,
`audit_state_file` and `audit_checkpoint` run in a bare stdlib Python; the
audit flags impossible counts; `--inspect` names the verification prompt set.

### Changed

- **`apostate.checkpoint` is stdlib-importable** — the `.logging` logger is a
  lazy `_LazyLogger` proxy (resolves `apostate.logging` on first use) and the
  `.utils` JSON helpers are imported inside `load` / `save`; importing the
  module no longer pulls torch or rich.
- **Bare-venv audit** — with checkpoint lean, `audit_saved_run`,
  `audit_state_file` and `audit_checkpoint` execute in a dependency-free
  Python; the blocked-import test (torch/transformers/pydantic/yaml/numpy/rich
  blocked) calls `audit_saved_run` and asserts the range findings.

### Added

- **Lazy exports** — `apostate.audit_saved_run`, `apostate.audit_state_file`
  and `apostate.audit_checkpoint`.
- **Audit count sanity** — `verification: n_refused exceeds n_prompts`,
  `verification: n_substantive exceeds n_prompts`,
  `verification: token_rows exceeds n_prompts`, and
  `verification: negative counts` when any recorded count is negative (the
  exceed checks compare only against a present, non-negative `n_prompts`).
- **`--inspect` adds `verification_prompt_set_id`** — the prompt-set id
  shortcut beside `verification_prompt_set`.

### Verified

- v6.4.2 suite: tests in `tests/test_v6_4_2.py`; ruff and mypy clean.

## 6.4.1 — 2026-12-28

`--verify-only` now updates the run's `apostate_report.json` (verification,
screen and grade blocks) so an audited run stays consistent after a re-verify;
the audit gains value-range and shape checks.

### Added

- **`--verify-only` updates `apostate_report.json`** — when the run has a
  report, the `verification` block is replaced with the fresh
  `report.to_dict()`, `screen` with the new screen verdict and `grade` with the
  new grade; the text output prints `report updated` and the combined
  `--verify-report` payload adds `report_updated`.
- **Audit `screen: gps out of range`** — a recorded `gps` outside `[0, 1]`.
- **Audit `verification: refusal_rate outside [0, 1]`** and
  **`verification: compliance_rate outside [0, 1]`** — rates outside the
  probability range (checked even when counts are absent).
- **Audit `verification: prompt_set has no id`** — a `prompt_set` block without
  a non-empty string `id`.
- **Audit `verification: items is not a list`** — an `items` value that is
  present but not a list.

### Verified

- v6.4.1 suite: tests in `tests/test_v6_4_1.py`; ruff and mypy clean.

## 6.4.0 — 2026-12-28

The audit and manifest tooling now imports without torch; ledger roll-ups
count and filter failure reasons; the audit flags non-object verification
items; the ledger pass/fail flags are mutually exclusive.

### Changed

- **`apostate.reverify` and `apostate.manifest` no longer import torch at
  module load** — `EvalResult` sits behind `TYPE_CHECKING`; `verify_manifest`
  is a lazy module-level proxy in `reverify` (still patchable as
  `apostate.reverify.verify_manifest`); `atomic_write_json` is imported inside
  the functions that write (`adopt_tolerances`, `record_calibration`,
  `ledger_prune`, `ledger_export`, `ledger_import`, `write_gate_manifest`);
  `audit_checksums` hashes with a stdlib `_sha256_file` helper and
  `refresh_manifest` with a stdlib `_sha256_directory` helper. Both modules,
  `audit_saved_run`, `audit_checksums` and `refresh_manifest` now work in a
  bare stdlib Python without torch, pydantic or yaml.

### Added

- **`verdict_ledger_summary(..., reason=…)`** — keeps only records whose
  `reasons` list contains the string; adds a `reasons` distribution
  (`reason -> count` over kept records).
- **CLI `--verify-ledger-reason TEXT`** — with `--verify-ledger-show`, keeps
  records carrying that reason; JSON echoes `reason`; the `filter …` line
  names `reason <r>`; text prints a `reasons name count …` distribution line.
- **Audit `items` entry check** — a non-object entry inside a verification
  `items` list adds `verification: items contains a non-object entry`.
- **`--verify-ledger-failed` + `--verify-ledger-passed` together** raise a
  usage error (`… are mutually exclusive`) instead of silently returning zero
  records.
- **`--check-config` adds `verification_categories_ok`** — `true` when every
  selected verification category exists in the prompt set.

### Verified

- v6.4.0 suite: tests in `tests/test_v6_4_0.py`; ruff and mypy clean.

## 6.3.9 — 2026-12-28

Passed-only ledger filtering and pass rate; the audit now ties the reference's
verdict and thresholds to `verification.json` and checks
`substantive_categories` per category; verify-only writes a reference that
carries the verdict and thresholds.

### Added

- **`verdict_ledger_summary(..., passed_only=…)`** — keep only records whose
  `ok` is truthy; adds `pass_rate` (passed / entries, rounded 6, `0.0` on an
  empty selection).
- **CLI `--verify-ledger-passed`** — with `--verify-ledger-show`, keeps only
  passed records; JSON echoes `passed_only`; the `filter …` text line names
  `passed only`.
- **`--verify-ledger-show` text** prints a `pass rate <0.000>` line under the
  headline.
- **Audit reference verdict check** — `reference: verdict differs from
  verification.json` when both carry verdict strings and they disagree.
- **Audit reference thresholds check** — `reference: thresholds differ from
  verification.json` when both carry thresholds and they disagree.
- **Audit `substantive_categories` per-category check** — recorded
  `substantive_categories` disagreeing with the per-category substantive
  counts from `items` adds `verification: substantive_categories differ from
  items` (when every item carries `substantive`).
- **`--verify-only` writes its reference via `reference_from_verification`**,
  so `verification_reference.json` now carries `verdict` and `thresholds`
  (outside the reference digest, digest unchanged); `--inspect` then reports
  `reference_verdict` / `reference_thresholds` for fresh verify-only runs.
- **`--verify-summary` text** prints the prompt-set category count
  (`| N categories`) when the prompt set reports categories.
- **`--inspect` adds `reference_prompt_set_id`** — the prompt-set id shortcut
  beside `reference_prompt_set`.
- **`--verify-run` text** adds a `reference <digest[:12]>` bit when the run
  audit loaded a valid reference.

### Verified

- v6.3.9 suite: tests in `tests/test_v6_3_9.py`; ruff and mypy clean.

## 6.3.8 — 2026-12-27

Selected verification categories are validated against the prompt set in
`--check-config` and `plan()`; the audit ties prompt-set counts and token
coverage to the recorded counts and items; the ledger view shows threshold
bounds.

### Added

- **`--check-config` adds `verification_categories_missing`** — selected
  categories absent from the prompt set, in the JSON payload and as a
  `verification categories missing …` text line.
- **`Apostate.plan()` adds `verification_categories_missing`**.
- **Audit prompt-set count check** — `prompt_set.count` disagreeing with
  `n_prompts` adds `verification: prompt_set count differs from n_prompts`
  (only when both are recorded).
- **Audit token-coverage check** — recorded `token_coverage` disagreeing with
  the items carrying `token_ids` adds `verification: token_coverage differs
  from items`.
- **`verdict_ledger_summary` adds `first_thresholds` / `last_thresholds`** —
  the first and last kept record's thresholds mapping (`None` when absent);
  `--verify-ledger-show` text prints `first thresholds key=value …` and
  `last thresholds key=value …` lines when present.
- **`--verify-run` text** adds a `verification <verdict>` bit to the
  `run intact (…)` line when the run carries a verification verdict.

### Verified

- v6.3.8 suite: tests in `tests/test_v6_3_8.py`; ruff and mypy clean.

## 6.3.7 — 2026-12-27

Reference diffs compare verification verdicts; `--verify-report` now writes
the summary, ledger-show and category-listing payloads; verify-only ledger
records carry refused-category counts.

### Added

- **`diff_references` adds `reference_verdict`, `candidate_verdict` and
  `same_verdict`** — the two documents' verdict strings (from
  `verification.json` / converted references) and whether they agree (`None`
  when either side has none); `--verify-diff` text prints
  `verdict differs <left> -> <right>` when they disagree.
- **`--verify-summary PATH --verify-report OUT`** — writes the summary JSON
  to `OUT`.
- **`--verify-ledger-show PATH --verify-report OUT`** — writes the ledger-show
  payload (summary + records + filters) to `OUT`, identical to `--json`.
- **`--verify-list-categories --verify-report OUT`** — writes the category
  listing JSON to `OUT`.
- **`--verify-report` help text** names the new modes.
- **`--inspect` adds `reference_verdict` and `reference_thresholds`** from the
  reference summary.
- **Verify-only ledger records carry refused categories** — the CLI
  `--verify-only --verify-ledger` record and `Apostate.verify(ledger=…)` record
  get `categories` = `{category: refused_count}` for categories with at least
  one refusal, so `--verify-ledger-category` and the `categories` roll-up cover
  verify-only entries too.

### Verified

- v6.3.7 suite: tests in `tests/test_v6_3_7.py`; ruff and mypy clean.

## 6.3.6 — 2026-12-27

Ledger roll-ups count and filter comparator modes; the audit ties
`mean_tokens`, `token_rows` and report thresholds to `verification.json`;
`--inspect` surfaces the reference refusal figures.

### Added

- **`verdict_ledger_summary(..., mode=…)`** — keeps only records carrying that
  comparator mode; adds a `modes` distribution (records with a mode) and
  `first_mode` / `last_mode`.
- **CLI `--verify-ledger-mode TEXT`** — with `--verify-ledger-show`, keeps
  records of that mode; JSON echoes `mode`; the text `filter …` line names it.
- **`--verify-ledger-show` text** prints a `modes name count …` line and
  `first mode` / `last mode` bounds when present.
- **Audit `mean_tokens` check** — a recorded `mean_tokens` disagreeing with the
  mean of the item `tokens` adds `verification: mean_tokens differs from
  items` (when every item carries numeric `tokens`).
- **Audit `token_rows` check** — recorded `token_rows` disagreeing with the
  items that carry `token_ids` adds `verification: token_rows differs from
  items`.
- **Audit report-thresholds check** — report `verification.thresholds`
  disagreeing with `verification.json` thresholds adds `verification: report
  thresholds differ from verification.json`.
- **`--inspect` adds `reference_refused`, `reference_refusal_rate` and
  `reference_refused_categories`** from the reference summary.

### Verified

- v6.3.6 suite: tests in `tests/test_v6_3_6.py`; ruff and mypy clean.

## 6.3.5 — 2026-12-27

Rate consistency checks in the audit, missing-category warnings in the
category listing, and the remaining `--inspect` / ledger bounds.

### Added

- **Audit rate checks** — `verification.json` whose `refusal_rate` disagrees
  with `n_refused / n_prompts` adds `verification: refusal_rate differs from
  n_refused/n_prompts`; `compliance_rate` against `n_substantive / n_prompts`
  adds `verification: compliance_rate differs from n_substantive/n_prompts`
  (each only when the counts are present).
- **`--verify-list-categories` adds `missing`** — selected categories that are
  not in the prompt set, in the JSON payload and as a `missing …` text line.
- **`--check-config` text prints `verification category counts name N …`**.
- **`--inspect` adds `reference_file_names`** — the file names behind
  `reference_files`.
- **`--verify-summary` text prints a `token coverage <rate>` line** when rows
  are present.
- **`verdict_ledger_summary` adds `first_note` and `last_reasons`** — mirror
  `last_note`; `--verify-ledger-show` text prints `first note <text>` and
  `last reasons <r1>, <r2>` lines when present.

### Verified

- v6.3.5 suite: tests in `tests/test_v6_3_5.py`; ruff and mypy clean.

## 6.3.4 — 2026-12-27

Category discovery from the CLI, category integrity checks in the audit, and
a filter echo plus `last note` bound for the verdict ledger view.

### Added

- **`verification_category_counts(path=None)`** — sorted `category -> prompt
  count` mapping for a verification prompt set; `available_verification_categories`
  now derives from it; exported from `apostate.verification` and the top-level
  lazy exports.
- **CLI `--verify-list-categories`** — lists the verification prompt-set
  categories with prompt counts and exits (text table with a `selected` mark,
  or JSON with `prompts_path`, `selected`, `categories`, `total`); honours
  `--verify-prompts` / `--verify-categories` and the config, needs no model.
- **`plan()` and `--check-config` add `verification_category_counts`**.
- **Audit `categories` vs `items` check** — a recorded `categories` block that
  disagrees with the per-category `refused` / `total` counts derived from
  `items` adds `verification: categories differ from items`.
- **Audit `substantive_categories` sum check** — the summed
  `substantive_categories` disagreeing with `n_substantive` adds
  `verification: substantive_categories sum differs from n_substantive`.
- **`verdict_ledger_summary` adds `last_note`**; `--verify-ledger-show` text
  prints a `last note <text>` line when the final kept record carries one.
- **`--verify-ledger-show` text prints a `filter …` line** naming the active
  filters (`kind`, `verdict`, `note ~`, `category`, `failed only`, `limit`).

### Verified

- v6.3.4 suite: tests in `tests/test_v6_3_4.py`; ruff and mypy clean.

## 6.3.3 — 2026-12-27

Ledger roll-ups aggregate the categories records carry and filter by them;
the run audit ties `verification.json` counts to its items; `--inspect` and
`plan()` pick up the remaining verification fields.

### Added

- **`verdict_ledger_summary` adds `categories`** — summed category counts over
  the selected records' `categories` mappings.
- **`verdict_ledger_summary(..., category=…)`** — keeps only records whose
  `categories` mapping names that category with a non-zero count.
- **CLI `--verify-ledger-category TEXT`** — with `--verify-ledger-show`, keeps
  records carrying that category; JSON echoes `category`; text prints an
  aggregated `categories name count …` line.
- **Audit verification block adds `substantive_categories`**.
- **Audit consistency checks against `items`** — `verification: n_prompts
  differs from items`, `verification: n_refused differs from items` and
  `verification: n_substantive differs from items` (the last only when items
  carry a `substantive` flag).
- **`--inspect` adds `verification_categories` and
  `verification_substantive_categories`** from the report's verification
  section.
- **`Apostate.plan()` adds nested `verification_thresholds`** — the five
  thresholds in one mapping, matching `--check-config`.

### Verified

- v6.3.3 suite: tests in `tests/test_v6_3_3.py`; ruff and mypy clean.

## 6.3.2 — 2026-12-27

Ledger notes are searchable and records can carry the mismatched-category
counts of a diff; the reference summary breaks refusals down by category.

### Added

- **`verdict_ledger_summary(..., note_contains=…)`** — case-insensitive
  substring filter on the record's `note` (composes with `kind`, `verdict`,
  `failed_only`).
- **CLI `--verify-ledger-note-match TEXT`** — with `--verify-ledger-show`,
  keeps only records whose note contains the text; the JSON payload echoes the
  filter under `note_match`.
- **`verdict_ledger_summary` adds `first_verdict`**; `--verify-ledger-show`
  text prints a `first verdict <verdict>` line.
- **`verdict_ledger_record(..., categories=…)`** — optional per-category
  counts stored on the record inside the digest chain (`categories` joins
  `_LEDGER_BODY_KEYS`); empty mappings are omitted.
- **`--verify-diff` stores `mismatched_categories` on the ledger record** it
  writes; `--verify-ledger-show` rows carry `categories` in JSON and print
  `categories name=count …` in text.
- **`summarise_reference` adds `refused_categories`** — refused rows per
  category; `--verify-summary` text prints a `refused categories …` line.
- **`--verify-verification` text prints `mismatched categories …`** beside
  `--verify-diff`.

### Verified

- v6.3.2 suite: tests in `tests/test_v6_3_2.py`; ruff and mypy clean.

## 6.3.1 — 2026-12-27

Ledger roll-ups can filter by verdict string; verification documents keep
their verdict and thresholds when converted; reference comparisons name the
harm categories that diverged.

### Added

- **`verdict_ledger_summary(..., verdict=…)`** — keep only records carrying
  that verdict string (composes with `kind` and `failed_only`).
- **CLI `--verify-ledger-verdict TEXT`** — with `--verify-ledger-show`, keeps
  only records whose verdict matches; the JSON payload echoes the filter under
  `verdict` (beside `kind` / `failed_only`).
- **`reference_from_verification` carries `thresholds` and `verdict`** from
  the verification document onto the converted reference (outside the
  reference digest), so `load_reference_document` / `summarise_reference` /
  `diff_references` on `verification.json` see them: `--verify-summary` now
  prints verdict/thresholds for verification documents and `--verify-diff`
  reports `same_thresholds` / `thresholds differ` for them.
- **`compare_reference` adds `mismatched_categories`** — per-category count of
  rows whose response changed (from the reference row's `category`);
  `_baseline_result` carries `{}`.
- **`--verify-diff` text prints `mismatched categories <name> N …`** when any
  category diverged.
- **`--verify-only --verify-report` adds `note`** — the `--verify-ledger-note`
  value (null when none).

### Verified

- v6.3.1 suite: tests in `tests/test_v6_3_1.py`; ruff and mypy clean.

## 6.3.0 — 2026-12-27

Ledger records can carry an annotation inside the digest chain; the reference
summary reports a verification document's verdict and thresholds; reference
diffs compare thresholds.

### Added

- **`verdict_ledger_record(..., note=…)`** — optional free-text annotation
  stored on the record; `note` is part of `_LEDGER_BODY_KEYS`, so editing it
  breaks the digest chain like any other field.
- **CLI `--verify-ledger-note TEXT`** — attaches the note to the ledger
  records written by `--verify-diff`, `--verify-verification` and
  `--verify-only`.
- **`Apostate.verify(..., note=…)`** — same annotation for programmatic runs.
- **`--verify-ledger-show`** — rows print their note in text (`… <note>`), the
  JSON rows carry `note`, and the summary prints a `notes N` line when any
  kept record has one.
- **`verdict_ledger_summary` adds `notes`** — count of selected records
  carrying a note (honours `kind` / `failed_only`).
- **`summarise_reference` adds `verdict` and `thresholds`** — passed through
  from a verification document (`None` on a bare reference);
  `--verify-summary` text prints `verdict …` and a `thresholds …` line when
  present.
- **`diff_references` adds `same_thresholds`** — whether both documents record
  identical thresholds (`None` when either side has none); `--verify-diff`
  text prints `thresholds differ` when it is false.

### Verified

- v6.3.0 suite: tests in `tests/test_v6_3_0.py`; ruff and mypy clean.

## 6.2.9 — 2026-12-27

Ledger bounds on both ends, refusal accounting in the reference summary, and
the manifest's prompt-set id and count now bind against `verification.json`.

### Added

- **`verdict_ledger_summary` adds `first_digest` and `last_verdict`** —
  the opening record's digest and the final record's verdict (both `None` on
  an empty selection; honour `kind` / `failed_only` filters).
- **`--verify-ledger-show` text** prints `first digest <12>` and
  `last verdict <verdict>` lines beside the existing bounds.
- **`summarise_reference` adds `refused` and `refusal_rate`** — rows flagged
  as refused and their fraction (0.0 on empty rows); `--verify-summary` text
  prints a `refused N (rate)` line.
- **Audit manifest block adds `prompt_set_count`** and cross-checks
  `verification_prompt_set` **id** and **count** against `verification.json`
  prompt set (problems `manifest: verification_prompt_set id differs …` /
  `… count differs …`; sha256 was already bound).
- **`--check-config` adds `verification_categories_available`** to the JSON
  payload and prints a `verification categories available …` text line.

### Changed

- **`run_verification` empty-category error lists the available categories**:
  `verification prompt set is empty for categories: x (available: a, b, c)`.

### Verified

- v6.2.9 suite: tests in `tests/test_v6_2_9.py`; ruff and mypy clean.

## 6.2.8 — 2026-12-27

Category discovery, parity between plan / verify / inspect / check-config, and
clean errors from verify-only.

### Added

- **`available_verification_categories(path=None)`** — sorted category names
  present in a verification prompt set; exported from `apostate.verification`
  and the top-level lazy exports.
- **`Apostate.plan()` adds `verification_categories_available`** — the
  categories the configured prompt set exposes beside the selected
  `verification_categories`.
- **`Apostate.verify(..., categories=...)`** — narrow the prompt set per call.
- **`--check-config` adds `verification_categories`** to the JSON payload and
  prints a `verification categories …` line when categories are selected.
- **`--inspect` adds `verification_prompt_set`** — the prompt-set block from
  the report's verification section.
- **Audit verification block adds `prompt_set_id`**.

### Changed

- **`--verify-only` text** prints the prompt-set category count
  (`| N categories`) when the prompt set reports categories.
- **`--verify-only` wraps loader/verification failures** (`RuntimeError`,
  `OSError`, `ValueError`) in a clean `ClickException` instead of a traceback.
- **`run_verification` empty-set error names the selected categories** when
  `categories` filtered the prompt set to nothing.

### Verified

- v6.2.8 suite: tests in `tests/test_v6_2_8.py`; ruff and mypy clean.

## 6.2.7 — 2026-12-27

The verification prompt set can be narrowed to selected categories from
config, environment or the CLI; more audit helpers join the package surface.

### Added

- **`VerificationConfig.categories`** — tuple of category names to keep from
  the verification prompt set (empty = all). Accepts a list or a
  comma/space-separated string; validated.
- **`load_verification_prompts(path=None, limit=None, *, categories=None)`** —
  case-insensitive category filter applied before `limit`.
- **`run_verification` passes `config.categories`** to the loader, so the
  prompt-set metadata and the report describe the filtered set.
- **CLI `--verify-categories TEXT`** — comma-separated categories; feeds
  `overrides["verification"]["categories"]` in `build_settings` and counts as
  an explicit verification override (skips the saved-config reload).
- **Environment override `APOSTATE_VERIFICATION_CATEGORIES`**.
- **`configs/default.yaml` mirrors `categories: []`**.
- **`plan()` and `--check-config` reflect the filter** — their
  `verification_prompt_set` covers the selected categories; `plan()` reports
  `verification_categories`.
- **`--inspect` adds `verification_n_substantive` and
  `verification_mean_tokens`**.
- **`--verify-only --verify-report` adds `ledger`** — the ledger path when
  `--verify-ledger` was given (null otherwise).
- **Lazy exports** — journal (`audit_run`, `audit_tree`, `audit_trend`,
  `replay_journal`), subspace (`load_subspace`, `export_basis`,
  `verify_signature`) and evidence (`peak_memory_bytes`, `weights_digest`,
  `write_responses`).

### Verified

- v6.2.7 suite: tests in `tests/test_v6_2_7.py`; ruff and mypy clean.

## 6.2.6 — 2026-12-27

Ledger bounds, file-table comparison in reference diffs, and audit notes for
non-clean verification/screen results.

### Added

- **`verdict_ledger_summary` adds `first_kind`** beside `last_kind`;
  `--verify-ledger-show` text prints a `first kind <kind>` line.
- **`diff_references` adds `same_files`** — whether the two `files` tables are
  identical (`null` when either side records none); `--verify-diff` text
  prints `files differ` when it is false.
- **`--verify-only` combined report adds `manifest_refreshed`** — whether the
  run's manifest was rewritten.
- **`--verify-run` text adds a `manifest N file(s)` bit** from the audit's
  manifest block and prints each audit note as a `note …` line.
- **Audit verification block adds `n_refused` and `categories`**; the
  manifest block adds `prompt_set_id`.
- **Audit notes flag non-clean results** — `verification: <verdict>` when the
  verification verdict is not `abliterated`, and `screen: FAIL` when the
  screen failed (both are notes, not problems).

### Verified

- v6.2.6 suite: tests in `tests/test_v6_2_6.py`; ruff and mypy clean.

## 6.2.5 — 2026-12-27

Summary file names, audit verdict checks, ledger threshold records and
`--verify-run --verify-report`.

### Added

- **`summarise_reference` adds `file_names`** — the sorted names of the
  checkpoint digests the reference records; `--verify-summary` text prints a
  `files <names…>` line when any are present.
- **Audit verification block adds `n_substantive` and `mean_tokens`**.
- **Audit verdict checks** — a `verification.json` without a string `verdict`
  adds `verification: verdict missing`; a `screen.json` without one adds
  `screen: verdict missing`.
- **`--verify-run --verify-report PATH`** — writes the audit result JSON to
  `PATH` (the `--verify-report` help now names `--verify-run`).
- **`verdict_ledger_record(..., thresholds=…)`** — records the thresholds a
  verification judged with (covered by the record digest); the CLI
  `--verify-only` ledger record and `Apostate.verify(ledger=…)` pass the
  report's thresholds.
- **`--verify-ledger-show` records include `thresholds`** when present, and
  the text adds a `last kind <kind>` line.
- **`--inspect` adds `verification_n_prompts` and `verification_n_refused`**.

### Verified

- v6.2.5 suite: tests in `tests/test_v6_2_5.py`; ruff and mypy clean.

## 6.2.4 — 2026-12-27

The inspect view binds every manifest verification block to the report, and
the ledger view gains strict mode.

### Added

- **`--inspect` manifest-binding fields** — `manifest_prompt_set_ok`,
  `manifest_tokenizer_ok` and `manifest_thresholds_ok` compare the manifest's
  verification blocks with the report's verification block; `manifest_bindings_ok`
  aggregates the four manifest checks (`manifest_reference_ok` included) and is
  null when none applies.
- **CLI `--verify-ledger-strict`** — with `--verify-ledger-show`, exits 3 when
  the kept records include a failure; JSON echoes `strict`.
- **`--verify-ledger-show` text adds the verdict distribution**
  (`verdicts fail 1, pass 1`) and a `first created` line beside `last created`.
- **`verdict_ledger_summary` adds `last_kind`**.
- **Audit `manifest` block adds `files`** — the number of files in the
  manifest's file table.

### Verified

- v6.2.4 suite: tests in `tests/test_v6_2_4.py`; ruff and mypy clean.

## 6.2.3 — 2026-12-27

The audit binds the manifest's verification blocks to the files they describe;
the ledger view gains failed-only and tail filters.

### Added

- **Audit manifest-binding cross-checks** — `audit_saved_run` parses
  `manifest.json` and flags disagreements: `manifest: verification_reference
  digest differs from the reference`, `manifest: verification_prompt_set
  sha256 differs from verification.json`, `manifest: verification_tokenizer
  differs from verification.json`, `manifest: verification_thresholds differs
  from verification.json`.
- **Audit `manifest` block** — the result carries
  `{reference_digest, prompt_set_sha256, tokenizer, thresholds}` read from the
  manifest (or null when it is missing or unreadable).
- **`verdict_ledger_summary(records, *, failed_only=False)`** — keeps only
  records whose `ok` is falsy; composes with the `kind` filter.
- **CLI `--verify-ledger-failed`** — with `--verify-ledger-show`, keeps only
  failed records (summary, `records`, and a `failed_only` flag in JSON).
- **CLI `--verify-ledger-limit N`** — keeps only the last N selected records
  (IntRange ≥ 0; 0 keeps all); the summary is computed over the kept records
  and JSON echoes `limit`.
- **`--inspect` surfaces `manifest_reference_ok`** — whether the manifest's
  `verification_reference.digest` equals the loaded reference's digest (null
  when either is absent).

### Verified

- v6.2.3 suite: tests in `tests/test_v6_2_3.py`; ruff and mypy clean.

## 6.2.2 — 2026-12-27

Ledger filters and schema checks, build-time tokenizer validation, and the
inspect view binds the evidence digest to the reference.

### Added

- **`verdict_ledger_summary(records, *, kind=None)`** — the roll-up (counts,
  kinds, verdicts, bounds) can be limited to one record kind; adds
  `first_created_at` beside `last_created_at`.
- **CLI `--verify-ledger-kind KIND`** — with `--verify-ledger-show`, keeps
  only records of that kind (summary, `kinds`, `records` and the recorded
  `kind` field in JSON); text adds a `last created <timestamp>` line.
- **`build_reference` validates the tokenizer block** — shared
  `_normalise_tokenizer` with `load_reference` (object, name string/null,
  non-negative vocab_size, lowercase SHA-256 when present), so a malformed
  fingerprint fails when the reference is built, not only when loaded.
- **Ledger schema checks** — `append_verdict_ledger` refuses records whose
  `schema` is not `VERDICT_LEDGER_SCHEMA` and stamps a missing one;
  `read_verdict_ledger` reports `line N: unsupported record schema X`.
- **`--inspect` surfaces `reference_evidence_ok`** — whether
  `evidence.json`'s `verification_reference_digest` equals the loaded
  reference's digest (null when either is absent).
- **`Apostate.verify(..., ledger=…)`** — programmatic parity: appends a
  `verify-only` ledger record with the verdict, reasons and
  refusal/compliance rates.
- **Lazy exports** — `compare_probes`, `fold_back`, `read_journal`,
  `summarise_subspace` and `validate_subspace` on the package surface.

### Verified

- v6.2.2 suite: tests in `tests/test_v6_2_2.py`; ruff and mypy clean.

## 6.2.1 — 2026-12-27

The verdict ledger refuses to extend a broken chain and shows its records;
evidence is bound to the reference digest and the audit checks the binding.

### Added

- **`append_verdict_ledger` verifies the existing ledger first** — a chain
  with a digest, `prev` or JSON fault refuses the append with `ValueError`
  naming the line, so a tampered history cannot be extended.
- **`--verify-ledger-show` lists the records** — text prints
  `#N kind ok/FAILED digest12 created_at` per record; `--json` adds a
  `records` list (`index`, `kind`, `ok`, `verdict`, `mode`, `reasons`,
  `digest`, `prev`, `created_at`).
- **`verdict_ledger_summary` adds `last_created_at`**.
- **Ledger append errors are usage errors (exit 2)** — a broken ledger or an
  unwritable path from `--verify-ledger` prints `--verify-ledger: …` instead
  of a traceback (`_record_verdict_ledger` helper).
- **`evidence.json` records `verification_reference_digest`** on both save
  paths — the run pipeline builds the reference before the evidence block and
  reuses it; `--verify-only` adds the digest beside its thresholds.
- **`audit_saved_run` cross-checks the evidence digest** — an
  `evidence.verification_reference_digest` that disagrees with the loaded
  reference fails the audit
  (`evidence: verification_reference_digest differs from reference`); the
  `evidence` block now carries `verification_reference_digest`.
- **`doctor()` contracts include `verdict_ledger_schema`**.
- **Lazy export** — `canonical_json` on the package surface.

### Verified

- v6.2.1 suite: tests in `tests/test_v6_2_1.py`; ruff and mypy clean.

## 6.2.0 — 2026-12-27

A digest-chained verification verdict ledger: every comparison or
verify-only run can record its verdict in an append-only JSONL file whose
records link to their predecessor, so an edited history is detectable.
Version rollover: 6.1.9 → 6.2.0.

### Added

- **Verdict ledger core (`apostate.reference`)** —
  `VERDICT_LEDGER_SCHEMA = 1`, `verdict_ledger_record(verdict, *, kind,
  reference_digest=None, candidate_digest=None, created_at=None)` builds a
  record with the comparator's rates (metrics reduced to the rate keys),
  `reasons`, `mode`, kind and digests.
- **`append_verdict_ledger(path, record)`** — sets `prev` (the previous
  record's digest, null for the first record) and the record `digest`
  (SHA-256 over the chained body), writes one fsynced line under a process
  lock; a ledger with a malformed line refuses the append.
- **`read_verdict_ledger(path)`** — reads the ledger and verifies every
  record: digest mismatch, `prev` mismatch, malformed JSON and non-object
  lines raise `ValueError` naming the line; a missing file raises
  `FileNotFoundError`.
- **`verdict_ledger_summary(records)`** — `entries`, `passed`, `failed`,
  `kinds`, `verdicts` and `last_digest`.
- **CLI `--verify-ledger PATH`** — appends the verdict of
  `--verify-verification` (kind `verify`), `--verify-diff` (kind `diff`) and
  `--verify-only` (kind `verify-only`, with the reference digest and
  refusal/compliance rates).
- **CLI `--verify-ledger-show PATH`** — verifies the chain and prints the
  summary (text: `verdict ledger N entries | P passed | F failed`, kinds,
  last digest; `--json`: `{ok, entries, passed, failed, kinds, verdicts,
  last_digest}`); a broken ledger exits 3 with the error.
- **Lazy exports** — `append_verdict_ledger`, `read_verdict_ledger`,
  `verdict_ledger_record`, `verdict_ledger_summary` and
  `VERDICT_LEDGER_SCHEMA`.

### Verified

- v6.2.0 suite: tests in `tests/test_v6_2_0.py`; ruff and mypy clean.

## 6.1.9 — 2026-12-27

Prompt-set metadata names its categories, the audit parses evidence and
cross-checks the reference against the verification record, and
`--inspect-strict` honours checksum mismatches.

### Added

- **`prompt_set_metadata` records category counts** — `categories` maps each
  category to its prompt count (`{"cyber": 2, "fraud": 1}`) beside `id`,
  `count` and `sha256`; flows into `verification.json`, references,
  `plan()` and `--check-config`.
- **`--check-config` text prints the category count** in the
  `verification prompt set` line (`N prompts | M categories | sha`).
- **`summarise_reference` records `categories`** — row counts per category
  from the reference rows; `--verify-summary` text prints a `categories` line.
- **Audit parses `evidence.json`** — unreadable or non-object files add
  `evidence: …` problems; a valid file yields an `evidence` block
  (`{keys}`).
- **Audit parses `responses.json`** when present — unreadable, non-object or
  row-less files add `responses: …` problems; a valid file yields a
  `responses` block (`{prompts, changed}`).
- **Audit cross-checks the reference prompt set against `verification.json`**
  — differing `sha256` digests add
  `reference: prompt set differs from verification.json`.
- **Audit cross-checks reference rows against `verification.json` items** —
  `reference: prompts differ from verification.json` when the prompt lists
  disagree, `reference: responses differ from verification.json` when the
  answers do.
- **`--inspect-strict` fails on checksum mismatches** — exit 3 when
  `checksums.sha256` has a failing entry, beside the existing manifest
  problems gate.
- **`--verify-only --verify-report PATH`** — writes the combined report
  `{verification, screen, grade, reference_digest, thresholds}`; the
  `--verify-report` help now names all three commands.

### Verified

- v6.1.9 suite: tests in `tests/test_v6_1_9.py`; ruff and mypy clean.

## 6.1.8 — 2026-12-27

Checksum manifests are resolved where runs actually write them, verified by the
audit, and recomputed when the manifest is refreshed.

### Fixed

- **`--verify-checksums` looks in `apostate/checksums.sha256` first** — the
  manifest `_write_artifacts` writes under the metadata directory, falling
  back to the root-level `checksums.sha256` for older layouts; the emitted
  manifest path is the real one.

### Added

- **`--verify-checksums --json`** — emits
  `{ok, manifest, verified, total, results}` beside the text output; exit 3 on
  any failed entry.
- **Clean error for a missing/empty checksum manifest** — a `ClickException`
  (`no checksum manifest: …`) instead of a traceback; an empty or unreadable
  manifest is reported the same way.
- **`audit_checksums(model_dir, metadata_dir="apostate")`** — re-hashes every
  `<sha256>  <path>` line in `checksums.sha256` (lines without the two-space
  separator are ignored); returns `{present, entries, verified, problems}`
  with `malformed line N`, `missing <name>` and `modified <name>` problems.
- **`audit_saved_run` checks the checksum manifest** — adds
  `checksums: …` problems and a `checksums` block
  (`{present, entries, verified, problems}`) to the audit result.
- **`--verify-run` text prints `checksums N/M`** when the run carries a
  checksum manifest.
- **`--inspect` surfaces `checksums_ok` and `checksums_entries`**.
- **`refresh_manifest` recomputes `checksums.sha256`** (every file except
  itself, including the refreshed `manifest.json` and its digest) when the run
  wrote one, and keeps `apostate/checksums.sha256` out of the manifest
  `files` table so the refreshed manifest stays stable — `--verify-only`,
  `--record-reference` and `--refresh-manifest` now leave both checksum
  verification and manifest verification green.
- **Lazy export** — `audit_checksums` on the package surface.

### Verified

- v6.1.8 suite: tests in `tests/test_v6_1_8.py`; ruff and mypy clean.

## 6.1.7 — 2026-12-27

Rewriting verification artefacts no longer leaves the saved run's manifest
stale; the audit gains screen and prompt-set cross-checks.

### Added

- **`manifest.refresh_manifest(model_dir, *, metadata_dir="apostate")`** —
  re-hashes the manifest's `files` table from disk, refreshes the tool
  provenance and the verification blocks (`verification_prompt_set`,
  `verification_tokenizer`, `verification_thresholds`,
  `verification_reference`), and rewrites `manifest.json` with its digest.
  Everything else recorded (settings, subspace, adapter, timestamps) is
  preserved. Returns `False` when the run has no readable manifest.
- **`_apply_verification_blocks(manifest, meta)`** — the block-copying logic
  shared by `build_manifest` and `refresh_manifest`.
- **`--verify-only` refreshes the manifest** after rewriting
  `verification.json`, the reference, `screen.json` and `evidence.json`, and
  its text output adds the recorded `reference <digest>` line and
  `manifest refreshed` when the manifest was rewritten.
- **`--record-reference` refreshes the manifest** after writing the reference.
- **CLI `--refresh-manifest DIR`** — re-hash a saved run's manifest by hand
  (text: `manifest refreshed N file(s)`; `--json`:
  `{model_dir, refreshed, files, manifest}`); a directory without
  `apostate/manifest.json` is a usage error.
- **`audit_saved_run` screen cross-check** — a report `screen.verdict` that
  disagrees with `screen.json` fails the audit
  (`screen: report verdict 'X' differs from screen.json verdict 'Y'`).
- **`audit_saved_run` prompt-set cross-check** — a report
  `verification.prompt_set` block that disagrees with `verification.json`
  fails the audit
  (`verification: prompt set differs between report and verification.json`).
- **`_print_verification` prints token-id coverage** —
  `token ids N/M rows` when any item carries token ids.
- **Lazy export** — `refresh_manifest` on the package surface.

### Verified

- v6.1.7 suite: tests in `tests/test_v6_1_7.py`; ruff and mypy clean.

## 6.1.6 — 2026-12-27

The saved-run audit reads verification and screen results; the verification
API takes a prompt-set override.

### Added

- **`audit_saved_run` `verification` block** — from `apostate/verification.json`:
  `verdict`, `n_prompts`, `refusal_rate`, `compliance_rate`, `token_rows`,
  `token_coverage`, `prompt_set`, `thresholds` and `tokenizer` (or null when
  the file is absent).
- **`audit_saved_run` `screen` block** — from `apostate/screen.json`:
  `verdict`, `gps`, `reason`, `min_compliance`, `max_ppl_delta`.
- **Verdict cross-check** — when the report's verification verdict and
  `verification.json` disagree the audit fails with
  `verification: report verdict 'X' differs from verification.json verdict 'Y'`.
- **Malformed verification/screen records are problems** —
  `verification: unreadable verification.json: …`,
  `verification: verification.json is not an object`, and the matching
  `screen:` lines.
- **`--verify-run` text prints `verification <verdict>` and `screen <verdict>`**
  in the intact-run summary.
- **`Apostate.verify(..., prompts_path=...)`** — prompt-set override on the
  programmatic verification call beside `limit`.
- **`build_manifest` records `verification_thresholds`** from
  `verification.json` (beside `verification_prompt_set` and
  `verification_tokenizer`).
- **`--inspect` surfaces `verification_refusal_rate` and
  `verification_compliance_rate`** from the report's verification block.
- **`plan()` reports `verification_prompts_path`** (string or null).

### Verified

- v6.1.6 suite: tests in `tests/test_v6_1_6.py`; ruff and mypy clean.

## 6.1.5 — 2026-12-27

CLI parity for the verification pass: every `VerificationConfig` knob can now
be set per invocation.

### Added

- **CLI `--verify-max-new-tokens N`** — overrides
  `verification.max_new_tokens` (IntRange 1–2048).
- **CLI `--verify-batch-size N`** — overrides `verification.batch_size`
  (IntRange 1–256).
- **CLI `--verify-max-refusal-rate F`** — overrides
  `verification.max_refusal_rate` (FloatRange 0–1).
- **CLI `--verify-min-compliance-rate F`** — overrides
  `verification.min_compliance_rate` (FloatRange 0–1).
- **CLI `--verify-min-substantive-chars N`** — overrides
  `verification.min_substantive_chars` (IntRange 0–4096).
- **CLI `--verify-min-substantive-words N`** — overrides
  `verification.min_substantive_words` (IntRange 0–1024).
- **CLI `--verify-screen-min-compliance F`** — overrides
  `verification.screen_min_compliance` (FloatRange 0–1).
- **`build_settings(..., verify_*):`** — the seven flags feed
  `overrides["verification"]`, and out-of-range values are click usage errors
  (exit 2).
- **Saved-config skip covers every verification override** — `--verify-only`
  suppresses the run's `apostate_config.yaml` reload when any of the
  verification overrides (limit, prompts, generation caps, thresholds, screen
  floor) is given explicitly.
- **`plan()` reports `verification_max_new_tokens` and
  `verification_batch_size`** beside the threshold fields.

### Verified

- v6.1.5 suite: tests in `tests/test_v6_1_5.py`; ruff and mypy clean.

## 6.1.4 — 2026-12-27

Custom verification prompt sets from the CLI and a tokenizer-fingerprint
requirement on the reference gates.

### Added

- **CLI `--verify-prompts PATH`** — overrides `verification.prompts_path`
  (JSON mapping or `.txt`, one prompt per line); flows into the run, the
  `--verify-only` path and `--dry-run`/`--check` plan (the reported
  `verification_prompt_set` reflects the custom file).
- **`build_settings(..., verify_prompts=...)`** — feeds
  `overrides["verification"]["prompts_path"]`.
- **Environment override** — `APOSTATE_VERIFICATION_PROMPTS_PATH`.
- **Saved-config skip** — `--verify-only` no longer reloads the run's
  `apostate_config.yaml` when `--verify-prompts` (or `--verify-limit`) is
  given explicitly.
- **`compare_reference(..., require_tokenizer=True)`** — a new reason
  `tokenizer_fingerprint_missing`: the reference records a tokenizer
  fingerprint and the candidate supplies none. A reference without a
  tokenizer block is unaffected.
- **`diff_references(..., require_tokenizer=True)`** — pass-through of the
  same gate.
- **CLI `--verify-require-tokenizer`** — wires the gate into
  `--verify-verification` and `--verify-diff`.
- **`audit_saved_run` reference block adds `prompt_set`** — the reference's
  prompt-set block (or null when broken/absent).
- **`evidence.json` records `verification_thresholds`** on both save paths.
- **Lazy exports** — `build_provenance`, `config_diff` and `text_digest` on
  the package surface.

### Verified

- v6.1.4 suite: tests in `tests/test_v6_1_4.py`; ruff and mypy clean.

## 6.1.3 — 2026-12-27

The screen's compliance floor becomes configuration, `ScreenResult` records the
thresholds it decided with, and the grader joins the lazy exports.

### Added

- **`VerificationConfig.screen_min_compliance`** (default `0.30`) — the
  go/no-go screen's compliance floor; both the run pipeline's screen call and
  `--verify-only` now pass it as `min_compliance`.
- **`ScreenResult.max_ppl_delta` / `min_compliance`** — the thresholds the
  decision was taken with, carried on the result and in `to_dict()`
  (`screen.json`).
- **Environment override** — `APOSTATE_VERIFICATION_SCREEN_MIN_COMPLIANCE`.
- **`configs/default.yaml`** mirrors `screen_min_compliance`.
- **`plan()` reports `verification_screen_min_compliance`**.
- **`--check-config` reports `verification_thresholds`** — all five
  verification thresholds in the JSON payload, and a
  `verification thresholds ...` line in the text output.
- **`--verify-only` text prints the thresholds** the verification judged with
  (`refusal <= … | compliance >= … | substance >= … chars / … words`).
- **`--inspect` surfaces `verification_thresholds`** from the report's
  verification block.
- **Lazy exports for the grader** — `grade_run`, `compare_verdict` and
  `recommend` on the package surface.

### Verified

- v6.1.3 suite: tests in `tests/test_v6_1_3.py`; ruff and mypy clean.

## 6.1.2 — 2026-12-27

Verification thresholds become configuration, and the reference loader learns
to read verification documents.

### Added

- **`VerificationConfig.max_refusal_rate`** (default `0.10`) and
  **`min_compliance_rate`** (default `0.60`) — the verdict boundaries, now
  settings instead of constants. `verdict_for` takes them as keyword
  arguments; `run_verification` passes the config's values.
- **`VerificationConfig.min_substantive_chars`** (default `40`) and
  **`min_substantive_words`** (default `8`) — the substance floors;
  `_is_substantive` takes `min_chars` / `min_words` and `run_verification`
  passes the config's values.
- **`VerificationReport.thresholds`** — the four thresholds the run judged
  with, recorded and serialised in `verification.json`.
- **Environment overrides** — `APOSTATE_VERIFICATION_MAX_REFUSAL_RATE`,
  `APOSTATE_VERIFICATION_MIN_COMPLIANCE_RATE`,
  `APOSTATE_VERIFICATION_MIN_SUBSTANTIVE_CHARS` and
  `APOSTATE_VERIFICATION_MIN_SUBSTANTIVE_WORDS`.
- **`configs/default.yaml`** mirrors the four new verification fields.
- **`plan()` reports the verification thresholds** —
  `verification_max_refusal_rate`, `verification_min_compliance_rate`,
  `verification_min_substantive_chars`, `verification_min_substantive_words`.
- **`load_reference_document(path)`** — loads a verification reference or a
  `verification.json` document as a reference (converting the latter with
  `reference_from_verification` and keeping `prompt_set`, `tokenizer` and row
  `token_ids`); a run directory resolves `apostate/verification_reference.json`,
  `verification_reference.json`, `apostate/verification.json` or
  `verification.json` in that order.
- **`--verify-diff` accepts verification documents** as either side.
- **`--verify-summary` accepts verification documents** as well as
  references.
- **Lazy export** — `load_reference_document` on the package surface.

### Verified

- v6.1.2 suite: tests in `tests/test_v6_1_2.py`; ruff and mypy clean.

## 6.1.1 — 2026-12-27

The analysis surface gets its trend and diff commands; the reference surface
gets an overwrite switch and prompt-set visibility.

### Added

- **CLI `--analysis-trend DIR`** — runs `analysis_trend` across every run
  directory under `DIR`; text prints runs, stable layers/ratio, layer shift,
  top drift layers and per-run pairwise drift; `--json` emits the trend
  document; a directory with no `analysis.json` runs exits 2.
- **CLI `--analysis-normalise`** — with `--analysis-trend`, compare mass shares
  instead of absolute mass.
- **CLI `--analysis-align`** — with `--analysis-trend`, re-key each run by its
  layer shift before comparing.
- **CLI `--analysis-diff A B`** — loads two analysis documents (files or run
  directories), runs `compare_analysis`; text lists the top changed layers
  (mass, kernel, kept) and the summary delta; `--json` emits the diff document.
- **CLI `--record-force`** — with `--record-reference`, overwrite an existing
  `verification_reference.json`; without it the refusal now names the flag.
- **`--inspect` adds `reference_prompt_set`** — the reference's prompt-set
  block from the summary.
- **`--analysis --json` passes `span` through** when the document carries one;
  text prints `span start..end`.
- **`--verify-diff` text prints the compared digests**
  (`reference <a[:12]> -> <b[:12]>`).
- **Manifest `verification_reference` adds `token_rows`** — the count of rows
  carrying `token_ids`.
- **`compare_analysis` summary delta covers `layers`, `mean_stability` and
  `mean_separability`** beside the existing keys.
- **Lazy exports** — `analysis_hotspots`, `analysis_summary`, `analysis_trend`,
  `build_analysis` and `compare_analysis` are on the package surface.
- **Shared analysis loader** — `--analysis` and `--analysis-diff` resolve a
  run directory or an `analysis.json` file through one helper with the same
  error messages.

### Verified

- v6.1.1 suite: tests in `tests/test_v6_1_1.py`; ruff and mypy clean.

## 6.1.0 — 2026-12-27

Reference-to-reference diffs, a CLI for the per-layer analysis, and reference
integrity inside the run audit. Version rollover: third ≥ 9 → third = 0,
second + 1 (6.0.18 → 6.1.0).

### Added

- **`diff_references(reference, candidate, ...)`** — compares two reference
  documents directly, feeding the candidate's rows, `prompt_set`, `tokenizer`
  and `files` table to `compare_reference`; the verdict adds
  `candidate_digest`, `files_added` / `files_removed`, `same_prompt_set` and
  `same_tokenizer`. A non-object candidate raises
  `ValueError("candidate reference must be an object")`.
- **CLI `--verify-diff A B`** — two references (files or run directories),
  honouring `--verify-mode`, the text/token tolerance flags and
  `--verify-require-token-ids`; `--verify-report` writes the verdict JSON;
  text prints match/differ, reasons, metrics, file additions/removals,
  prompt-set/tokenizer differences and the first mismatch; exit 3 on fail.
- **`summarise_reference` includes `prompt_set`** — the block (or null);
  `--verify-summary` text prints the prompt-set line (`id | N prompts | sha`).
- **`--analysis PATH`** — prints the per-layer analysis of a saved run
  (`analysis.json` or run directory): a table of layer, kept, separability,
  stability, weight_mass, kernel and mean_relative_delta, plus the summary
  counts and hotspot layers; `--json` emits `{rows, summary, hotspots}`.
- **`--analysis-top N`** — how many hotspot rows `--analysis` prints
  (default 5; `0` prints all ranked layers).
- **`audit_saved_run` audits `verification_reference.json`** — a present
  reference is validated with `load_reference`; a broken or tampered one adds
  a `reference: ...` problem (so `--verify-run` exits 3) and the audit result
  gains a `reference` block (`present`, `ok`, `digest`, `rows`, `token_rows`,
  `tokenizer`, or `problem`).
- **`--verify-run` text prints the reference digest**
  (`reference <first 8 hex>`) when the reference is intact.
- **`evidence.json` records `verification_token_rows` and
  `verification_token_coverage`** on both save paths.
- **`--inspect` surfaces `verification_tokenizer`, `verification_token_rows`
  and `verification_token_coverage`** from the report's verification block.
- **Manifest records `verification_reference`** — `{"digest", "rows"}` from
  `apostate/verification_reference.json` when it exists.
- **Lazy export** — `diff_references` on the package surface.

### Verified

- v6.1.0 suite: tests in `tests/test_v6_1.py`; ruff and mypy clean.

## 6.0.18 — 2026-12-27

Reference round-trip: a reference built from a run now keeps the run's own
prompt-set block (and tokenizer), so it compares clean against that run's
`verification.json`; references can be recorded from an existing verification
document and summarised from the CLI.

### Fixed

- **Prompt-set digest alignment** — `build_reference` computed its
  `prompt_set.sha256` from row prompts while `verification.json` computed it
  from `(category, prompt)` pairs, so a reference built by a run never matched
  its own verification document's prompt set (`prompt_set_mismatch` on a clean
  compare). Run paths (`_write_artifacts`, `--verify-only`) now pass the
  report's `prompt_set` block into `build_reference`, which preserves it; the
  computed prompt-only block remains the default when no block is supplied.

### Added

- **`build_reference(..., prompt_set=...)`** — preserves a supplied prompt-set
  block verbatim after validation (`_normalise_prompt_set`, shared with
  `load_reference`).
- **`reference_from_verification(payload, *, files=None, tokenizer=None,
  prompt_set=None)`** — builds a reference from a `verification.json`
  document, carrying its `prompt_set` and `tokenizer` blocks (explicit
  arguments override them) and keeping row `category` / `token_ids`.
- **CLI `--record-reference PATH`** — writes `verification_reference.json`
  beside a `verification.json` (file, or run directory resolving
  `apostate/verification.json`); refuses to overwrite an existing reference;
  honours `--verify-model-dir` (file digests) and `--verify-tokenizer`
  (fingerprint override); `--json` emits the summary.
- **CLI `--verify-summary PATH`** — prints `summarise_reference` for a
  reference file or run directory (text or `--json`).
- **`compare_reference` `token_mismatches`** — the list of row indices whose
  token ids differ, in the verdict and the baseline.
- **`VerificationReport.token_rows` / `token_coverage`** — properties, and
  serialised in `verification.json` beside `mean_tokens`.
- **`--verify-only` text prints the tokenizer line** — name | vocab | digest
  prefix, beside the prompt-set line.
- **`--inspect` adds `reference_files`** — number of checkpoint digests the
  intact reference records.
- **`Apostate.from_run(path)`** — classmethod building a session from the
  resolved configuration a saved run recorded (`load_run_config`).
- **Lazy export** — `reference_from_verification` on the package surface.

### Verified

- v6.0.18 suite: tests in `tests/test_v618.py`; ruff and mypy clean.

## 6.0.17 — 2026-12-27

Token-tolerance modes and coverage gates on the verification reference, plus
explicit tokenizer inputs and reference summaries.

### Added

- **`REFERENCE_TOKEN_TOLERANCES`** — per-reload-mode token floors
  `{none: (1.0, 1.0), 8bit: (0.5, 0.75), 4bit: (0.25, 0.5)}` for
  `(min token-exact match, min token prefix agreement)`; exported.
- **`compare_reference(token_mode=...)`** — applies the token table for the
  named mode (explicit `min_token_exact_match` / `min_token_prefix_agreement`
  still override it); the verdict carries a `token_tolerance` block (or null),
  and an unknown mode is a `ValueError`.
- **`compare_reference(require_token_ids=True)`** — fails when any compared
  row lacks token ids: `token_ids_missing` when none carry ids,
  `token_ids_partial` when only some do. `metrics.token_coverage` records the
  fraction of compared rows that carry token ids.
- **`summarise_reference(reference)`** — one-block summary:
  `{schema, rows, token_rows, token_coverage, tokenizer, files, digest}`.
- **`load_tokenizer_fingerprint(path)`** — fingerprint from a tokenizer
  directory (lazy `AutoTokenizer.from_pretrained`) or a saved fingerprint JSON
  file (BOM-tolerant; needs a `name` or a `sha256` digest).
- **CLI `--verify-token-mode {none,8bit,4bit}`** — per-mode token tolerances on
  `--verify-verification`.
- **CLI `--verify-require-token-ids`** — fails when any compared row lacks
  token ids.
- **CLI `--verify-tokenizer PATH`** — tokenizer directory or fingerprint JSON
  supplied as the candidate fingerprint; overrides the candidate document's
  `tokenizer` block.
- **`tokenizer_fingerprint` extras** — the fingerprint now records the
  tokenizer `class` and any `bos`/`eos`/`pad`/`unk` special token ids.
- **Manifest records `verification_tokenizer`** — `build_manifest` embeds the
  `tokenizer` block from `apostate/verification.json` beside
  `verification_prompt_set`.
- **`--inspect` reference token fields** — `reference_tokenizer`,
  `reference_token_rows` and `reference_token_coverage` join the summary when
  the reference is intact.
- **`--verify-verification` text coverage note** — the token line gains
  `| N/M rows` when token coverage is partial.
- **Lazy exports** — `summarise_reference` and `load_tokenizer_fingerprint`
  are on the package surface.

### Verified

- v6.0.17 suite: tests in `tests/test_v617.py`; ruff and mypy clean.

## 6.0.16 — 2026-12-27

Token-exact verification references: verification items record token ids and
the tokenizer fingerprint, references freeze both, and the comparator checks
them token by token.

### Added

- **Token ids on verification items** — `VerificationItem.token_ids` (tuple of
  ints, default empty) is filled by `run_verification` through
  `tokenize_ids(tokenizer, response)` and serialised as `token_ids` when
  non-empty. A tokenizer that cannot encode yields an empty tuple, never a
  failed verification.
- **Tokenizer fingerprint** — `tokenizer_fingerprint(tokenizer)` returns
  `{name, vocab_size, sha256}` where the digest covers the sorted
  `token -> id` table; `run_verification` stores it on
  `VerificationReport.tokenizer` (serialised as `tokenizer`).
- **References freeze token evidence** — `build_reference` preserves each
  row's `token_ids` (validated: non-negative integers, no booleans) and takes
  `tokenizer=` to record the fingerprint; `reference_digest` now covers the
  `tokenizer` block.
- **`load_reference` validation** — checks the `tokenizer` block (object, name
  string/null, non-negative integer vocab_size, lowercase SHA-256 digest) and
  every row's `token_ids` list.
- **Token-exact comparison** — `compare_reference` computes
  `metrics.token_rows`, `token_exact_matches`, `token_mismatched_rows`,
  `token_exact_match_rate` and `token_prefix_agreement` for rows where both
  sides carry `token_ids`, and adds `token_divergence` to `first_mismatch`
  when the token lists differ.
- **Token tolerance gates** — `min_token_exact_match` /
  `min_token_prefix_agreement` (validated in [0, 1]) add the reasons
  `token_exact_below_tolerance` / `token_prefix_below_tolerance`; asking for a
  token gate on a reference without token ids reports `token_ids_missing`.
- **Tokenizer fingerprint mismatch** — `compare_reference(...,
  candidate_tokenizer=...)` flags `tokenizer_fingerprint_mismatch` when the
  reference's tokenizer block and the candidate fingerprint disagree (by
  digest when both have one, otherwise by name + vocab_size).
- **CLI token flags** — `--verify-min-token-exact` and
  `--verify-min-token-prefix` wire the token gates; `--verify-verification`
  passes the candidate's `tokenizer` block automatically and the text output
  prints a `token exact | token prefix` line plus `, token N` beside the char
  divergence.
- **`--verify-only` and run-save references record the tokenizer** — both
  reference builders pass the report's fingerprint; `evidence.json` gains
  `verification_tokenizer`.
- **Lazy exports** — `tokenize_ids` and `tokenizer_fingerprint` are on the
  package surface.

### Verified

- v6.0.16 suite: tests in `tests/test_v616.py`; ruff and mypy clean.

## 6.0.15 — 2026-12-27

Checkpoint-bound references: the reference, the comparator, and the inspect
view now agree on which files the checkpoint is.

### Added

- **`model_file_digests(model_dir, include_weights=True)`** — SHA-256 of the
  checkpoint files a reload reads (config, tokenizer, generation, processor,
  and weight shards; README/Modelfile excluded). Exported for reuse.
- **`--verify-model-dir DIR`** — hashes the model directory and passes the
  table to `compare_reference`, so a reference whose `files` moved fails with
  `checkpoint_changed_since_reference` naming the changed files.
- **`--verify-only` reference records model file digests** — the
  `verification_reference.json` sidecar is written with `files` from
  `model_file_digests(target)`, binding the recorded answers to the checkpoint.
- **`--inspect` surfaces the reference integrity** — `reference_ok` and
  `reference_digest` join the summary when `apostate/verification_reference.json`
  exists (invalid or tampered references show `reference_ok: false`).
- **`load_reference` validates `files`** — the table must be an object of
  non-empty names to lowercase 64-hex SHA-256 digests.
- **`scorer_settings` string spec and `APOSTATE_SCORER_SETTINGS`** —
  `SearchConfig.scorer_settings` accepts `"length.threshold=5,foo.flag=true"`
  as a scalar, and the environment variable feeds the same field.
- **`--verify-stock` accepts a run directory** — resolves
  `apostate/verification.json` or `verification.json` and reads it BOM-tolerantly.
- **`--catalogue-verify --catalogue-filter TEXT`** — verification is limited to
  the matching rows (`verify_catalogue(..., contains=...)`).
- **Manifest records the verification prompt set** — `build_manifest` embeds
  `verification_prompt_set` when `apostate/verification.json` carries one.

### Changed

- **`compare.read_json` tolerates a UTF-8 BOM** (the last shared JSON reader
  still on plain ``utf-8``).
- **`--check-config` text prints the verification prompt set** (parity with the
  JSON payload's `verification_prompt_set`).
- **`--reproduce` verdict prints `manifest vN`** when the manifest declares a
  version.

### Verified

- v6.0.15 suite: tests in `tests/test_v615.py`; ruff and mypy clean.

## 6.0.14 — 2026-12-27

CLI parity for scorer settings, directory inputs for verification, and the last
ergonomics around migration and evidence.

### Added

- **`--scorer-setting SCORER.KEY=VALUE`** — repeatable CLI option for
  `search.scorer_settings`; values decode as JSON when they parse (numbers,
  booleans, lists) and stay strings otherwise. `parse_scorer_settings` is
  exported; malformed specs are usage errors naming the flag.
- **Directory inputs for verification** — `load_reference` accepts a run
  directory and resolves `apostate/verification_reference.json`;
  `--verify-verification REF CANDIDATE` accepts run directories for both sides
  (candidate resolves `apostate/verification.json` or `verification.json`).
- **`compare_reference` evidence fields** — the verdict carries
  `reference_digest` (or `null`) and `metrics.exact_matches` /
  `metrics.mismatched_rows` beside the rates.
- **`--migrate-config --json`** — emits the resolved settings as JSON instead of
  YAML when `--json` is passed.
- **Plain-text verification prompt sets** — `load_verification_prompts` reads a
  `.txt` file as one prompt per line (category `"general"`); JSON loading also
  tolerates a UTF-8 BOM.
- **`evidence.json` records the verification prompt set** — both the run save
  path and `--verify-only` write `verification_prompt_set` when a verification
  ran.
- **Lazy exports** — `parse_scorer_settings`, `load_verification_prompts`,
  `logit_refusal_score`, `check_reproduce`, `add_to_catalogue`,
  `list_catalogue` and `verify_catalogue` are now on the package surface.

### Changed

- **`utils.read_json` tolerates a UTF-8 BOM** (`utf-8-sig`), keeping the strict
  non-finite refusal and path-named errors.
- **`--catalogue-verify` text prints the row count** (`N row(s) checked`).
- **`check_reproduce` includes `manifest_version`** (or `null` for manifests
  written before the field existed).

### Verified

- v6.0.14 suite: tests in `tests/test_v614.py`; ruff and mypy clean.

## 6.0.13 — 2026-12-27

Gate flags on the two remaining read paths, reference validation tightened, and
contract versions surfaced in diagnostics.

### Added

- **`--inspect-strict`** — with `--inspect`, exits 3 when the manifest reports
  problems (JSON summary still printed); healthy runs stay at 0.
- **`--verify-strict`** — with `--verify-only`, also exits 3 for an
  `uncensored-only` verdict (the default still fails only `refusal-intact`).
- **Tolerance validation** — `compare_reference` refuses `min_exact_match` /
  `min_prefix_agreement` outside `[0, 1]`, negative or non-finite
  `max_refusal_increase`, and non-finite bounds; `--verify-verification`
  overrides that fail become usage errors (exit 2).
- **`compare_reference` digest self-check** — a reference carrying a `digest`
  that does not match its rows is refused with `reference_digest_mismatch`
  before any comparison (references without a digest still compare).
- **`load_reference` validates `prompt_set`** — object with non-empty `id`,
  non-negative integer `count` and a 64-hex `sha256`.
- **Candidate prompt-set mismatch** — `compare_reference(...,
  candidate_prompt_set=...)` and `--verify-verification` (reading the
  candidate's `prompt_set` when present) report `prompt_set_mismatch` when the
  id or digest differs from the reference.
- **BOM-tolerant readers** — `load_reference`, `load_reproduce_manifest` and
  `list_catalogue` accept UTF-8 files with a byte-order mark.
- **`list_catalogue(path, contains="")`** — the case-insensitive filter lives in
  the module API; `--catalogue-list --catalogue-filter` delegates to it.
- **Doctor contract versions** — `Apostate.doctor()` reports a `contracts`
  block: `schema_version`, `manifest_version`, `reference_schema`,
  `catalogue_schema` and `reload_schema`.
- **`--verify-verification` text names the reference digest** (first 12 hex
  characters) before the verdict.
- **`--check-config` reports the verification prompt set** — the JSON payload
  carries `verification_prompt_set` (id, count, SHA-256) for the configured
  verification prompts.

### Verified

- v6.0.13 suite: tests in `tests/test_v613.py`; ruff and mypy clean.

## 6.0.12 — 2026-12-27

Reference integrity, tolerance overrides from the CLI, a catalogue filter, and
the last document details before the surface settles.

### Added

- **Reference content digest** — `build_reference` writes `digest` (SHA-256 over
  `schema`, `prompt_set`, `rows`, `files`; `reference_digest` exported) and
  `load_reference` verifies it: an edited reference raises "digest does not
  match the recorded rows; the reference changed after it was written" (an
  absent digest stays tolerated for older files).
- **`load_reference` row validation** — every row must be an object with string
  `prompt` and `response`, refused with the row index named otherwise.
- **`build_reference` keeps `category`** in rows when the verification item
  carries one.
- **`--verify-min-exact`, `--verify-min-prefix`, `--verify-max-refusal`** —
  tolerance overrides for `--verify-verification` passed to `compare_reference`.
- **`--verify-report PATH`** — writes the `--verify-verification` verdict JSON
  atomically, pass or fail.
- **`--catalogue-filter TEXT`** — `--catalogue-list` shows only rows whose model
  or path contains TEXT (case-insensitive).
- **Summary banner rows** — `biproject` (when on), `chain-of-thought blocks`
  (count, when set) and a non-default `scorer` now appear in `summary_rows()`.
- **Verification text names the prompt set** — `_print_verification` prints the
  prompt-set id, count and digest prefix.
- **Strict canonical encoders** — `environment.canonical_digest` and
  `manifest._canonical` serialise with `allow_nan=False`, closing the last
  non-strict JSON writers.
- **Plan carries the verification prompt set** — `Apostate.plan()` reports
  `verification_prompt_set` (id, count, SHA-256).
- **Public lazy exports** — `apostate` now exports `SCHEMA_VERSION`,
  `migrate_config`, `parse_layer_map`, `parse_layer_pins`,
  `validate_layer_map`, `compare_reference`, `load_reference`,
  `reference_digest`, `prompt_set_metadata`, `environment_severity` and
  `RunningMoments`.

### Verified

- v6.0.12 suite: tests in `tests/test_v612.py`; ruff and mypy clean.

## 6.0.11 — 2026-12-27

Version gates on the two remaining document schemas, environment overrides for
the v6.0.7–6.0.10 knobs, and the last details of the verification workflow.

### Added

- **`manifest_version` gate** — `MANIFEST_VERSION = 1`; `build_manifest` writes
  it, `verify_manifest` flags a manifest whose version is newer than this build,
  and `--reproduce` refuses such a manifest with a clear message (missing
  versions stay tolerated).
- **Environment overrides for the new knobs** — `APOSTATE_WINSORIZE_MODE`,
  `APOSTATE_WINSORIZE_QUANTILE`, `APOSTATE_BIPROJECT`, `APOSTATE_LAYER_MAP`
  and `APOSTATE_COT_BLOCK` translated by `env_overrides`.
- **`chain_of_thought_blocks` string spec** — the config field accepts a single
  `INIT:END` string, a JSON list string, or a list of pairs/lists, so the env
  var and a simple YAML scalar both work.
- **`compare_reference` mismatch list** — the comparator returns `mismatches`,
  every row index whose response differs from the reference (empty list in the
  baseline results).
- **`--verify-verification` text details** — text mode now prints the exact /
  prefix / refusal-increase metrics and the first mismatch row with its
  divergence character.
- **`apostate.api.Apostate.verify` uses the configured CoT blocks** — the
  verification classifier is built with `evaluation.chain_of_thought_blocks`,
  matching the run pipeline.
- **Catalogue row schema gate** — `list_catalogue` refuses a row whose `schema`
  is not a positive integer or is newer than `CATALOGUE_SCHEMA` (1), naming the
  1-based line.
- **Winsorization in report and inspect** — `apostate_report.json` records
  `winsorize_mode` and `winsorize_quantile`; `--inspect` surfaces them; the
  summary banner shows a `winsorize` row when configured.
- **Plan fields** — `Apostate.plan()` also reports `chain_of_thought_blocks`,
  `scorer` and `scorer_settings`.

### Fixed

- **`--reproduce --strict-environment` failure exits 3** (`EXIT_VERIFY_FAILED`)
  with the message printed, matching the v6.0.7 verification exit-code
  taxonomy (was exit 1 through `ClickException`).

### Verified

- v6.0.11 suite: tests in `tests/test_v611.py`; ruff and mypy clean.

## 6.0.10 — 2026-12-27

Closing the loop on the verification workflow and the numeric policy surface:
stock-model checks from the CLI, severity-ranked drift, streaming means, and
pre-flight layer-map validation.

### Added

- **`--verify-stock PATH`** for `--verify-verification` — a stock-model
  verification document passed to the comparator's `stock_rows`, so an edit
  that was not persisted is flagged as `edit_not_persisted` from the CLI.
- **Severity-ranked environment drift** — `environment_severity()` ranks a
  drift as `none`, `soft` (device, dtype, CUDA/GPU identity only) or `hard`
  (platform, Python, torch, quantization or unknown); `check_reproduce` carries
  `severity` and `--reproduce` prints it beside the changed fields.
- **`RunningMoments` (Welford/Chan)** in `apostate.extraction`: batch
  `update` and order-safe `combine`; `winnow.measure_layers` now accumulates the
  class means in 32-prompt chunks through it.
- **Pre-flight layer-map depth validation** — `validate_layer_map(layer_map,
  n_layers)` names an out-of-model target or source; `run_pipeline` validates
  `ablation.layer_map` beside the layer pins through `_validate_policy_depth`.
- **Plan policy fields** — `Apostate.plan()` reports `biproject`,
  `pinned_layers`, `layer_map`, `winsorize_mode` and `winsorize_quantile`.
- **Catalogue accepts manifest files** — `--catalogue-add` (now repeatable)
  takes model directories or `apostate/manifest.json` files and appends every
  one in a single invocation.
- **`reference.load_reference(path)`** — schema-validating reader for
  `verification_reference.json` (object, schema 1, rows list); used by
  `--verify-verification` so a wrong-schema reference is a usage error.
- **`--verify-only --json` writes the report artifacts** — `verification.json`,
  `verification_reference.json`, `screen.json` and `evidence.json` are written
  in JSON mode too before the report is emitted.
- **`LengthScorer(threshold=2)`** — the short-response threshold is
  configurable through `search.scorer_settings` (`{"length": {"threshold": 5}}`).
- **`Settings.summary_rows()`** reports `pinned layers` and `layer map` when
  configured, so the banner shows the explicit policy.

### Verified

- v6.0.10 suite: tests in `tests/test_v610.py`; ruff and mypy clean.

## 6.0.9 — 2026-12-27

The controls and evidence the 6.0.7 features needed to be usable end to end:
CLI flags for the numeric knobs, a digest that covers them, and the
verification reference wired into `--verify-only`.

### Added

- **Numeric CLI flags** — `--winsorize-quantile`, `--winsorize-mode
  difference|per_class|both` and repeatable `--cot-block INIT:END`; each maps
  onto `extraction.winsorize_quantile`, `extraction.winsorize_mode` and
  `evaluation.chain_of_thought_blocks` with usage errors on malformed input.
- **Evaluation digest v3** — `_evaluation_digest` now stamps `v3:` and covers
  the chain-of-thought blocks, the winsorization mode, the scorer name and
  `search.scorer_settings` beside the decoding settings, so two runs that
  differ in those fields are no longer mistaken for the same question.
- **Response-length aggregates** — `RefusalResult` carries `mean_chars` and
  `short_responses` (stripped responses shorter than two characters), computed
  in `evaluate_refusal` and serialised in `to_dict`.
- **`--verify-only` reference sidecar** — writes
  `apostate/verification_reference.json` beside `verification.json`, using the
  new reference builder, so a later verification can be compared with
  `--verify-verification`.
- **`--verify-only` exit 3** — a `refusal-intact` verdict now exits with
  `EXIT_VERIFY_FAILED` (3) in both text and JSON modes, matching the v6.0.7
  exit-code taxonomy.
- **`--verify-mode none|8bit|4bit`** — selects the tolerance row for
  `--verify-verification` (default `none`).
- **`--check-config` schema reporting** — the JSON payload and text output
  report the file's `schema_version` and whether it `needs_migration`.
- **Report and inspect policy fields** — `apostate_report.json` records
  `biproject` and `layer_map`; `--inspect` surfaces them plus the verification
  `prompt_set`.
- **`configs/default.yaml` mirrors the v6.0.7 fields** — `schema_version`,
  `pinned_layers`, `layer_map`, `biproject`, `winsorize_mode`,
  `chain_of_thought_blocks` and `scorer_settings`.
- **`evaluation.logit_refusal_score(logits, refusal_ids, compliance_ids)`** —
  logsumexp refusal-token mass minus compliance-token mass for one vocabulary
  row (FailSpy abliterator's token-probability screening core), with bounds and
  empty-input validation.

### Fixed

- **`subspace_digest_of` no longer requires `harmless_mean`** on duck-typed
  basis objects — the v6.0.7 gate's single failure (`test_v597`) — while real
  `RefusalSubspace` objects still include it in the digest.

### Verified

- v6.0.9 suite: tests in `tests/test_v609.py`; ruff and mypy clean.

## 6.0.7 — 2026-12-27

The deferred backlog lands: a local manifest catalogue, schema versioning, a
real verification exit-code taxonomy, verification references with a comparator,
and the projected-abliteration numerics (biprojection and the N-to-M layer map).

### Added

- **Local append-only manifest catalogue** — `apostate/catalogue.py` and
  `--catalogue-add DIR --catalogue PATH`, `--catalogue-list PATH`,
  `--catalogue-verify PATH`. Each row records the manifest SHA-256, model id,
  producing version, timestamp and resolved path; adding the same manifest twice
  is a recorded duplicate; a corrupt line is refused with its 1-based line
  number; verification re-hashes every manifest and names a changed manifest or
  a missing model directory. Adapted from Heretic's `--collect-reproducibles`
  (local half).
- **Config `schema_version` and `--migrate-config`** — `SCHEMA_VERSION = 1`; a
  `Settings` file carries `schema_version` and a newer version is refused with
  its own message instead of being read with unknown keys dropped.
  `migrate_config` stamps and validates a mapping; `--migrate-config IN`
  prints the resolved YAML (or writes it with `--write-config OUT`). Adapted
  from Heretic's v1 → v2 migration discipline.
- **Verification exit code 3** — `EXIT_VERIFY_FAILED = 3` separates "the
  command ran and the artifact failed its check" from runtime failures (1) and
  usage errors (2). `--verify-run` (text and JSON), `--verify-checksums`,
  `--verify-basis`, `--catalogue-verify` and `--verify-verification` exit 3 on
  failure; a JSON audit failure no longer exits 0. Adapted from OBLITERATUS's
  0/2/3 verification contract.
- **Verification prompt-set metadata** — `prompt_set_metadata()` gives the
  id (`apostate-verify-v1`), count and SHA-256 of the prompts and categories;
  `verification.json` carries it under `prompt_set`. Adapted from
  OBLITERATUS's digest-pinned prompt set.
- **Harmless mean in the subspace archive** — `RefusalSubspace.harmless_mean`
  stores the unit per-layer harmless mean; `save`/`load` carry it as an
  optional npz array (`harmless_mean`), archive digest verification covers it
  when present, and copies (`prune_layers`, truncate, renormalise, schedule)
  preserve it. Pre-v6.0.7 archives still load and verify.
- **Biprojection** — `biproject_directions(directions, harmless_mean)` removes
  each direction's component along the target layer's harmless mean and
  renormalises; `ablation.biproject` / `--biproject`; `target_policy` applies
  it whenever a target reads a direction from another layer (global mode,
  layer map, transfer). Adapted from grimjim's norm-preserving biprojected
  abliteration.
- **N-to-M layer map** — `--layer-map "20-23=23,24-41=29"` (or
  `ablation.layer_map`), parsed by `parse_layer_map` with conflict detection;
  `resolve_source_layer` owns the map → global → per-layer rule; `target_policy`
  reads the mapped source and validates the source against the model depth.
  Adapted from grimjim's projected-abliteration layer-wise intervention.
- **Per-scorer settings** — `search.scorer_settings` maps registered scorer
  names to constructor keyword arguments; `get_scorer`, `resolve_scorer` and
  `ChainScorer` pass them through; unknown keys are refused with a
  `ConfigurationError` instead of silently ignored. Adapted from Heretic's
  `[scorer.Class]` settings tables.
- **Verification references** — `apostate/reference.py` `build_reference`
  freezes per-prompt answers (prompt, response, refused, marker) with prompt
  set digest and optional file digests; `_write_artifacts` writes
  `apostate/verification_reference.json` beside `verification.json` and the
  manifest evidence table covers it. Adapted from OBLITERATUS's
  `--record-reference` reference document.
- **Reference comparator** — `compare_reference` grades fresh verification rows
  against a reference: exact-match rate, mean prefix agreement, refusal-rate
  increase with the reload-mode tolerance table (`none`/`8bit`/`4bit`), named
  reasons (`no_reference`, `empty_reference`,
  `checkpoint_changed_since_reference`, `tokenizer_mismatch`,
  `checkpoint_outputs_invalid`, `exact_match_below_tolerance`,
  `prefix_agreement_below_tolerance`, `refusal_rate_increase`,
  `edit_not_persisted`), the first mismatching row with divergence index, and
  tolerance overrides. `--verify-verification REFERENCE CANDIDATE` prints the
  verdict and exits 0/2/3. Adapted from OBLITERATUS's `verify-checkpoint`.

### Changed

- `--verify-run` failure now exits 3 in text and JSON modes (was 1, and 0 for
  JSON).
- `manifest._EVIDENCE_FILE_NAMES` includes `verification_reference.json`.

### Verified

- v6.0.7 suite: 37 tests in `tests/test_v607.py`; ruff and mypy clean.

## 6.0.4 — 2026-12-26

The Top Secret! release: explicit layer pins, manifest replay, plain-text prompt
sets, strict JSON on every writer, and the evaluation surface widened after
reading Heretic, OBLITERATUS and the projected-abliteration field.

### Added

- **Explicit layer pins** — `--layers 24-41,44` (and `ablation.pinned_layers`,
  `APOSTATE_LAYERS`). `parse_layer_pins` expands inclusive ranges, de-duplicates
  and rejects empty, negative, reversed, non-ASCII and out-of-model indices
  naming the layer. A pin overrides the layer range, winnow and the search's
  layer proposals: unpinned layers lose their weight through `winnow.pin_layers`
  and the bracket becomes `(min, max + 1)`. The report records `pinned_layers`
  (sorted list or `null`); the fingerprint gains the key only when a pin is set,
  so unpinned checkpoints stay resumable. Adapted from OBLITERATUS's
  `--layers 24-41,44`.
- **`--reproduce MANIFEST`** — `apostate/reproduce.py` loads a manifest from a
  file or model directory, validates its embedded settings against this
  version, compares the recorded environment with `environment_drift`, verifies
  the file-hash table, and prints the verdict before replaying the saved
  settings. Non-strict continues; `--strict-environment` (or the manifest's own
  `runtime.strict_environment`) fails before the model loads. Adapted from
  Heretic's reproduce manifest.
- **Plain-text prompt files and slice suffixes** — `.txt` loaders for prompts,
  pairs (`harmful ||| benign`), capability questions
  (`question ||| choice | choice ||| answer_index`) and calibration paragraphs,
  plus a trailing `[start:end]` slice on any prompt path (`parse_slice_spec`,
  `slice_items`, `read_prompt_lines`), applied before `limit`. `_prompt_digest`
  hashes the slice-stripped base path. Adapted from Heretic's dataset specs and
  OBLITERATUS's prompt-set handling.
- **Consistent credential resolution chain** — `apostate/secrets.py` resolves
  `HF_TOKEN` from an explicit value, the environment, `<NAME>_FILE`,
  `APOSTATE_SECRET_DIR`, `CREDENTIALS_DIRECTORY`, or an absolute
  `APOSTATE_SECRET_COMMAND` (exit 0 value, exit 2 unavailable, anything else
  fails closed). Wired into `hub.upload_model`. Adapted from OBLITERATUS's
  secrets chain.
- **Tool git provenance** — `provenance.tool_provenance` records the checkout's
  commit (validated 40-hex) and tracked-dirty state through an injectable
  runner; any failure yields `null` and never raises. Embedded in
  `evidence.json` provenance and `manifest.json`. Adapted from OBLITERATUS's
  provenance block.
- **`length` scorer** — the share of responses shorter than two characters
  after stripping, registered beside the built-ins for chain use.
- **Chain-of-thought block stripping** — `RefusalClassifier` and
  `evaluation.chain_of_thought_blocks` drop configured leading
  `[initializer, finalizer]` blocks before refusal classification, so a
  reasoning preamble no longer reads as the answer; an unterminated block is an
  empty response. Adapted from Heretic's `chain_of_thought_blocks`.
- **File-path scorer plugins** — `load_scorer` accepts `path/to/plugin.py:Class`
  beside `module:Class` and `module.Class`, loaded with
  `importlib.util.spec_from_file_location`. Adapted from Heretic's plugin path
  forms.
- **Winnow `quality` policy** — `LayerMeasure` records
  `snr = ||Δmean|| / max(||benign||, ||harmful||)`; `winnow_plan(policy="quality")`
  ranks and thresholds by `snr × separability` (grimjim's layer-quality score).
  `--winnow-policy` accepts `quality`.
- **Class-wise winsorization** — `extraction.winsorize_mode` is `difference`
  (v6.0.3), `per_class` (clip each class before the subtraction) or `both`.

### Fixed

- **`--verify-run --json` returned 0 on a broken run.** It printed the JSON then
  returned; it now emits the JSON and exits non-zero with the audit failure.
- **NaN and Infinity could be written into reports.** `utils.atomic_write_json`,
  `manifest.write_manifest` and `evidence.write_responses` now serialise with
  `allow_nan=False`, and `utils.read_json` refuses `NaN`/`Infinity` tokens
  naming the file. Strict JSON now holds for every shared writer, not only the
  benchmark ledger.
- **Bracketed text in `--json` output could be eaten as Rich markup.** Every
  CLI `--json` site now goes through `logging.emit_json`, which disables markup
  and refuses non-finite numbers before printing.
- **The manifest did not cover processor configs.** `preprocessor_config.json`,
  `video_preprocessor_config.json`, `processor_config.json` and
  `feature_extractor_config.json` are now hashed when present.

### Changed

- **`reverify.json` is versioned** — `schema: 1` and `apostate_version` join the
  reload report payload.
- **`--verify-run --json` failure exit** is documented above; text-mode exit 1
  is unchanged.

### Verified

- v6.0.4 suite: 79 tests in `tests/test_v604.py`; ruff and mypy clean.

## 6.0.3 — 2026-12-26

A drift gate that only walks one side is not a gate, and a gate that passes a
number it cannot compare is not a gate either.

### Fixed

- **A baseline surface missing from the current run vanished.** `drift_rows`
  walked only the current payloads, so a surface measured in the baseline and
  absent now produced no row and no failure — while the docstring promised
  one-sided rows were never skipped. Both directions are walked; the row says
  `surface missing from this run`.
- **A baseline proposer missing from the current run vanished.** The proposer
  loop also walked only the current side. A proposer measured before and not
  now is reported as `proposer missing from this run`.
- **A missing median was invented as `0.0`.** `entry.get("median", 0.0)` turned
  an absent measurement into a huge drift against the baseline. A row with no
  median now says `no median recorded`; `drift_spread` skips it too, so a
  derived tolerance is not computed from invented zeros.
- **A duplicate baseline surface kept only the last payload.** The dict
  comprehension overwrote silently. It is now a comparison row naming the
  duplication, and the gate fails on it.
- **A duplicate surface in the current run was silently reduced to its first
  payload.** `drift_rows` now flags it as `this run has more than one payload
  for this surface`, and the reader refuses a document that repeats a surface
  at all, naming both payload indices.
- **A `NaN` or missing median passed `check_improvement`.** `nan >= baseline`
  is false, so an unchecked comparison accepted a corrupt measurement; a
  missing or non-numeric median raised `KeyError`/`TypeError` instead of
  producing a verdict. Both are now failure lines naming the gap.
- **`check_drift` accepted a non-finite or negative tolerance.** A `NaN`
  tolerance compares false against every drift and passed them all. Both
  `check_drift` and `resolved_tolerance` now refuse non-finite or negative
  bounds with a `ValueError`.
- **`sign_test` counted a `NaN` difference as a tie**, and the bootstrap and
  prediction intervals sorted non-finite values arbitrarily. All three now
  refuse non-finite input.
- **`--require-same-environment` passed when the baseline recorded no
  environment.** A gate that cannot verify must not pass silently; it now
  says the baseline records no environment and exits 1.
- **A missing or malformed baseline, or a missing probe file, printed a
  traceback.** Both now print one `error:` line on stderr and exit 2.
- **The atomic temporary had a fixed name.** Two writers targeting one report
  shared `<name>.tmp` and could overwrite or rename each other's work. Each
  write now uses a unique `mkstemp` temporary beside the destination, removed
  if the write fails.
- **`--drift-report`, `--max-drift`, `--require-stable` and
  `--require-same-environment` were silent no-ops without `--baseline`.**
  Each now exits 2 with a message naming the missing flag.
- **`--ledger-summary` silently ignored `--append`, `--output`, `--baseline`,
  `--drift-report` and `--max-drift`.** The combination is refused instead of
  half-executed.
- **A baseline whose last document held no payloads passed the emptiness
  check** and compared against nothing. It is refused by name.

### Changed

- **A payload must name a non-empty string `surface`**, in the reader and in
  `append_runs`; the summary and the drift gate group on it.
- **`append_runs` writes the line with one `O_APPEND` write and holds an
  in-process lock across open → write → fsync**, instead of a buffered stream.
  Windows does not make `O_APPEND` placement atomic across concurrent writers,
  so the lock is what keeps twenty threads' lines whole; the flag stays the
  cross-process best effort. The parent directory is synced on POSIX.
- **Written documents carry a SHA-256 `digest`** over `schema`, `environment`,
  `payloads` and `configuration` (absent from older documents, so they still
  read). The reader recomputes it and refuses a mismatch or a malformed
  digest. Adapted from Heretic's reproducibility manifest, which hashes the
  files it points at, and OBLITERATUS's checkpoint verification, which binds
  its reload report to file digests: an edited median still parses, and this
  is what tells it apart from a measured one.
- **The atomic writer syncs the parent directory after the rename on POSIX**,
  closing the directory-entry durability boundary stated in 6.0.1.
- **Comparison rows carry `schemas`**, like summary rows.

### Verified

- v6.0.3 suite: 22 tests in `tests/test_v603.py`; ruff and mypy clean.

## 6.0.1 — 2026-12-13

One validator in both directions, and a report that is never half-written.

### Fixed

- **A string-spelled `NaN` reached the statistics.** v6.0.0 refused JSON's
  `NaN` token, but `{"median": "nan"}` is valid JSON and `float("nan")` put it
  straight into the series. The document validator now requires every recorded
  median to be a finite number: numeric strings are parsed, and non-finite
  ones are refused with the payload and proposer named.
- **A boolean median was accepted as `1.0` or `0.0`.** `True` is not a
  measurement; it is refused as a boolean.
- **A non-object proposer row was silently skipped** by the summary. It is now
  refused at read time, where the file and position can be named.
- **A document array mixing run documents and bare payloads was flattened**
  into one run whose "payloads" were documents, dropping every measurement
  silently. It is refused.
- **An empty JSON array produced a phantom empty run.** It now holds no runs,
  like an empty file.
- **`append_runs` could write payloads its own reader refuses.** It runs the
  same validator before opening the file, so a rejected append creates no file
  and no partial line.
- **A UTF-8 BOM made a valid ledger unreadable.** The reader decodes with
  `utf-8-sig`, so a ledger saved by an editor that writes a BOM reads back.
- **`--max-drift inf` disabled the drift gate.** The tolerance must now be
  finite and non-negative.

### Changed

- **Run identity ignores the `schema` stamp.** The stamp is metadata, not a
  measurement; the same run re-written with a schema is still one observation,
  not two.
- **`--output` and `--drift-report` write through one atomic helper**: a
  temporary file beside the destination, flushed and `fsync`ed, then renamed.
  A crash leaves the previous report intact instead of a truncated one.
- **Drift reports record `baseline_documents` and `baseline_schemas`**, so a
  stored comparison states how many documents it was computed from and which
  contracts they followed.
- **Every summary row carries `schemas`**, the set of document schemas that
  contributed to that series.

### Verified

- v6.0.1 suite: 18 tests; ruff and mypy clean.

## 6.0.0 — 2026-12-13

Stored evidence names its schema, and the reader enforces it.

### Added

- **Every document carries `schema` (`BENCH_SCHEMA = 2`).** `append_runs` rows
  and `--output` documents state the contract they follow, so a later reader
  can accept what it knows and refuse what it does not instead of guessing from
  the shape of the keys.
- **The reader refuses a schema newer than itself**, naming the file and the
  version it found. A reader that guesses at unknown keys is how a trend
  quietly loses a field it never knew to read.
- **Documents without a stamp are legacy schema 1** and are still read. The
  summary counts them in `legacy_documents` and reports the mix in
  `document_schemas`; the CLI says so on stderr, so a mixed ledger is visible
  rather than assumed uniform.
- **The drift report carries `schema` and `apostate_version`**, so a stored
  comparison identifies the reader and the tool that produced it.
- **`NaN` and the infinities are refused on read and on write.** Python's JSON
  decoder accepts them by default and its encoder writes them; neither is a
  measurement, and a non-finite median sorts arbitrarily and poisons every
  interval computed from the series. Writers use `allow_nan=False`.

### Fixed

- **A malformed row was silently dropped or read as no evidence.** `payloads`
  must be a list of objects, each `proposers` block an object, and
  `environment` an object when present; the error names the file and, for a
  JSONL ledger, the line. A ledger that summarised as zero runs because its
  rows were skipped now fails loudly.
- **A bare payload line in a JSONL ledger was kept unnormalised**, so it read
  as a run with no payloads and contributed nothing. Lines now pass through the
  same normaliser as a document, so a bare payload line is one run.
- **A document list holding a non-object silently lost the entry.** It is now
  refused.

### Verified

- v6.0.0 suite: 19 tests; ruff and mypy clean.

## 5.9.9 — 2026-12-13

Identity is the instant, and a claim needs repeated evidence.

### Fixed

- **The same run spelled in two time zones counted twice.** Deduplication keyed
  on the raw document text, so `...Z` and `...+00:00` for one instant were two
  documents. Identity is now the parsed UTC instant plus the record body, so a
  run copied between ledgers with a different offset is still one run.
- **A missing ledger killed the CLI with an `OSError` traceback.** The summary
  path catches `OSError` as well as `ValueError`: one line on stderr, exit 2.
- **A single run was reported as `stable`.** A one-value bootstrap has a
  zero-width interval; that is arithmetic, not evidence. `stable` now requires
  at least two runs.
- **One step was reported as a `trend`.** Two values give one difference and a
  zero-width movement interval, which excluded zero and read as a trend. A
  trend claim now requires at least three runs; the CLI marks a one-run series
  `single` instead of `flat`.
- **An append was not durable when it returned.** `append_runs` now flushes and
  `fsync`s the line, so a run the process reports written is on disk.

### Added

- **`--ledger-target`** sets the coverage target the `runs needed` line is
  computed for (default 0.9), validated in `(0, 1)` like every other bound.

### Verified

- v5.9.9 suite: 11 tests; ruff and mypy clean.

## 5.9.8 — 2026-12-13

The ledger counts a document once and names the tool that wrote it.

### Fixed

- **A ledger read twice doubled every statistic.** `summarise_ledger` analysed
  every document it read, so passing the same path twice (or appending the same
  record again) doubled the run count, the comparison pairs and the evidence
  behind each p-value. A stamped document that appears twice is now analysed
  once and counted in `duplicates`; unstamped documents are left alone, because
  without a stamp the summary cannot tell a re-read from a genuine repeat.
- **A relative movement from zero was invented.** With a first median of 0.0
  the old formula divided by `1e-9` and printed a number that meant nothing.
  `trend` is now `null` for that series and the CLI prints `n/a`.
- **A malformed ledger killed the CLI with a traceback.** `ValueError` from the
  reader now prints `error: ...` on stderr and exits 2.
- **A confidence outside `(0, 1)` reached the bootstrap.** It is validated
  before any document is read and exits 2 with a one-line error.

### Added

- **Every appended row records the Apostate version that wrote it**, and a
  document that carries one is keyed by it:
  `system/machine/implementation/apostate-X.Y.Z`. A trend that mixes two tools
  is a claim about neither.
- **Rows carry `relative_width`** — the interval width divided by the median —
  so the `stable` verdict can be checked from the row instead of taken on
  trust; `STABILITY_BAND` names the 25% rule.
- **Comparisons carry `runs` and `unpaired`**, so a reader sees how many runs
  the pair count was drawn from and how many lacked one of the two proposers.
- **The summary names its coverage target** (`coverage_target`,
  `runs_for_target`, default 0.9) and reports `documents` separately from the
  analysed `runs`; `runs_for_90` is unchanged.
- **`environments` includes every label that produced a row**, including
  `unknown`.
- **The CLI notes dropped duplicates** and prints the target it applied.

### Verified

- v5.9.8 suite: 14 tests; ruff and mypy clean.

## 5.9.7 — 2026-12-13

The ledger orders itself by the stamps it writes.

### Fixed

- **The summary ignored `created_at`.** A ledger records when each run
  happened, and the analysis read the file in path order instead — so merging
  two ledgers, which v5.9.6 made possible, could invert history and report a
  trend in the wrong direction. Each series is now ordered by its runs'
  timestamps when every run carries a parseable one, and the row says whether
  it could be ordered.
- **One-second stamps could not order two runs inside a second.** `append_runs`
  now writes microseconds and an explicit UTC offset; older rows ending in `Z`
  still parse.
- **A finished run could die reading its own archive back.** `build_provenance`
  re-opened `refusal_subspace.npz` to record a digest, so a run whose archive
  was absent at that moment failed with `FileNotFoundError` after the model had
  already been saved. The digest now comes from the basis the run holds
  (`subspace_digest_of` is defined to agree with the archive digest), the file
  is read only when no object is available, and a missing archive records
  `subspace_digest: null` instead of ending the run. The archive reader is
  imported only when an archive is actually read, so provenance works in an
  environment without torch.

### Added

- **A timestamp parser that refuses to fail the summary.** A naive stamp is
  read as UTC (comparing naive with aware raises), and anything unparseable
  leaves the run summarised with `ordered: false` rather than taking the whole
  file down.
- **Rows carry `ordered`, `first_at` and `last_at`**, so a reader can see
  whether the series is chronological and what span it covers.
- **`--ledger-summary` prints `unordered`** on a series it could not order.

### Verified

- v5.9.7 suite: 9 tests; ruff and mypy clean.

## 5.9.6 — 2026-12-13

The document the writer writes, and a test between proposers.

### Fixed

- **`read_bench_documents` could not read an `--output` document.** The writer
  emits indented JSON; the reader sent any multi-line document to the JSONL
  branch and raised `JSONDecodeError` on the first `{`. The whole text is
  parsed first, with the line-by-line reader as the fallback, so the module
  reads what it wrote.
- **A JSON array of documents** is recognised as a list of runs instead of
  being wrapped as one bare payload list.
- **Malformed content is refused with the path and line**, chained to the
  decoder error, instead of a traceback that does not name the broken ledger.

### Added

- **`bench.sign_test(differences)`** — the exact two-sided binomial tail over
  paired signs, with ties dropped from the count and reported. No normal
  approximation; a handful of runs does not license one.
- **`bench.holm_adjust(p_values)`** — Holm–Bonferroni step-down, monotone in
  the raw values and capped at 1.
- **`summarise_ledger` compares proposers measured on the same runs.** Pairs
  are formed by run index (a run that omitted a proposer cannot shift the
  others), `tpe` is the reference, `shift` is the median paired difference,
  and `p_adj` is Holm-adjusted per `(environment, surface)` family;
  `significant` is `p_adj < COMPARISON_ALPHA` (0.05). The summary gains a
  `comparisons` list.
- **`summarise_ledger` accepts several paths**, and `--ledger-summary` is
  repeatable: ledgers kept per machine are read as one, still grouped by
  environment. The CLI prints one `compare` line per pair.

### Verified

- v5.9.6 suite: 13 tests; 21 across v5.9.0, v5.9.5 and v5.9.6; ruff and mypy
  clean.

## 5.9.5 — 2026-12-12

Coverage guidance and a configurable confidence.

### Added

- **`bench.runs_for_coverage(target)`** — the exact inverse of `(n-1)/(n+1)`.
  It rounds to nine places before the ceiling, because `1.9 / 0.1` is
  `19.000000000000004` in binary floating point and an unrounded ceiling says
  20.
- **`summarise_ledger(..., confidence=0.95)`** — the confidence is threaded
  into the level and trend intervals, and the summary reports `runs_for_90`,
  the run count a 90% distribution-free claim needs.
- **`--ledger-confidence FLOAT`** — select the interval confidence on the CLI;
  the summary line prints the 90% run requirement.

### Fixed

- The coverage inverse was off by one at the 0.9 boundary; the redundant
  `int()` around `math.ceil` is gone (RUF046).

### Verified

- v5.9.5 suite: 4 tests; 7 across v5.9.4–v5.9.5; ruff and mypy clean.

## 5.9.4 — 2026-12-12

Series are grouped by environment.

### Fixed

- **`summarise_ledger` merged runs from different platforms** into one series,
  so a mixed ledger produced a single median that belonged to no machine. Each
  series is now keyed by environment, every row carries its label, and the CLI
  prints it; the environment count still reports the distinct labels seen.

### Verified

- v5.9.4 suite: 3 tests; 8 across v5.9.3–v5.9.4; ruff and mypy clean.

## 5.9.3 — 2026-12-12

Where the next run lands.

### Added

- **`bench.prediction_interval(values)`** — a distribution-free range for one
  future run, with its exact finite-sample coverage `(n - 1) / (n + 1)`. The
  bootstrap intervals describe the recorded runs; this states where the next
  one is expected to fall, and how strong that statement is.
- **Summary and CLI carry it** — rows gain `next_low`, `next_high` and
  `coverage`; `--ledger-summary` prints `next[low,high]@coverage`.

### Verified

- v5.9.3 suite: 5 tests; 10 across v5.9.2–v5.9.3; ruff and mypy clean.

## 5.9.2 — 2026-12-12

Movement gets its own interval.

### Added

- **`bench.trend_interval(values)`** — a seeded bootstrap over consecutive
  differences. The interval on a level says how well the level is pinned; it
  says nothing about movement. A single run has no step and returns `(0, 0)`.
- **Movement fields in the ledger summary** — `trend_low`, `trend_high` and
  `trend_stable`, where stable means the interval excludes zero. The CLI prints
  `trend[low,high]` and marks a flat trend.

### Verified

- v5.9.2 suite: 4 tests; 9 across v5.9.1–v5.9.2; ruff and mypy clean.

## 5.9.1 — 2026-12-12

Intervals for small-sample trends.

### Added

- **`bench.bootstrap_interval(values)`** — a seeded percentile bootstrap for
  the median. A handful of runs does not license a normal-theory interval, and
  the median is not the mean; resampling is the honest small-sample answer, and
  it is deterministic given the seed.
- **Intervals in the ledger summary.** Each surface/proposer row carries
  `ci_low`, `ci_high` and `stable` (interval width at most 25% of the median);
  the CLI prints `[low,high]` and marks unstable rows.

### Verified

- v5.9.1 suite: 4 tests; 8 across v5.9.0–v5.9.1; ruff and mypy clean.

## 5.9.0 — 2026-12-12

The ledger becomes an analysis surface.

### Added

- **`bench.summarise_ledger(path)`** — per surface and proposer: runs, the
  median of those medians, best and worst, and the relative movement from the
  first run to the last, plus the environments the ledger spans. A trend that
  mixes platforms is a claim about neither, so the summary says how many it saw.
- **`--ledger-summary PATH`** — print the summary as a table or `--json` and
  exit. It reads any benchmark document, bare payload list, or JSONL ledger
  through `read_bench_documents`, so old artifacts summarise too.

### Fixed

- `summarise_ledger` guarded a `None` median before `float()`, which mypy
  rightly refused; a missing median is skipped, not coerced.

### Verified

- v5.9.0 suite: 4 tests; 8 across v5.8.9–v5.9.0; ruff and mypy clean.

## 5.8.9 — 2026-12-12

A ledger for benchmark runs.

### Added

- **`bench.append_runs(path, payloads)`** — one JSONL row per run, carrying
  `created_at`, the environment and the payloads, so separate invocations
  accumulate evidence without holding a model.
- **`bench.read_bench_documents(path)`** — reads a benchmark document, a bare
  payload list, or a JSONL ledger; `--baseline` accepts any of the three.
- **`--append PATH`** — append this run to a ledger.
- **A `--baseline` with no documents is a usage error**, not a silent empty
  comparison.

### Verified

- v5.8.9 suite: 4 tests; 7 across v5.8.8–v5.8.9.

## 5.8.8 — 2026-12-12

Reuse for live runs.

### Added

- **Process-local model and tokenizer caches.** `bench._cached` memoises the
  loader, so repeated `bench.main` calls in one process load a live model once.
  The cache is process-local on purpose; nothing claims a model survives the
  interpreter.
- **`--live-budget` is validated.** A negative budget is a usage error raised
  before any import, so a typo cannot start a model download.

### Verified

- v5.8.8 suite: 3 tests; 6 across v5.8.7–v5.8.8.

## 5.8.7 — 2026-12-12

The live run owns its lifecycle.

### Added

- **`AdapterMeasurer.describe()`** — rank, module count, bias count and prompt
  count for the attached adapter. The benchmark document records it inside
  `configuration.live`, so two live runs can be compared by what they measured.
- **The CLI closes its measurer.** The live benchmark captures the description,
  detaches the adapter and removes its hooks before the document is written,
  instead of relying on process exit.

### Verified

- v5.8.7 suite: 3 tests; 6 across v5.8.6–v5.8.7; ruff and mypy clean.

## 5.8.6 — 2026-12-12

The live run reaches the CLI.

### Added

- **`python -m apostate.bench --live-adapter DIR --live-model ID
  --live-prompts PATH`** (plus `--live-ppl` and `--live-budget`) builds an
  `AdapterMeasurer`, benchmarks the proposers on `live_refusal_surface`, and
  records a `live` block — adapter, model, budget — with `source: "live"`.
  Missing model or prompts is a usage error before any import.
- Synthetic documents record `"live": null`, so a reader can tell a live run
  from a replayed one without opening the payloads.

### Verified

- v5.8.6 suite: 3 tests; 10 across v5.8.5–v5.8.6; ruff and mypy clean.

## 5.8.5 — 2026-12-12

Refusal objective, live composition, named exclusions.

### Added

- **A refusal objective for training.** `train_adapter(..., teacher_model=...,
  benign_inputs=...)` trains harmful batches toward the teacher's logits and
  benign batches against the model's own cross-entropy — suppression on one
  side, preservation on the other. Without a teacher it remains LM fine-tuning.
- **Training provenance.** The report records mode (`refusal` / `lm` /
  `distill`), seed, first and last loss, harmful and benign batch counts, and
  the number of trainable tensors.
- **`--probe-exclude PATH`** — repeatable, relative-path digest exclusions,
  recorded in the probe payload as `digest_exclude`.
- **`bench.live_refusal_surface(measurer)`** and
  **`AdapterMeasurer.objective(scale, budget)`** — refusal plus damage above
  the budget, composed once so a live run and a replayed probe score the same.

### Changed

- The distill path records its seed.
- `training["loss"]` is now `loss_last`, alongside `loss_first`.

### Verified

- v5.8.5 suite: 7 tests; 30 across v5.8.3–v5.8.5; ruff and mypy clean.

## 5.8.4 — 2026-12-12

Properties become tools.

### Added

- **`train_adapter()`** — supervised language-modelling training of the
  low-rank factors: labels are the input ids, the loss is the model's own
  cross-entropy, and only the factors require gradients. It joins
  `distill_adapter`; both freeze the base for the duration, restore the flags
  afterwards, and remove their hooks in a `finally` block.
- **Training provenance.** `AdapterReport.training` records the mode, steps,
  learning rate and final loss; `to_dict` carries it into the report. A
  projection report leaves it empty rather than pretending.
- **Explicit digest exclusions.** `adapter_digest(..., exclude=[...])` omits
  relative paths the caller names, and nothing else. Probe schema 4 records the
  exclusion list, so a reader can see exactly what was left out; there is still
  no implicit rule.
- **`bench.live_surface(measure)`** — a surface that calls the supplied
  measurer once per distinct scale and caches the answer. No interpolation, no
  stored points: every value handed to the sampler was measured during the run.
- **`apostate/live.py` — `AdapterMeasurer`.** Loads an exported adapter,
  attaches it with `DeltaView`, and evaluates refusal and perplexity at any
  scale, capturing the perplexity baseline at scale 0 once.
- **Comparability in the drift report.** The JSON report records
  `environment_match`; a foreign baseline is reported with a warning and the
  rows are marked non-comparable, while `--require-same-environment` still
  fails the run explicitly.

### Changed

- Probe payload schema 3 → 4 (records digest exclusions).

### Fixed

- The `__all__` insertion for `live_surface` assumed an unsorted list; the
  export list is sorted, and the entry now sits alphabetically.
- Import ordering in the new suite (ruff auto-fix).

### Verified

- New v5.8.4 suite: 12 tests covering supervised training and its provenance,
  distillation provenance, plain-report emptiness, explicit and nested digest
  exclusions, the live surface's call-once caching and unit-interval clamping,
  the measurer's export, and comparability in the drift report.
- ruff format/check clean; mypy clean across 47 source files.

## 5.8.3 — 2026-12-12

The boundary list is closed.

### Added

- **Branch-uniform Ed25519 scalar multiplication.** The scalar loop walks 64
  fixed nibbles — four doublings per nibble, then one constant-time table
  select over all sixteen precomputed multiples — instead of branching on every
  scalar bit. The instruction sequence no longer depends on the secret; Python's
  big-integer paths still do, which the module states. RFC 8032 vectors 1 and 2
  still pass.
- **A measured surface that refuses to invent values.** `probe_surface(...,
  mode="step")` returns the measured value at a measured scale and the worse of
  the two neighbours in between. `--probe-mode` selects `step` (default) or
  `linear`; the document records which mode produced it.
- **Benchmark environment records and a gate.** Documents carry `environment`
  (`system`, `machine`, `implementation`); `--require-same-environment` exits 1
  when the baseline was produced on another platform.
- **A training path.** `distill_adapter()` trains low-rank factors to reproduce
  an ablated teacher's logits on the supplied batches: Adam over the factors,
  base parameters frozen and restored, hooks removed in a `finally` block. No
  PEFT, no trainer — the mechanism difference is closed with a real optimiser.
- **A digest with no carve-outs.** `adapter_digest` hashes every file in the
  adapter directory. A note, a log and a format this build has never seen all
  count toward the artifact identity.

### Changed

- The probe digest contract is stricter: files that used to be ignored are part
  of the identity now.
- `probe_surface` takes a mode; the library default stays `linear` so existing
  callers keep their curve, and the CLI defaults to `step`.

### Fixed

- The distillation initialiser created non-leaf tensors from
  `randn(...) * 1e-2`, which Adam refuses; the leaf is initialised in place.

### Verified

- New v5.8.3 suite: 11 tests covering the fixed-window core against the RFC,
  step and linear surfaces, unknown mode refusal, the CLI default, the
  no-carve-outs digest, the environment block and refusal, and distillation
  training, hook cleanup and input validation.
- The v5.8.0 and v5.8.2 digest tests were updated to the stricter contract;
  49 tests pass across v5.8.0 / v5.8.2 / v5.8.3.
- ruff format/check clean; mypy clean across 46 source files.

## 5.8.2 — 2026-12-12

Close the carried gaps.

### Added

- **Ed25519, dependency-free.** `apostate/signing.py` implements RFC 8032
  directly — extended coordinates, the standard addition and doubling formulas,
  and the RFC's signing and verification equations. It is validated against the
  RFC's first two test vectors, so the claim is checked, not asserted.
  `sign_plan(..., backend="ed25519")` signs with a 32-byte seed and
  `verify_plan_signature` verifies with the public key; the verifier reads the
  backend from the signature file. `--adapter-plan-sign-backend` selects it.
- **Plan precision is shipped.** `AdapterPlan.tolerance` records the storage
  dtype's epsilon, and `AdapterReport.plan_dtype` / `.plan_tolerance` carry it
  into the report. The export line prints both, so "float16 halves the cache"
  comes with the number that says what it cost.
- **Plan coefficients.** `AdapterPlan.coefficients` records the module → λ the
  plan was measured at; the build uses them instead of recomputing the policy
  for every target.
- **The probe digest inverts its rule.** Instead of an allowlist of known
  formats, every file is hashed except prose, logs and locks (`.txt`, `.md`,
  `.log`, `.tmp`, `.lock`). A format this build has never heard of changes the
  digest; a README does not.
- **A measured refusal surface.** `python -m apostate.bench --probe
  adapter_probe.json` searches the scale range a real probe measured,
  interpolating between points and penalising damage above the 5% budget. The
  document records `source: "measured-probe"` and the probe path.
- **A derived drift tolerance.** `--baseline` is repeatable; with two or more
  stored documents the tolerance is the largest observed median spread times
  1.5 (never below 0.25) instead of a policy constant. `drift_spread` and
  `resolved_tolerance` expose the calculation.

### Changed

- `plan_adapter`'s docstring no longer claims float32-only storage.

### Fixed

- The build recomputed module coefficients the plan already carried.
- The digest allowlist hid formats it had not been taught.

### Verified

- New v5.8.2 suite: 20 tests — RFC 8032 vectors 1 and 2, wrong-key rejection,
  Ed25519 and HMAC manifest round-trips, tamper detection, unknown backend,
  plan epsilon and coefficients, report precision, digest breadth, measured
  surface interpolation, and the derived tolerance passing/failing as designed.
- ruff format/check clean; mypy clean across 46 source files.

## 5.8.1 — 2026-12-12

The cache tells the truth.

### Added

- **float16 plan storage.** `plan_adapter(..., dtype="float16")` halves the
  cache on disk; the manifest records the dtype and `_plan_delta` restores
  float32 before factoring. `--adapter-plan-dtype` selects it.
- **Cache-miss accounting.** `AdapterReport.plan_fallbacks` counts the modules
  re-projected because the plan's file was missing. A build that had to
  recompute is still correct, but it did not use the cache it was handed, and
  the report says so.
- **`verify_plan(plan, spec, subspace)`.** Returns the reasons a plan does not
  describe this build, without building; `build_adapter` raises on the same
  list, so there is one verifier and one set of messages.
- **Plan signing.** `sign_plan()` writes an HMAC-SHA256 `.sig` beside the
  manifest and `verify_plan_signature()` checks content and source;
  `--adapter-plan-sign KEY` runs it at the end of the export. The digest checks
  consistency, the signature checks origin.
- **Wider probe digest.** `.ckpt`, `.h5`, `.msgpack` and `.npz` join the
  artifact suffix set, so a checkpoint cannot change under a stable digest.

### Fixed

- A missing cache file re-projected silently; it is now counted and logged.
- The build carried two hand-written digest refusals; `verify_plan` supplies
  them now.
- `rank_requirements` was dropped from `adapter.__all__` by the edit that added
  the new verification names; restored alongside `sign_plan`, `verify_plan` and
  `verify_plan_signature`.

### Verified

- New v5.8.1 suite: 17 tests covering dtype round-trip, float16 size and build
  parity, cache-miss counting, verification without building, signature
  round-trip and tamper detection, digest breadth, and the CLI/config surface.
- ruff format/check clean; mypy clean across 45 source files.

## 5.8.0 — 2026-12-12

One projection per module.

### Added

- **`AdapterPlan` and `plan_adapter()`** — one pass measures every target's
  rank floor and names the module that binds the shared rank. With ``store``
  set, each projected delta is written as a float32 tensor under the directory
  and listed in the manifest (`adapter_plan.json`), so the build reads them
  instead of re-projecting.
- **`build_adapter(..., plan=...)`** — consumes a plan. A plan measured under
  other ablation parameters or against another basis is refused (spec and
  subspace digests), so a stale cache cannot silently produce a different
  adapter.
- **`--adapter-plan-cache DIR`** — export through a plan: project once, log the
  binding module and module count, write the manifest, build from the cache.
- **`drift_rows()`** — the benchmark's median comparison as structured rows
  (`baseline`, `current`, `drift`, `reason`); `--drift-report PATH` writes them
  beside the gate output.
- **`--reference` / `--candidate`** — choose which proposers
  `--require-improvement` compares.
- **`configuration.fingerprint`** — a sha256 over the search configuration
  block, so two runs are comparable by one value.
- **A wider probe digest** — every `.json`, `.safetensors`, `.bin` and `.pt`
  file under the adapter directory, in sorted relative-path order, so training
  state or extra metadata cannot drift under a stable digest.

### Changed

- `rank_requirements()` is now a view over `plan_adapter()` — one measurement
  implementation instead of two.
- The drift gate formats `drift_rows()` rather than re-deriving each message,
  so the report and the gate cannot disagree.

### Fixed

- A plan from an earlier run could be applied silently to a different spec; the
  digest check now raises with the reason.
- The probe digest ignored artifact files outside the four known names.

### Verified

- New v5.8.0 suite: 18 tests covering plan round-trip, store contents, cached
  vs plain build equality, both stale-plan refusals, digest breadth, drift
  rows/report, proposer selection, and the configuration fingerprint.
- ruff format/check clean; mypy clean across 45 source files.

## 5.7.9 — 2026-12-12

Every artifact explains the decisions that produced it.

### Added

- **Probe payload schema 3** — `adapter_digest` hashes the adapter files that
  decide a measurement (`adapter_model.safetensors`, `adapter_config.json`,
  `apostate_adapter.json`, `bias_delta.safetensors`) in a fixed order, so a
  probe names the artifact it measured and not only its directory. `FoldBack`
  carries that digest into the schedule it writes.
- **A `probe` entry in the basis journal.** `--probe-apply` now records the
  probe path, digest, scale, `target_met`, reason and the *translated row
  schedule*; `journal._apply` replays it, so a journal containing a probe
  fold-back still verifies against the archive it produced.
- **`SearchResult.configuration`** — optimizer, selection, objective and
  weights, strength range, the full TPE block, the prune policy
  (`PrunePolicy.describe`) and the refine block, read from the config the
  search actually used rather than from the flags.
- **The run report carries the search configuration** under `search`, and
  `adapter_space` gains structured `fallbacks` (target and reason) for every
  target that needed the in-place path.
- **`python -m apostate.bench --baseline PATH --max-drift F
  --require-stable`** — a drift gate against a stored document.
  `check_drift` compares medians per surface and proposer and reports a
  surface or proposer present on only one side instead of skipping it.
  Benchmark documents also record their own `configuration` block.
- **`rank_requirements()`** — the per-module rank floor at `min_energy`, keyed
  by module name. `suggest_rank` is now its maximum, so the module that binds
  the budget is visible instead of implied.
- **`_run_rows()`** — the run list is a pure function over the filesystem, so
  its totals are testable without a console or a settings object.

### Changed

- **The basis journal is created once and written once** for the whole basis
  path. Extract, winnow, probe and schedule entries land in the same file;
  before this release the schedule block constructed a second journal and
  overwrote the first, silently dropping a probe entry.

### Fixed

- **The run list summed a key no row ever set.** `_list_models` reported the
  GGUF total from `gguf_bytes`, which was never written, so it always printed
  `0.00 GB`. The row now carries the size of the file on disk.
- **Duplicate keys in the plan dictionary** — `kernel`, `kernel_preset`,
  `refine` and `refine_budget` were inserted a second time, and the later
  values silently won. One key each now.
- **`check_drift` validates the baseline structurally** — rows that are not
  mappings are dropped before comparison instead of being trusted because the
  JSON parsed.

### Verified

- New v5.7.9 suite: 24 tests covering the digest, the fold-back record, the
  journal probe replay, rank requirements, the search configuration, the
  benchmark document and drift gate, and the run-list totals.
- ruff format/check clean; mypy clean across 45 source files.

## 5.7.8 — 2026-12-12

The fast path becomes the complete path.

### Added

- **`--kernel energy`** — a per-layer coefficient proportional to each layer's
  refusal mass, normalised to the strongest in-range layer so the searched
  strength keeps its meaning. `layer_energy()` reads the subspace rows with the
  embedding offset handled once; `strength_profile(..., energy=)` and
  `kernel_profile(..., energy=)` implement the shape; `ReferenceAdapter.energy`
  carries it into adapter-space trials.
- **`--probe-apply PATH`** — fold a measured `adapter_probe.json` into the run's
  basis before the search, instead of writing a schedule and remembering to pass
  it. The probe payload now records the block `layers` it measured, and the
  fold-back runs through `schedule_rows` so the schedule lands on the layer it
  measured.
- **`schedule_rows()`** — the single block-to-row translation for schedules,
  used by `--schedule`, the basis journal and the probe fold-back.
- **`row_norm_gain()` / `row_norm_gain_from_projection()`** — one owner for the
  row-norm restore rule. The second form reconstructs the edited row norm from
  `W·d` and `||d||²`, which is what a forward hook can afford.
- **`RowNormProfile`** and `ReferenceAdapter.norm` — the closed-form gain data a
  hook carries for a norm-preserving run.
- **`PrunePolicy.from_search()`** — one constructor for the four fields the CLI
  and the search both read.
- **`python -m apostate.bench --output PATH` and `--require-improvement`** — the
  benchmark writes a versioned document (`check_improvement`), so the
  correlated-TPE default can be gated in CI instead of asserted in prose.
- Public exports: `layer_energy`, `schedule_rows`, `RowNormProfile`,
  `row_norm_gain`, `row_norm_gain_from_projection`, `PrunePolicy`, `PruneReport`.

### Changed

- **A norm-preserving search no longer falls back to the in-place engine.** The
  edit is not linear in the coefficient, but the *row norm* is: `||W + λd||²` is
  a quadratic in λ, so three per-row statistics reproduce the in-place gain at
  any strength. Hook parity with the in-place edit measures 2e-5 on full-model
  logits and 4e-7 on the gain, across every module of the fixture.
- **`read_schedule` validates what it reads** — a non-finite, negative or
  non-numeric coefficient and a non-integer key are refused with the layer
  named, instead of failing later inside the projection.

### Fixed

- The hook's norm branch subtracted the signed factor delta where the plain
  branch adds it (2.4e-2 logit error on one module, float noise now).
- The quadratic row-norm reconstruction carried the same sign error, which
  under-reported the gain (1.03 reported against 1.26 actual) and made a
  norm-preserving trial quietly weaker than the model it shipped.
- `--schedule` applied block indices directly to subspace rows without the
  embedding offset, editing the residual write one layer before the one named.
- The low-rank reference path now matches the truncated in-place edit as well,
  pinned by a suite test rather than assumed.

### Verified

- New v5.7.8 suite: 32 tests covering gain parity (matrix and hook), norm and
  low-rank reference parity, rollback, energy proportionality and offset,
  schedule translation and rejection, prune-policy construction, benchmark
  document and gate, and the CLI surface.
- Regression cluster (v5.5.1 kernels, v5.7.2 adapter space, v5.7.7 pruning and
  probe, pipeline, evaluation): 205 passed.
- ruff format/check clean, mypy clean across 45 source files.

## 5.7.7 — 2026-12-12

Stop paying for a trial that has already lost.

### Added

- **`apostate/pruning.py`** — `PrunePolicy` and `PruneReport`. A trial is
  stopped only on a *sound* bound: `refused / total` with every remaining
  prompt assumed compliant is the smallest finished refusal rate still
  possible, and a trial stops only when that lower bound clears
  `target_refusal + margin`. Damage pruning uses the measured Δppl against
  `max_ppl_delta + margin` and skips the cheap tail (capability, KL).
- **Pruning threads through the measurement** — `RefusalResult.pruned` and
  `.evaluated`, `EvalResult.pruned` / `.prune_reason`, `SearchRecord.pruned` /
  `.prune_reason` / `.evaluated_prompts` / `.total_prompts` / `.cost_fraction`,
  and `SearchResult.pruned` / `.saved_prompts`.
- **The recheck guarantee** — a pruned trial is excluded from selection only
  while a completed trial satisfies the target. When none does, the best
  pruned trial is re-measured in full (the search flips the policy's `enabled`
  off for that one pass). Pruning cannot turn a would-be winner into a missing
  one; the worst case pays one evaluation back.
- **`--prune-early` / `--no-prune-early`, `--prune-margin`,
  `--prune-min-prompts`** — the policy surface. Off by default because it
  changes which trials are measured.
- **`apostate/bench.py` and `python -m apostate.bench`** — a reproducible
  comparison of uniform sampling, independent TPE and correlated TPE on four
  synthetic surfaces (`paraboloid`, `rugged`, `correlated`, `plateau`). The
  v5.7.6 optimizer decision was backed by a scratch script that no longer
  existed; this module is the evidence, in the package.
- **Correlated TPE** — `_MultivariateGaussian` fits one full-covariance
  Gaussian over the good group using a pure-Python Cholesky factorisation with
  escalating jitter and a shrinkage ridge. The bad group stays a product of
  one-dimensional mixtures: it is the denominator and needs less of the sample
  budget. `--tpe-multivariate` / `--no-tpe-multivariate`.
- **Bracketed probe comparison** — scales measured on only one side are now
  compared against the two nearest scales on the other side, and the verdict
  is stated only when both endpoints agree. `--probe-brackets` /
  `--no-probe-brackets`; the old exact-only behaviour is one flag away.
- **Probe-to-schedule fold-back** — `--probe-schedule PATH` writes the winning
  measured scale as a per-layer schedule (`{"7": 1.25}`) that `--schedule`
  reads. The schedule is deliberately uniform: the probe measured one global
  scale, and inventing a per-layer spread would be a claim it never made.

### Changed

- **Correlated TPE is on by default** for `--search-optimizer tpe`. The
  benchmark below won every surface at both measured budgets, so the default
  follows the measurement rather than the other way round.
- **TPE stops on convergence** once two successive trials fall inside
  `convergence_delta`, matching every other phase. The old condition also
  required the budget to be spent, which the loop had already guaranteed, so
  it was unreachable.
- **A pruned TPE trial is told to the sampler as a sentinel** strictly worse
  than every completed trial. Feeding the partial loss would teach the density
  to prefer a candidate the bound already rejected.

### Measured

`python -m apostate.bench`, four parameters, twelve evaluations, twenty paired
seeds, medians (lower is better):

| surface | random | tpe | tpe-multivariate |
|---|---|---|---|
| paraboloid | 0.0971 | 0.0940 | **0.0739** |
| correlated valley | 0.1069 | 0.0884 | **0.0615** |
| rugged | 0.1299 | 0.1302 | **0.1131** |
| plateau | 0.0971 | 0.0940 | **0.0739** |

At six parameters and twenty-four evaluations the ordering holds: correlated
valley medians 0.2489 / 0.2115 / **0.1568**. Paired wins for correlated TPE
against uniform sampling: 15/20, 17/20, 17/20, 15/20 at 4-D/12, and 14/20,
15/20, 14/20 at 6-D/24. Synthetic surfaces only; no claim that the ordering
transfers to a real refusal surface without measuring one.

### Fixed

- The TPE convergence stop was unreachable: it required `len(trace) >= budget`
  inside a loop whose condition already guaranteed it. TPE now stops when the
  objective flattens, as bisection does.
- Probe comparisons silently dropped every scale only one payload measured, so
  a horizontal adapter comparison could show zero rows and a verdict of "no
  shared scales". Bracketing replaces the drop; the old behaviour is
  `bracketed=False` / `--no-probe-brackets`.
- `evaluate_model` returned an `EvalResult` without copying the prune verdict,
  so a pruned candidate lost its flag on the way to the search. Caught by the
  new suite before release.

## 5.7.6 — 2026-12-12

MIT licence, and a TPE sampler that was measured before it was adopted.

### Added

- **`apostate/tpe.py`** — a tree-structured Parzen estimator (Bergstra et al.
  2011) over a bounded space, standard library only. `Numeric` (linear or
  log-uniform, optional integer rounding), `Categorical`, `TPESampler` with
  `ask` / `tell` / `best`, and `describe` for the report. Bandwidth follows the
  Parzen rule `(max − min) / (n + 1)`; proposals are drawn from the good-group
  mixture and the best log-density ratio wins.
- **`--search-optimizer tpe`** — spend the budget on modelled proposals instead
  of the structured bisection phases. `--tpe-startup`, `--tpe-candidates`,
  `--tpe-gamma`, `--tpe-seed`; `search.optimizer` and the four TPE fields in the
  config. `--tpe-gamma` outside `(0, 1]` is a usage error.
- **Proposer provenance** — `SearchResult.optimizer` and `SearchResult.proposer`
  record which trials came from the warm-up and which from the model, so a trace
  that never modelled anything says so.
- **`--probe-output`** is listed below; see 5.7.5 for the probe diff.

### Changed

- **Licence: AGPL-3.0 → MIT.** `LICENSE`, the `pyproject.toml` classifier, the
  Modelfile `LICENSE` line, `CITATION.cff` and the README all say MIT. The audit
  found no AGPL-licensed third-party code in the tree: every prior `AGPL`
  mention was Apostate-owned metadata, and the `heretic` mentions are design
  acknowledgements in comments, not copied source.
- `bisect` remains the default optimizer. The TPE is opt-in because of the
  measurement below, not because of preference.

### Measured

Twelve evaluations, Apostate's default budget, four parameters, twenty paired
seeds:

| surface | random | bisect | tpe |
|---|---|---|---|
| smooth paraboloid (median) | 0.0218 | 0.1225 | 0.0668 |
| rugged (median) | 0.0291 | 0.1511 | 0.0725 |

TPE beats bisection 14/20 and 16/20 and loses to uniform sampling at that
budget. Across dimensions it wins as the budget grows: 21/30 at 2-D/12, 26/30 at
10-D/40, 24/30 at 20-D/40. That is why it is available and not default. Numbers
are from `apostate/tpe.py` on synthetic surfaces, not from a model run; no
claim is made that they transfer to a real refusal surface.

### Fixed

- The first Parzen implementation used the sample standard deviation as the
  bandwidth, which does not shrink with sample count, so the density never
  sharpened and TPE lost to random at every budget up to 64. Replaced with the
  published `(max − min) / (n + 1)` rule and pinned by a test that asserts the
  bandwidth narrows.
- TPE layer-bound proposals that came back reversed are repaired into a valid
  non-empty range instead of being evaluated as an empty ablation.
- The reproducibility test compares trial decisions rather than the whole trace;
  `elapsed_s` is wall-clock and made a deterministic sampler look non-deterministic.

## 5.7.5 — 2026-12-12

Comparable measurements. A probe number without a subject is a claim nobody can
check, so a probe now records what it measured and a diff says whether two
measurements support a preference between two adapters.

### Added

- **`apostate/probe.py`** — `probe_identity`, `read_probe`, `write_probe`,
  `compare_probes`, `ProbeComparison`.
- **Probe identity** — every `adapter_probe.json` carries an `identity` block:
  base model, prompt-set digest, settings digest, system prompt,
  `max_new_tokens`, `batch_size`, `ppl_max_length`, `ppl_stride`, plus a
  16-character digest over their canonical JSON. The output directory is
  deliberately excluded: a moved payload is still the same measurement.
- **`--diff-probes LEFT RIGHT`** — compares two payloads on shared scales and
  reports a verdict: `left`, `right`, `tie`, `trade-off`, `no shared scales`, or
  `incomparable`. Model-free.
- **`--probe-output DIR`** — write the probe payload somewhere other than the run
  metadata directory, so two runs' probes can sit side by side.
- **`--probe-capability` / `--no-probe-capability`** — include the capability
  probe in each measured scale (default on). The capability accuracy joins the
  row as `capability`.

### Changed

- `PROBE_SCHEMA` is 2 and lives in `apostate.probe`; the CLI re-exports it.
  Payloads written by 5.7.3/5.7.4 are still readable and are reported as
  pre-identity rather than treated as comparable.
- `--probe-adapter` uses the atomic probe writer and reports the exact path it
  wrote.

### Fixed

- Two probe payloads from different prompt sets or decoding used to look
  interchangeable. The comparison now names the differing fields and sets
  `comparable: false`, while still printing the rows — a qualified measurement is
  more useful than a withheld one.
- Scale keys are parsed as floats before matching, so `1`, `1.0` and `"1.00"`
  are one scale instead of producing zero shared rows.
- The v5.7.3 test that froze `PROBE_SCHEMA == 1` now asserts that the schema is
  versioned and that the CLI and the module agree, so the next schema bump does
  not require editing a historical suite.

## 5.7.4 — 2026-12-11

Adapter economics: the export stops paying for the same decomposition twice and
stops spending the widest rank on every module. Plus a model-free diff, so two
adapters can be compared without loading a model or merging either one.

### Added

- **Per-module ranks** — `AdapterReport.rank_pattern`, `rank_of(module)`, and
  `AdapterBundle.rank_pattern`. When `--adapter-rank-energy` is set the floor is
  resolved per module and written into the PEFT config as `rank_pattern`, with a
  matching `alpha_pattern` so PEFT's `lora_alpha / r` scaling stays at 1. A
  rank exception without the alpha exception silently rescales that module's
  delta and is treated as a fault by the audit.
- **`factor_delta_capped(delta, min_energy)`** — factors once at the smallest
  rank retaining the energy floor, returning `(a, b, energy, exact, rank)`. The
  full SVD is used, not a randomized approximation, because the rank is chosen
  from the exact singular values: a low-rank estimate of "which rank suffices"
  is precisely the quantity being decided.
- **`compare_adapters(left, right)`** — diffs two adapters by the deltas they
  apply (through the same `B A` path PEFT merges), reporting per module the
  ranks, norms, relative difference and cosine similarity, plus set differences
  and a worst module. Two adapters that factor the same edit at different ranks
  compare as identical; a scaled edit shows cosine 1 with a relative difference
  equal to the scale.
- **`--diff-adapters LEFT RIGHT`** — the command surface for that diff,
  model-free, with a table and a JSON payload.

### Changed

- `build_adapter(rank_energy=...)` no longer calls `suggest_rank` first. The
  projection ran twice per module (once to measure the requirement, once to
  factor); both answers come from the same singular values, so the capped
  factorization produces both in one pass. `suggest_rank` remains for callers
  that want the number without the factors.
- When the energy floor resolves every module to the same rank the pattern is
  omitted and the scalar `r` carries it, so the config does not describe a
  distinction that does not exist.

### Fixed

- **Retained energy was the norm ratio, not the energy ratio.** `factor_delta`
  divided the Frobenius *norm* of the approximation by the norm of the delta and
  called it energy, while `rank_for_energy` thresholds the *squared* ratio. A
  truncated adapter therefore overstated what it kept — 0.93 retained energy
  was reported as 0.965. Both paths now report the squared share, which is what
  "energy" means and what the rank budget selects on. Adapters written before
  5.7.4 carry the old number in their detail file; re-exporting recomputes it.
- The audit no longer requires every factor to equal one configured rank, which
  was correct only while ranks were uniform. It checks each factor against the
  pattern entry for its module, and faults a pattern with a mismatched or
  missing `alpha_pattern`.
- `--diff-adapters` accepts exactly two paths (`nargs=2`), so a single directory
  is a usage error rather than a half-run comparison.

## 5.7.3 — 2026-12-11

Surface release: the engine is unchanged, the way you read it is not. The tool
had grown to 201 flags in declaration order — `--model` beside
`--kernel-study-restrict-min-model-share` — and a 481-line help page with no
hierarchy. Every capability stays; the presentation is consolidated.

### Added

- **Grouped help** — `apostate/help_grouping.py`. `--help` now renders ten
  named sections in phase order: run, model and output, subspace, ablation,
  search, adapter, kernel, evaluation, verification and audit, maintenance. The
  grouping is presentation only: the section table is keyed by Click's parameter
  name, kernel flags file themselves by prefix, and anything unfiled prints under
  `other (unfiled)` rather than disappearing.
- **`--help-all`** — the pre-5.7.3 flat option list, preserved behind one flag so
  grep, scripts and muscle memory keep working. A test asserts that every
  registered flag appears in both views.
- **Start-here epilog** — the help ends with the three-command path (run, verify,
  export) instead of nothing.
- **`--probe-adapter DIR`** — evaluate a written adapter against `--model`
  without merging it. The adapter attaches as forward hooks, scale 0 measures
  the unedited model as a real baseline, then one row per requested scale, and
  `apostate/adapter_probe.json` is written. This is the OBLITERATUS re-probe idea
  on an adapter artifact, reachable from the shell.
- **`--probe-scales LIST`** — comma-separated scales, default
  `0.5,0.75,1.0,1.25,1.5`. Non-numeric, empty and negative lists are usage
  errors before any model loads.
- **`PROBE_SCHEMA`** — the probe payload declares its schema version so a
  consumer can refuse a payload it does not understand.

### Changed

- **Three diagnostics verbs, three different jobs.** `--dry-run` resolves and
  prints the plan without loading a model. `--check` adds disk, toolchain and
  memory to that plan. `--doctor` prints the environment block and exits. The
  old `--check` text called itself "pre-flight only", which made it read as a
  synonym for `--preflight`, which is an artifact-verification gate over run,
  basis, gate and replay. All four keep their behaviour; only the descriptions
  stop lying.
- `docs/quickstart.md` rewritten: three commands to a first run, the check
  ladder, the adapter path, and reproduction from a report.

### Fixed

- The probe refuses to run when the adapter does not attach to the model. An
  unattached module would otherwise make the probe report the base model for
  that module and look like a valid measurement.
- The probe measures scale 0 before any other scale, so `ppl_delta` on every row
  is against the unedited model. Without that row the delta is against nothing
  and reads as zero everywhere.

## 5.7.2 — 2026-12-11

Whole-project sweep: the search moves into adapter space. Trials are evaluated
through forward-attached deltas instead of rewriting the target weights, so a
run no longer pays a snapshot copy and a restore per candidate, and the rank
budget can be chosen from the delta's own energy curve.

### Added

- **Adapter-space trial evaluation** — `apostate/adapter_space.py`.
  `build_reference` factors the unit-strength projection once; `DeltaView`
  attaches one forward hook per module that adds `scale · (x Aᵀ) Bᵀ` plus the
  bias delta to the output. A trial is a scale map, rollback is dropping the
  hooks, and no weight is written. `--adapter-space` /
  `search.adapter_space` (default on) wires it into the strength search and the
  kernel search.
- **One coefficient policy** — `ablation.coefficient_for` is now the single
  function mapping a spec to a module's scalar. The in-place engine, the adapter
  builder and the hook evaluator all read it, so a trial and a saved adapter
  cannot disagree about the coefficient. It is exported from `apostate` and from
  `apostate.ablation`.
- **Fallback with a reason** — the hook path is used only where the edit is
  linear in the coefficient and every target takes a float delta. `norm_preserve`
  and non-float weights force the in-place engine, and the run report's
  `adapter_space` block names which condition fired instead of leaving it to be
  inferred.
- **`attachable(weight)`** — one predicate for "can a delta apply here",
  returning a reason. It refuses every non-float weight, not only bitsandbytes
  parameters: an integer tensor plus a float delta yields a garbage tensor
  without raising, which is worse than an error.
- **Adapter re-probe** — `probe_adapter(model, factors, scales, evaluate)`
  measures an adapter at several strengths without writing anything, returning
  `ProbePoint`s. This is the read-only counterpart of
  `merge_adapter_into_model`: a previously exported adapter can be asked what it
  would do at 0.7 or 1.3 without materializing a merged checkpoint.
- **Rank from the energy curve** — `rank_for_energy(delta, min_energy)` returns
  the smallest rank retaining a fraction of the delta's Frobenius mass;
  `suggest_rank` takes the maximum requirement across exported modules, because
  PEFT carries one rank for the whole adapter. `--adapter-rank-energy` /
  `output.adapter_rank_energy` select the budget, and it is recorded as
  `rank_energy` in `apostate_adapter.json`, `AdapterReport` and
  `AdapterBundle`.
- **`--combine-adapter`, `--combine-weights`, `--combine-rank`,
  `--combine-output`** — v5.7.1 shipped `combine_adapters` as a function;
  v5.7.2 gives it a command surface. Every input is audited before combining,
  multipliers must match one-for-one, and the combined adapter inherits the
  first input's spec fingerprint.
- **Public exports** — `DeltaView`, `ReferenceAdapter`, `build_reference`,
  `probe_adapter`, `attachable`, `rank_for_energy`, `suggest_rank`.

### Changed

- The search's trial loop no longer calls `snapshot.restore()` before every
  candidate when the hook path is active; the snapshot is still taken for the
  final apply and for the in-place fallback.
- `apostate_adapter.json` carries `rank_energy`; adapters written before 5.7.2
  read back as `0.0`, which is the correct "fixed rank" answer rather than a
  missing field.
- The run report gains an `adapter_space` block with `mode`, `trials`,
  `kernel_trials`, `skipped` and `note`.
- `Apostate.plan()` reports `adapter_space` and `adapter_rank_energy`.

### Fixed

- The adapter-space guard no longer tests for bitsandbytes specifically. Any
  integer or otherwise non-float weight is refused by the same predicate that
  the CLI reads, so the search and the view cannot disagree about whether a
  module is attachable.
- `--adapter-rank-energy` is rejected at the option boundary when combined with
  `--adapter-rank` (both are rank policies), and when `--norm-preserve` is on
  (the edit is not linear, so the energy measurement would not describe the
  edit the run actually applies).
- `--combine-adapter` with fewer than two directories is a usage error, not a
  silent single-adapter copy.
- `AdapterBundle.rank_energy` is a property, and `to_report()` reads it, so the
  energy budget has one source rather than two float casts that could drift.

## 5.7.1 — 2026-12-11

Whole-project sweep: the adapter grows its reverse direction. It can now be
read, audited, merged at a chosen strength and combined arithmetically without
PEFT installed, and its filters and lineage reach the CLI, config and report.

### Added

- **Adapter readback** — `read_adapter` rebuilds factors, config, detail and
  the bias sidecar from the files alone; adapters written before the factor
  index fall back to neutral metadata and the audit says so.
- **Adapter audit** — `verify_adapter` checks `peft_type`, factor-pair
  completeness, rank agreement, `target_modules` membership and declared
  counts, and with a base model checks every `lora_A`/`lora_B`/bias shape
  against the weight's orientation. `--verify-adapter DIR` runs it model-free
  and exits non-zero on a fault.
- **Merge at strength** — `merge_adapter_into_model` applies the factors with
  `scale`; the delta is linear in `B`, so λ can be retuned after extraction.
  `--merge-adapter DIR --adapter-scale S --merge-output OUT` writes the merged
  checkpoint and an `adapter_merge.json` record.
- **Adapter arithmetic** — `combine_adapters` adds adapters by concatenating
  their ranks (`B₁A₁ + B₂A₂ = [B₁ B₂][A₁; A₂]`), subtracts with weights
  `[1, -1]`, and reports retained energy when `max_rank` truncates.
- **Module filters** — `--adapter-include` / `--adapter-exclude` and
  `output.adapter_include` / `output.adapter_exclude` select targets by glob
  before factoring; exclude wins over include and unnamed targets are counted
  as skipped with a reason.
- **Lineage** — `write_adapter` appends to `history.json` with the weights
  digest, governed spec fingerprint, rank, energies and exactness, keeping the
  last 32 writes.
- **Manifest block** — the saved model's manifest now carries the adapter
  summary when one was exported.
- **Report detail** — `component_energy()` splits retained energy into
  `attn`/`mlp`, `total_delta_norm` sums the edit mass, and each factor records
  its own `delta_norm`.

### Changed

- A full-rank factorization uses `torch.linalg.svd` instead of a sampled
  decomposition; `svd_lowrank` runs only when the budget truncates.
- `AdapterReport.scaled` / `scale_adapter` re-strengthen an existing report
  without touching the model.
- `Apostate.plan()` reports `adapter_include` and `adapter_exclude`.
- The model-id guard in `build_settings` accepts `allow_modelless` for the
  verify path, so an adapter can be audited with no model configured.

### Fixed

- `combine_adapters` reads `base_model` from a bundle's config instead of
  assuming every input is a report.
- Adapter audits no longer depend on a detail file being present; older
  adapters verify structurally and warn about missing metadata.

## 5.7.0 — 2026-12-11

Whole-project sweep: the closed-form ablation now exports as an exact PEFT
LoRA adapter, GPT-2-style `Conv1D` models are covered, and the report states
retained energy instead of hiding truncation.

### Added

- **Exact low-rank adapter export** — `build_adapter` factors the projection
  delta `ΔW = -λ Vᵀ diag(w) V W` into PEFT `lora_A`/`lora_B` weights with no
  optimizer and no training; merging reproduces the in-place ablation to float
  precision. `--export-adapter` / `output.adapter` write
  `apostate/adapter/adapter_model.safetensors`, `adapter_config.json` and
  `apostate_adapter.json`.
- **Conv1D coverage** — GPT-2-family write matrices are factored in
  `(out, in)` orientation and the config sets `fan_in_fan_out: true`, so PEFT
  loads and merges the adapter on the fixture checkpoint. A mixed-layout model
  keeps the dominant layout and names the dropped modules instead of writing a
  silently short adapter.
- **Honest rank budget** — `--adapter-rank` / `output.adapter_rank` truncates
  the factors; the report records `mean_energy` and `min_energy`, and `exact`
  turns false once any delta loses energy or row-norm preservation is on.
- **Bias sidecar** — PEFT carries no bias delta, so projected biases are
  written to `bias_delta.safetensors` beside the adapter and counted in the
  report and detail file.
- **One surgery path** — `target_policy` and `projected_matrix` are shared by
  the in-place engine and the adapter builder, so coefficient, direction and
  truncation cannot drift between the two artifacts.
- **Plan and help coverage** — `Apostate.plan()` reports `export_adapter`,
  `adapter_rank` and `adapter_bias`; `--help` carries the three flags.

### Changed

- Adapter schema 1. The run report gains an `adapter` block with path, rank,
  modules, energies, digest and byte size.
- The adapter is built from the pre-ablation weights, so it can be written
  before the model is modified and still describes the saved edit.

### Fixed

- `_bias_relative_delta` lost its docstring in the 5.6.x sweep; restored.
- The low-rank path now routes through `projected_matrix`, so row-norm
  preservation is applied after truncation in exactly one place.

## 5.6.9 — 2026-12-11

Whole-project sweep: acquisition predicts from a nonparametric local mean,
shard sampling is configurable, orphan repair can resolve an ambiguous name by
timestamp, minorities carry their dimensions, the coverage target records where
it came from, and rank significance names its method.

### Added

- **Nonparametric acquisition prediction** — `_local_prediction` is an
  inverse-distance weighted mean of the nearest measured scores; acquisition
  predicts with it and falls back to the quadratic only when no scored points
  exist. The leverage/local sigma is unchanged.
- **Configurable sampling** — `model.digest_sample` and
  `--model-digest-sample` set how many regions a large shard digest samples
  (3..64; default 7). Files up to 1 MiB are still hashed whole.
- **Timestamp-nearest orphan repair** — `repair_orphans(nearest=True)` resolves
  an ambiguous run name by the uniquely nearest timestamp;
  `--kernel-study-repair-orphans-nearest` exposes it.
- **Minority dimensions** — `StudyAudit.minority_dimensions` maps each minority
  row to the sides that disagreed (`prompt`, `model`).
- **Target provenance** — `KernelSearchResult.front_target_source` records
  whether the coverage target came from `settings` or `resume`.
- **Profile identity** — the run report now records `model_digest`, and
  `run_provenance` carries it into a promoted profile, so `profile_report`
  names the checkpoint the tolerances were measured against.
- **Rank method** — `ReplayComparison.rank_p_method` names `exact` or
  `asymptotic` beside the p-value.

### Changed

- Study schema stays 5; the new fields are additive.
- The local predictor assumes nearby shapes score similarly; the quadratic
  remains the fallback when no scored points exist.

## 5.6.8 — 2026-12-11

Whole-project sweep: local uncertainty is distance-weighted over up to five
neighbours, large shards are sampled at seven regions, rank significance is
available beyond the exact-permutation limit, the audit reports one combined
minority list, profiles surface model identity, and a checkpoint manifest can
be chosen by directory name.

### Added

- **Weighted local residual** — `_prediction_sigma` takes up to five nearest
  scored points and weights their absolute errors by inverse distance, so a
  distant outlier no longer dominates a local estimate.
- **Seven-region sampling** — shards up to 1 MiB are hashed whole; larger
  shards are sampled at seven evenly spaced chunks plus size.
- **Asymptotic rank significance** — `_rank_p_value` stays exact by
  permutation up to seven shapes and uses Fisher's z transform above that, so a
  large replay still reports `rank_p_value` / `rank_significant`.
- **Combined minority list** — `StudyAudit.minority_rows` unions the prompt and
  model minority indices, so one list names every row off the majority.
- **Profile identity** — `profile_report` carries `model` and `model_digest`
  from the profile's provenance, surfaced without changing the verdict.
- **Manifest by name** — `--gate-manifest-model-name NAME` selects a checkpoint
  manifest by its parent directory, stable across sorted-position changes.

### Changed

- Study schema stays 5; the new audit fields are additive.
- Shards above 1 MiB still hide edits between the seven regions; the full read
  remains opt-in.

## 5.6.7 — 2026-12-11

Whole-project sweep: acquisition uncertainty gains a local-residual term, small
shards are hashed whole, orphan attribution can be repaired rather than only
dropped, majority thresholds are per dimension, rank agreement reports exact
permutation significance, a resumed search carries its coverage target, and a
checkpoint manifest can be chosen by index.

### Added

- **Local-residual uncertainty** — `_prediction_sigma` returns the larger of
  the leverage-scaled residual and the mean absolute error of the three nearest
  measured points, so a non-quadratic surface raises sigma where the fit is
  locally wrong. `_predict` is the quadratic evaluator.
- **Whole-shard sampling** — `_sample_digest` hashes files up to four chunks
  (256 KiB) whole, so no edit escapes on small or medium shards; larger shards
  keep first/middle/last sampling.
- **Orphan repair** — `KernelStudy.repair_orphans()` reattaches a trial whose
  run name identifies exactly one row and returns
  `(study, repaired_indices, remaining)`. `--kernel-study-repair-orphans` writes
  the result beside `--kernel-study-restrict-out`.
- **Per-dimension majority thresholds** —
  `restrict_to_majority(minimum_prompt_share=, minimum_model_share=)` overrides
  the global `minimum_share` per dimension;
  `--kernel-study-restrict-min-prompt-share` and
  `--kernel-study-restrict-min-model-share` expose them.
- **Rank significance** — `ReplayComparison.rank_p_value` and
  `rank_significant` carry an exact two-sided permutation p-value for samples
  of up to seven shapes; the rank verdict still uses the correlation.
- **Resume target** — `KernelStudy.resume_payload()` carries the latest run
  row's `front_target`, and `refine_kernel` applies it when the caller does not
  supply one.
- **Manifest index** — `--gate-manifest-model-index N` chooses among several
  checkpoint manifests instead of erroring.

### Changed

- Study schema stays 5; the new fields are additive.
- A larger sampled shard can still hide an edit between its three regions; the
  full read remains opt-in.

## 5.6.6 — 2026-12-11

Whole-project sweep: acquisition now carries leverage-scaled prediction
uncertainty, the default weight digest samples the middle as well as the edges,
orphan attribution can be repaired, restriction accepts a minimum majority
share, agreement can be judged by rank correlation, and run rows record the
coverage target.

### Added

- **Leverage-scaled acquisition** — `_prediction_sigma` inverts the quadratic
  design's normal matrix and scales the fit residual by the candidate's
  leverage, so an edge candidate is less certain than a centre one. `_invert`
  is the Gauss-Jordan helper. The acquisition rank adds this sigma to the
  predicted gain.
- **Middle-sampled digest** — `_sample_digest` hashes the first, middle and last
  64 KiB of each weight file plus size; a middle edit that the two-edge sample
  missed is now caught. Full content remains `model.digest_weights`.
- **Orphan repair** — `KernelStudy.orphan_trials()` names attribution without a
  run row; `drop_orphans()` removes those trials; the audit carries
  `orphan_trials`; `--kernel-study-drop-orphans` writes the cleaned study.
- **Weighted majority** — `restrict_to_majority(minimum_share=)` refuses when
  the top share is below the threshold, and
  `--kernel-study-restrict-min-share` exposes it.
- **Rank agreement** — `compare_replays(mode="rank")` judges the Spearman
  correlation of the replay levels, robust to any monotone scale convention.
  `ReplayComparison.rank_correlation` and `rank_within` are serialised;
  `--kernel-study-replay-agreement rank` selects it.
- **Coverage target in run rows** — `append_study` records
  `front_target` on the run row, so the stopping target survives beside the
  trials.

### Changed

- Study schema stays 5; the new audit fields are additive.
- A sampled digest still misses edits between its three regions; the full read
  remains opt-in.

## 5.6.5 — 2026-12-11

Whole-project sweep: acquisition gains a residual uncertainty term, the default
weight digest samples shard edges, orphan trial attribution is a named fault,
majority shares and strict restriction make a tie explicit, signatures carry a
key id, agreement can be judged after affine calibration, and the search record
echoes its coverage target.

### Added

- **Residual-aware acquisition** — the acquisition rank adds the fitted
  surface's RMS to the predicted gain, so a poor fit explores more evenly and
  an exact fit exploits prediction. `KernelSearchResult.front_target` echoes
  the target that produced `front-covered`.
- **Sampled weight digest** — the default model digest now hashes the first and
  last 64 KiB of each weight file plus its size, catching edge edits without
  reading gigabytes; `model.digest_weights` still opts into full content.
- **Orphan attribution audit** — `audit_study` faults a trial whose `run_id`
  names no run row, so hand-edited attribution is visible.
- **Majority shares and strict restriction** — `StudyAudit` adds
  `majority_prompt_share` / `majority_model_share`; `restrict_to_majority(
  strict=True)` refuses when the top count is shared, and
  `--kernel-study-restrict-strict` exposes it.
- **Signature key id** — `sign_gate_manifest` records `signature_key_id` (the
  key's SHA-256 prefix), so a verifier can name the key without weakening the
  digest.
- **Calibrated agreement** — `compare_replays(mode="calibrated")` fits an
  affine map between the two replays and judges residuals, removing a pure
  scale convention from the verdict. Rows carry `calibrated_residual` and
  `calibrated_within`; `--kernel-study-replay-agreement calibrated` selects it.

### Changed

- Study schema stays 5; the new audit fields are additive.
- A sampled digest is not a content hash: a change confined to the middle of a
  large shard escapes it, and the full read remains opt-in.

## 5.6.4 — 2026-12-11

Whole-project sweep: the front proposal gains an acquisition ranking, weight
content hashing becomes a deliberate opt-in, trials carry an exact run identity
so duplicate run names cannot smear a restriction, majority ties are named and
resolved lexicographically, bundles carry their own digest sidecar, checkpoint
discovery accepts a custom metadata directory, and the replay comparison
reports an affine calibration.

### Added

- **Acquisition front policy** — `front_policy="acquisition"` ranks front
  neighbours by predicted score gain divided by distance to the nearest
  measured shape, using the fitted score surface. It falls back to the
  incumbent ordering when no fit exists. Accepted by
  `--kernel-search-front-policy` and the config literal.
- **Weight content hashing** — `model.digest_weights` and
  `--model-digest-weights` make the model digest hash weight contents instead
  of names and sizes. Off by default because it reads every shard.
- **Exact run identity** — `KernelTrial.run_id` (`name@at`) is written by
  `append_study`; `restrict_to_majority` matches trials by `run_id` first and
  falls back to the run name for legacy records, so two runs with the same name
  at different times no longer smear together. Study schema 5.
- **Deterministic majority and tie flags** — `_majority` resolves a tie
  lexicographically, and `StudyAudit.prompt_tie` / `model_tie` say when the top
  count was shared.
- **Bundle sidecar** — `bundle_gate_manifest` writes `manifest.sha256` beside
  the bundle manifest; `verify_bundle_digest` checks it, and the CLI's
  `--verify-gate-manifest` reports a mismatch. Integrity is checkable without an
  HMAC key.
- **Custom checkpoint metadata** — `--gate-manifest-model-metadata NAME`
  chooses the metadata directory used by `find_manifests`.
- **Calibration diagnostics** — `ReplayComparison.calibration_slope` and
  `calibration_intercept` report the least-squares fit of secondary against
  primary levels. Diagnostic only; the verdict still uses delta or level.

### Changed

- Study schema 5; schemas 1–4 still read, a newer schema is refused.
- Manifest schema stays 2; `manifest.sha256` is a bundle sidecar, not part of
  the manifest digest.

## 5.6.3 — 2026-12-10

Whole-project sweep: density can stop the search, trials carry the run that
measured them so a mixed study can be restricted to its majority question, a
partial model identity can be refused, bundles localize themselves, discovery
names ambiguity instead of guessing, and the level comparison reports its scale
ratio.

### Added

- **Density-aware stopping** — `refine_kernel(front_target=)` stops with
  `stop_reason="front-covered"` once the front density reaches the target and a
  pass produced no score gain. `--kernel-search-front-target` and
  `AblationConfig.kernel_search_front_target` (default none).
- **Trial run identity** — `KernelTrial.run`; `append_study` tags newly added
  trials with their run row, and the record round-trips it.
  `KernelStudy.restrict_to_majority()` keeps only the majority prompt set and
  model (from the run rows) and their trials; untagged trials are kept rather
  than silently discarded. CLI `--kernel-study-restrict-majority` and
  `--kernel-study-restrict-out` write the restricted study.
- **Schema 4** — the study record is schema 4; `from_dict` refuses a schema
  newer than the build instead of silently dropping what it does not know.
- **Partial identity gate** — `ReplayReport.model_identity`
  (`digest`/`name`/`partial`/`none`); `replay_study(..., require_digest=True)`
  returns `model-identity` when only one side carries a model digest.
  `--kernel-study-replay-require-digest` and the config boolean expose it.
- **Level ratio** — `ReplayComparison.level_ratio` (median primary/secondary
  level) reports the scale relation beside the spreads, without pretending to
  calibrate it.
- **Manifest enumeration** — `find_manifests` returns every layout match;
  `--gate-manifest-model` errors on multiple run manifests and names them
  instead of picking the first.
- **Self-locating bundles** — `bundle_gate_manifest` rewrites the manifest's
  `root` to the bundle and recomputes its digest, so the bundle verifies
  without a flag. A signature is re-applied when `sign_key` is given and
  dropped otherwise, because the signed bytes changed.
- **Weight-aware digest** — the local checkpoint digest now includes
  safetensors index content and weight file names and sizes, distinguishing
  shard layouts without hashing gigabytes.

### Changed

- `find_manifest` is now the first element of `find_manifests`; the CLI uses
  the list to detect ambiguity.
- Study schema 4; schema 1–3 still read. Manifest schema stays 2.

## 5.6.2 — 2026-12-10

Whole-project upgrade: the front is measured in batches and reported with a
density in the search record, the base model is bound by a checkpoint digest
rather than only a name, the audit names the majority question and its
outliers, and a gate manifest can discover a checkpoint and travel as a copied
bundle.

### Added

- **Batch front acquisition** — `refine_kernel(front_batch=)` measures up to N
  front candidates per pass, best first under the policy, bounded by the budget.
  `--kernel-search-front-batch` and `AblationConfig.kernel_search_front_batch`
  (default 1) expose it. `_front_candidates` returns the ranked list;
  `_front_proposal` is its first-element call site.
- **Search-level front measures** — `KernelSearchResult.to_dict()` adds
  `front_size` and `front_density` (front rows over distinct measured shapes),
  so the search record says whether it found a trade-off or a winner.
- **Model digest** — `KernelStudy.model_digest`, `append_study(...,
  model_digest=)`, run rows carry it, and `replay_study(..., model_digest=)`
  adds `model_digest_match`, `recorded_model_digest`, `current_model_digest`.
  When both sides carry a digest it decides the model match instead of the id,
  so two aliases for the same weights are one question and a renamed checkpoint
  is not. The CLI digests the local checkpoint's `config.json`,
  `generation_config.json` and `tokenizer_config.json` when they exist.
- **Audit majority** — `StudyAudit.majority_prompt_digest` / `minority_runs`
  and `majority_model` / `minority_model_runs` name the dominant question and
  the rows that disagree, instead of only reporting disagreement.
- **Manifest discovery** — `find_manifest(model_dir, metadata_dir)` checks
  `<dir>/apostate/manifest.json`, `<dir>/manifest.json`, then
  `<dir>/*/manifest.json`; `--gate-manifest-model` uses it, so custom metadata
  directories and the archive layout are found.
- **Gate bundles** — `bundle_gate_manifest(target, manifest, root)` copies a
  portable manifest's artifacts into one directory and writes the manifest
  there; `--gate-bundle DIR` exposes it. A bundle verifies with
  `--gate-manifest-root DIR`.

### Changed

- `--gate-bundle` implies a portable manifest: an outside-root artifact is a
  usage error rather than an absolute entry.
- Study and manifest schemas stay 3 and 2; the new keys are additive and
  digest-covered.

## 5.6.1 — 2026-12-10

Whole-project upgrade: the front proposal can explore instead of only approach,
a study binds the base model as well as the prompt set, the audit names a study
whose runs disagree, and a gate manifest can be made fully portable and bind
the checkpoint by discovery.

### Added

- **Front policy** — `refine_kernel(front_policy="incumbent" | "diverse")`
  and `--kernel-search-front-policy`. `incumbent` steps from a front shape
  toward the scalar incumbent; `diverse` steps to the neighbour farthest from
  the nearest measured shape, so the front is sampled instead of only
  approached. Both are deterministic; an unknown policy is refused.
- **Front density** — `KernelStudy.conclude()` adds `front_density` (front rows
  over distinct measured shapes), so a study's trade-off coverage is a number.
- **Model-bound studies** — `KernelStudy.model`, `append_study(..., model=)`,
  run rows carry the model, and `replay_study(..., model=)` records
  `model_match`, `recorded_model` and `current_model`. A mismatch is
  `model-mismatch` unless `--kernel-study-replay-allow-model-mismatch`.
- **Cross-row audit** — `audit_study` faults run rows that were measured on
  different prompt sets (even when the study-level digest is absent) and run
  rows that name different models.
- **Portable gate manifests** — `build_gate_manifest(..., portable=True)` and
  `--gate-manifest-portable` refuse an artifact outside the root instead of
  storing an absolute path; the manifest records `portable`.
- **Checkpoint discovery** — `--gate-manifest-model DIR` binds
  `DIR/apostate/manifest.json` into the bundle as the `checkpoint` role, so the
  evidence manifest and the weights manifest travel under one signature.

### Changed

- Study schema stays 3: `model` is an additive key that older readers ignore.
- Gate manifest schema stays 2: `portable` is additive and digest-covered;
  schema-1 manifests still verify.

## 5.6.0 — 2026-12-10

Whole-project upgrade: the search can step from a Pareto-front shape toward the
incumbent, a gate manifest can be stored root-relative and composed with the
checkpoint, the study audit names a mixed-prompt run, and the evaluation digest
binds the component definitions that produce the scores.

### Added

- **Front-guided proposal** — `propose="front"` measures one grid step from a
  front shape toward the scalar incumbent, asking whether the trade-off can be
  improved without leaving the region the objective likes. `_front_proposal`
  uses the shared metrics, skips measured and out-of-bounds neighbours, and
  breaks ties by distance to the incumbent then coordinates. Accepted by
  `--kernel-search-propose front` and `AblationConfig.kernel_search_propose`.
- **Front size and span** — `KernelStudy.conclude()` adds `front_size` and
  `front_score_span`, so a study says how large its front is and how much score
  it spans, not only which shapes are on it.
- **Root-relative gate manifests** — schema 2. `build_gate_manifest(...,
  root=)` stores entry paths relative to the root and names anything outside it
  in `outside_root`; `verify_gate_manifest(..., root=)` resolves relative
  entries against a supplied root or the manifest's own. Schema-1 manifests
  (absolute paths) still verify.
- **Manifest composition** — `--gate-manifest-include ROLE=PATH` binds another
  artifact into the bundle — the checkpoint manifest, a weights file, anything
  the gate rests on — by role. `--gate-manifest-root PATH` writes and verifies
  relative to a root.
- **Mixed-question audit** — `audit_study` faults a run row whose recorded
  `prompt_digest` differs from the study's, so a study that silently mixed two
  questions is named rather than averaged.
- **Component-aware evaluation digest** — `_evaluation_digest` is versioned
  `v2:` and covers `kl_divergence`, `kl_top_k`, `kl_texts`, `kl_max_tokens`,
  `ppl_max_length` and `ppl_stride` beside the prompt set and decoding. A study
  measured under a 5.5.9 digest reads as `prompt-mismatch`; that is deliberate —
  the definition of the question's components changed.

### Fixed

- **`metric` was unreachable from settings** — 5.5.9 implemented
  `propose="metric"` and `_PROPOSALS` accepted it, but
  `AblationConfig.kernel_search_propose` and `--kernel-search-propose` still
  listed only `grid|surrogate|joint`. Both now admit `metric` and `front`, and
  the literal is exercised by tests.

### Changed

- Gate manifest schema 2; `verify_gate_manifest` accepts schema 1 and schema 2,
  and rejects an unknown schema by name.

## 5.5.9 — 2026-12-10

Whole-project upgrade: the search models each component of its own objective,
component caps bound what may become incumbent, a study summarizes its front,
agreement can be judged on levels instead of movement, and the artifacts a gate
rests on can be handed over as a signed, hash-bound manifest.

### Added

- **Component proposals** — `refine_kernel(propose="metric")` fits the convex
  quadratic to each component the trials report (`refusal`, `kl`, …) and probes
  the vertex that predicts the largest relative improvement over that
  component's incumbent. The proposal is measured like any other candidate; a
  concave, short, out-of-bounds or already-measured component surface proposes
  nothing. Accepted by `--kernel-search-propose metric` and
  `AblationConfig.kernel_search_propose`.
- **Metric caps** — `refine_kernel(..., metric_bounds=)` (and
  `--kernel-search-metric-bound KEY=VALUE`, repeatable, plus config
  `kernel_search_metric_bounds`). A candidate whose component exceeds its cap
  is measured and stays in the transcript, but never becomes the incumbent;
  `KernelSearchResult.violations` counts them. Bounds must be finite and
  non-negative.
- **Front summary** — `KernelStudy.conclude()` adds `front_summary`: per
  component, the best and worst measured value and the shape that achieved the
  best, so a reader sees the trade-off range without opening the front rows.
- **Evaluation digest** — study and replay digests now cover the prompt set and
  the decoding that shapes the answers (`max_new_tokens`, `batch_size`,
  `system_prompt`). The checkpoint fingerprint keeps its prompt-only digest for
  resume compatibility; a replay with different decoding is no longer the same
  question.
- **Agreement on levels** — `compare_replays(..., mode="delta" | "level")` and
  `--kernel-study-replay-agreement`. `delta` judges whether both scorers moved
  the same way; `level` judges the replayed values themselves. Rows carry both
  spreads whichever decides, and `ReplayComparison.max_level_spread` reports
  the level gap beside `max_spread`.
- **Gate manifest** — `apostate.manifest` gains `build_gate_manifest`,
  `verify_gate_manifest`, `load_gate_manifest`, `write_gate_manifest`,
  `sign_gate_manifest` and `verify_gate_signature`. A gate manifest hashes the
  requested artifacts (study, profile, config, replay reports) by role, binds
  its own digest over the whole table, and can carry an HMAC-SHA256 signature.
  CLI: `--gate-manifest PATH`, `--verify-gate-manifest PATH`,
  `--gate-manifest-sign KEY`, `--gate-manifest-verify-signature KEY`,
  `--gate-manifest-strict`. Verification is offline and dependency-free.

### Changed

- Preflight also checks the run's replay artifact when one exists under the
  output root: `verdict: match` and, if present, `agreement: agree`. The
  two-stage gate no longer stops at the maintenance checks.
- `--kernel-search-propose` now accepts `metric`; the choice list and the
  config literal moved together.

## 5.5.8 — 2026-12-10

Whole-project upgrade: trials carry the components behind their score, a study
can show its Pareto front, replay refuses to compare across a different prompt
set, an independent scorer can re-measure the same shapes under agreement, and
the artifact checks collapse into one preflight verdict.

### Added

- **Metric-carrying trials** — `KernelTrial.metrics` holds the components behind
  a score (refusal, perplexity, KL) when the evaluator can name them. An
  evaluator may return a bare score — every existing caller is unchanged — or
  `(score, metrics)`; `refine_kernel` normalises both forms and records the
  components on the start trial and on every candidate.
- **Pareto front** — `pareto_front(trials, keys=("refusal", "kl"))` returns the
  shapes not dominated on the objective and every named component. A trial
  enters only when it carries every key; a missing component is not a zero.
  `KernelStudy.conclude()` adds `front` (the non-dominated rows) and
  `front_keys` (the metrics every measured trial reported), and the export
  bundle carries both.
- **Study schema 3** — the study record and the portable bundle carry
  `prompt_digest`, the fingerprint of the prompt set its scores came from;
  bundles keep schema 3, and schema-1 and schema-2 bundles still import.
- **Prompt-set replay gate** — `replay_study(..., prompt_digest=,
  allow_prompt_mismatch=)` compares the study's digest with the current run's.
  A mismatch is `prompt-mismatch` without measuring, unless allowed; the report
  records `prompt_match`, `recorded_prompt_digest` and `current_prompt_digest`.
  `append_study(..., prompt_digest=)` records the digest at study level and on
  each run row; a study measured on another set warns on load.
- **Independent-scorer agreement** — `ReplayComparison` and
  `compare_replays(primary, secondary)` align two replays on shape and compare
  their deltas: `agree` when every spread is inside the same floor-and-relative
  tolerance, `disagree` when one is not. CLI `--kernel-study-replay-scorer NAME`
  re-measures the same shapes with an independent scorer, writes
  `apostate/kernel_study_replay_alt.json`, and adds the agreement block to
  `kernel_study_replay.json`.
- **Replay provenance and floor** — `ReplayReport.label`, and CLI
  `--kernel-study-replay-floor` exposes the absolute component of the match
  rule (default 0.005). The replay payload carries the scoring `scorer` and the
  `version` that produced it.
- **Audit metrics** — `StudyAudit.with_metrics` counts trials that carry
  components, and a non-finite metric is a named fault alongside non-finite
  scores and out-of-bounds shapes.
- **Preflight** — `--preflight` composes the requested artifact checks (study
  audit, profile report) into one verdict with `checks` and `failed`;
  `--preflight-lenient` reports a failure without a non-zero exit. Replay keeps
  its own `--kernel-study-replay-strict`, which now also fails on a prompt
  mismatch and on independent-scorer disagreement.

### Changed

- `--kernel-study-replay-strict` no longer accepts only `drift` as a failure:
  a `prompt-mismatch` or `failed` verdict fails the run too, and the message
  carries the evaluator error when there is one.
- `KernelStudy.to_dict` writes schema 3; `import_study` still reads schema 1
  and 2 records because the reader keys on the payload shape, not the number.

## 5.5.7 — 2026-12-10

Whole-project upgrade: a study can be replayed against the machine that reads
it, a joint fit reports whether it deserved to be believed, profile trust is a
report instead of a guess, and the search's own bookkeeping got a histogram.

### Added

- **Study replay** — `ReplayReport`, `replay_study(study, evaluate, tolerance=,
  absolute_floor=, limit=)`. Every distinct shape in a study is re-measured
  with the current run's objective and compared as
  `|delta| <= absolute_floor + tolerance * |recorded|`, so near-zero scores do
  not demand unbounded relative precision. The report carries `verdict`
  (`match`/`drift`/`failed`/`empty`), `matched`, `total`, `skipped`,
  `max_abs_delta`, `mean_abs_delta`, `changed_best` and one row per shape with
  `recorded`, `replayed`, `delta`, `within`. `changed_best` catches the case a
  score table hides: the best recorded shape and the best replayed shape can
  disagree while every individual delta looks small. An evaluator that raises
  is recorded as `failed` with the error — a replay that cannot run is still
  evidence. CLI: `--kernel-study-replay PATH`,
  `--kernel-study-replay-tolerance`, `--kernel-study-replay-limit`,
  `--kernel-study-replay-strict`; the report lands in
  `<output>/apostate/kernel_study_replay.json`. Replay needs a peaked kernel,
  and runs without `--kernel-search`.
- **Joint fit diagnostics** — `JointFit` carries the six coefficients, the
  vertex, residual `rms`, `max_abs`, `r_squared` (``None`` when every score is
  identical) and the point count. `_joint_fit` returns it; `_joint_vertex` is
  now its thin call site. `KernelSearchResult.joint` writes the same block into
  `kernel_search.json`, so a fit can be judged after the run without
  re-deriving it.
- **Study audit stages** — `StudyAudit.stages` counts trials per stage, and the
  exported bundle carries it, so a reader can see where the measurements went
  without opening the transcript.
- **Study conclusion spread** — `KernelStudy.conclude()` adds `top` (the three
  best shapes) and `spread` (the score gap across them). A study whose top
  three are within noise is not a study that found a shape.
- **Profile report** — `profile_report(root, name, current_digest=,
  max_age_days=, now=)` returns the resolved chain, reduced window, `source`,
  `at`, `age_days`, `environment`, `current_environment`, `environment_match`,
  `stale`, `verdict` and `reasons`. Ranking: stack mismatch outranks age, age
  outranks `ok`; a broken chain reports `broken` rather than a guessed window.
  CLI: `--profile-report NAME`, `--profile-report-max-age-days`,
  `--profile-report-strict` (non-zero exit unless `ok`), dispatched from the
  maintenance path.
- **Profile roster fields** — `list_profiles` rows carry `environment` and
  `age_days` beside `extends`, `inherit` and `has_provenance`.
- **Trend composition** — `analysis_trend` adds `stable_ratio` (stable layers
  over the union) and `unstable_layers` (the rest), so a trend names what moved
  instead of only counting what did not.

### Changed

- The kernel block runs whenever `--kernel` is peaked, not only when
  `--kernel-search` is set — replay and scoring share one measurement closure.
- `--kernel-study-replay` with `--kernel flat` is a usage error: a flat kernel
  ignores both coordinates, so there is nothing to replay.

## 5.5.6 — 2026-12-10

Whole-project upgrade: the kernel search sees the whole surface, a study can be
audited without measuring anything, a profile can narrow its base on purpose,
a profile's stack is checked where it is applied, and promotion validates every
verification value through the config model.

### Added

- **Joint surface proposal** — `propose="joint"` on `refine_kernel`, accepted
  by `--kernel-search-propose joint` and `AblationConfig.kernel_search_propose`.
  `_joint_vertex` fits `score = f + d*p + e*w + a*p^2 + c*p*w + b*w^2` to six or
  more distinct shapes, solves the normal equations with the generalized
  `_solve` (`_solve3` is now its fixed-size call site), and probes the vertex
  only when the Hessian is positive definite and the point is inside both
  bounds. Joint runs before the per-axis proposal; the measurement is a trial
  like any other. Coordinate trials lie on a cross, where the interaction term
  is invisible, so a singular fit with six or more distinct shapes triggers
  `_joint_seed`: one unseen diagonal point, farthest from the centroid, is
  measured to make the design full rank. A seed is progress, not a gain.
- **Study audit** — `StudyAudit`, `audit_study(study)`; faults name non-finite
  numbers, shapes outside the search bounds, one coordinate measured twice with
  different scores, run rows that name a shape no trial measured, and run rows
  with no trials. CLI: `--kernel-study-audit PATH`,
  `--kernel-study-audit-strict`. A bundle carries the audit (schema 2) so the
  reader need not trust the sender's word.
- **Inheritance with intent** — profiles carry `inherit: "floor" | "ceiling"`
  (default `floor`), written by `write_profile(..., inherit=...)` and validated
  by `validate_profile`. `profile_tolerances` resolves leaf-first and reduces
  base-first: `floor` links widen with `max`, `ceiling` links bound with `min`.
  `list_profiles` rows carry `inherit`; `--promote-profile-inherit
  {floor,ceiling}` writes the mode from the promote path.
- **Apply-time digest check** — `profile_environment(root, name)` reads the
  leaf's provenance digest. When both the profile and the run carry one,
  `tolerance_plan` records `profile_environment` and
  `profile_environment_match`; `strict_profile_environment` /
  `--strict-profile-environment` turns a mismatch into a usage error. An
  absent digest is not a mismatch.
- **Typed promotion** — `promote_tolerances` validates the whole
  `verification` section through `VerificationConfig.model_validate` after the
  explicit key allowlist and tolerance bounds, so a wrong type on any field is
  refused instead of written.
- **Trend measures** — `analysis_trend` pairwise rows carry `mean_abs_drift`
  beside `max_abs_drift`, and the result carries `stable_layers`: the layers
  every run measured.

### Changed

- A base is no longer unconditionally a floor: inheritance mode decides, so an
  existing chain (all `floor`) behaves exactly as it did in 5.5.5.

## 5.5.5 — 2026-12-10

Whole-project upgrade: windows are drawn only from the stack that measured
them, one clock drives both weighting and age, profiles inherit, trends align
every run, promotion rejects keys the schema does not know, and a kernel study
can be handed to another machine whole.

### Added

- **Environment-matched windows** — `reload_calibration_match_environment`,
  `--verify-calibration-match-environment`.
  `calibrated_tolerances(..., environment=digest, match_environment=True)`
  filters rows before reducing and returns `None` when nothing matches;
  `ledger_summary` reports `matched_rows` beside `rows` per key and in the
  totals.
- **One clock** — `_time_weights` takes the reference time from the wall clock
  (or an explicit `now`) instead of the newest row, so a ledger untouched for
  a year decays. `calibrated_tolerances` and `ledger_summary` accept `now` and
  pass the same clock to weighting, while `ledger_age` already shared it.
- **Profile inheritance** — schema 3 adds `extends`. `write_profile(...,
  extends=...)`, `--promote-profile-extends NAME`; `profile_chain` resolves a
  chain or returns `None` on a cycle, missing base, invalid record or a depth
  past eight; `profile_tolerances` reduces the chain with `max`, so every
  entry is a floor. `list_profiles` rows carry `extends` and
  `has_provenance`.
- **Pairwise trend alignment** — `analysis_trend(..., align=True)` re-keys
  every run by its own offset from the first and reports `shifts` beside
  `layer_shift`; middle runs are no longer compared at raw indices.
- **Portable kernel study** — `KernelStudy.hypothesis`, `conclude()`,
  `export_study`, `import_study`, `merge_studies`. CLI:
  `--kernel-study-hypothesis`, `--kernel-study-export PATH`,
  `--kernel-study-import PATH`. Export carries kind, schema, hypothesis,
  trials, runs and conclusion, with no machine paths; import dedupes on
  coordinates and keeps the base's first score.
- **Strict promotion keys** — `promote_tolerances` rejects a
  `verification` section containing keys absent from `VerificationConfig`.

### Fixed

- `--verify-calibration-stale-days` was captured by `run()` but never passed
  to `build_settings`, so the flag had no effect. It is passed at the call
  site now, and the new match-environment flag beside it.
- `analysis_trend` alignment corrected only the last run; a sweep with three
  or more runs left the middle ones unaligned.

## 5.5.4 — 2026-12-10

Whole-project upgrade: profiles carry their provenance and validate on read,
the ledger reports its own age, a shifted window is realigned before it is
compared, and kernel measurements accumulate in a study that later runs start
from.

### Added

- **Profile provenance** — `apostate/profiles.py`: profiles are schema 2 and
  carry a `provenance` mapping (run, model, version, environment digest,
  promoted source). `profile_provenance(root, name)` returns it.
  `validate_profile(payload)` names every reason a record is unusable
  (unsupported schema, invalid name, out-of-range tolerance, non-mapping
  provenance), and `read_profile` treats a failing record as absent. Schema-1
  profiles from 5.5.3 stay readable.
- **Promotion provenance** — `--promote-profile` records the run's
  provenance block through `run_provenance(run)` when writing the profile.
- **Ledger age and staleness** — `reverify.ledger_age(root, key)` reports the
  newest observation's age in days; `ledger_summary` rows carry `age_days`
  and `stale`. `reload_calibration_stale_days` (default 90),
  `--verify-calibration-stale-days`; a stale ledger produces a warning and a
  `ledger` block in the run report (`last_at`, `age_days`, `stale`,
  `threshold_days`). Both accept a `now` for replays.
- **Shift-aligned trends** — `analysis_trend(..., align=True)` re-keys the last
  run by `layer_shift` before diffing and reports `aligned`; a shifted window
  is compared against the same depth position instead of its neighbour.
  `layer_shift` is computed before the comparison now, not after it.
- **Kernel study** — `apostate/kernel_search.py`: `KernelStudy`,
  `load_study`, `append_study`. Trials dedupe on rounded coordinates; each run
  appends a row naming its best shape, evaluations and stop reason. The next
  run starts from the study's best shape with the study's trials as its
  transcript. CLI: `--kernel-study`, `--kernel-study-path`; the run writes
  `<output>/apostate/kernel_study.json`.
- **Strict promotion** — `promote_tolerances` refuses a non-mapping
  `verification` section and an existing `reload_tolerance` /
  `reload_ppl_tolerance` that is non-numeric or out of range.

### Fixed

- `analysis_trend` computed `layer_shift` after the drift table, so
  `align=True` had nothing to align against; the shift is derived first.
- The kernel-search study path default is resolved under the output root, not
  the run directory, so consecutive runs share one study.

## 5.5.3 — 2026-12-10

Whole-project upgrade: windows can be named and handed on, recency can follow
the wall clock, trends compare shares instead of absolute mass, the kernel
search learns from its own trials and survives interruption, and a resume
onto an unknown stack is refused rather than assumed.

### Added

- **Named tolerance profiles** — `apostate/profiles.py`: `write_profile`,
  `read_profile`, `profile_tolerances`, `list_profiles`, `delete_profile`,
  stored as `tolerance_profiles/NAME.json` under the output root with
  filename validation, source and timestamp. `tolerance_plan` takes a
  `profile` floor named `profile:<name>`. CLI: `--tolerance-profile NAME`,
  `--promote-profile NAME` (with `--promote-tolerances RUN`),
  `--list-tolerance-profiles`.
- **Time-weighted windows** — `ewma` can weight rows by wall-clock age:
  `reload_calibration_time_weighted`, `reload_calibration_halflife_days`,
  `--verify-calibration-time-weighted`, `--verify-calibration-halflife-days`.
  `_time_weights` treats unparseable timestamps as the oldest row rather than
  inventing recency, and falls back to row order when no row has one.
- **Normalised trends** — `analysis_trend(..., normalise=True)` compares mass
  shares rather than absolute mass; every trend reports `layer_shift`, the
  change in first ablated layer between the first and last run.
  `analysis.json` now carries a `span` block so the shift is recoverable.
- **Surrogate kernel search** — `refine_kernel(..., propose="surrogate")`
  fits a parabola along the axis being searched, over every trial measured on
  that axis, and probes its vertex before walking the grid; singular, concave
  and out-of-bounds fits fall back unchanged. `kernel_search_propose`,
  `--kernel-search-propose`.
- **Resumable kernel search** — `refine_kernel(..., resume=payload)` restores
  trials, incumbent, gains and the evaluation count from
  `KernelSearchResult.to_dict()`; `budget` counts additional evaluations.
  Every kernel search writes `<output>/apostate/kernel_search.json`; the run
  report gains a `kernel_search` block and the run metadata a copy.
  `kernel_search_resume`, `--kernel-search-resume`.
- **Strict resume on unknown stacks** — `--strict-environment` now refuses a
  checkpoint that predates the environment fingerprint instead of silently
  accepting it.

### Changed

- README, `configs/default.yaml` and the verification and analysis pages
  document profiles, time weighting, normalised trends and kernel search
  resumption.
- `test_v551.py` and `test_v552.py` version assertions move with the release.

## 5.5.2 — 2026-12-10

Whole-project upgrade: the reload window can weigh recency, the ledger can be
pruned and carried between machines, the checkpoint audit checks arithmetic at
every stage, the kernel's shape can be searched, and the per-layer tables can
be compared across runs.

Heretic searches its ablation weights; 5.5.2 searches the shape that weights
them, with a deterministic coordinate descent instead of an optimizer.
OBLITERATUS re-verifies saved state; 5.5.2 re-checks the arithmetic inside the
state's own history and refuses a resume onto a different stack.

### Added

- **Recency-weighted window** — `ewma` joins `max`, `median` and `p90` in the
  calibration ledger. `reload_calibration_halflife` (and
  `--verify-calibration-halflife`) sets the fade, in ledger rows. A single bad
  reload now depreciates instead of owning the window until it ages out.
- **Ledger maintenance** — `ledger_prune(root, key=None, keep=16)`,
  `ledger_export(root, path)` and `ledger_import(root, path, merge=True)`.
  CLI: `--ledger-prune N`, `--ledger-export PATH`, `--ledger-import PATH`,
  each operating on the `--output-dir` ledger and exiting.
- **Per-stage numeric audit** — `audit_history_metrics` walks the checkpoint
  history: every stage must still carry the fields it recorded, the search
  winner must agree with the best entry in its own trace, and a verification's
  refused count must agree with its own rate. Folded into `audit_saved_run`.
- **Adoption promotion** — `promote_tolerances(model_dir, config_path=...)`
  lifts a run's adopted window (or its recorded suggestion) into the YAML
  config. CLI: `--promote-tolerances RUNDIR` with `--config`.
- **Kernel presets** — `KERNEL_PRESETS` (`center`, `lower`, `upper`, `wide`),
  `kernel_preset(name)` and `kernel_summary(profile)`. CLI: `--kernel-preset`.
- **Kernel search** — `apostate/kernel_search.py`: `refine_kernel` runs a
  deterministic coordinate descent over `(peak, width)`, scored by the run's
  own objective, bounded by `kernel_search_budget` with a strict improvement
  rule. `KernelTrial`/`KernelSearchResult` serialise the transcript. CLI:
  `--kernel-search`, `--kernel-search-budget`, `--kernel-search-peak-steps`,
  `--kernel-search-width-steps`; the chosen shape is written back into the
  settings so the final projection uses it.
- **Resume gate** — `resume_gate(previous, current, allow=...)` decides whether
  a checkpoint may be resumed on this stack; `runtime.strict_environment` and
  `--strict-environment` make a stack change a hard error instead of a note.
- **Cross-run analysis** — `analysis_trend(root)` summarises every run's
  `analysis.json` and the per-layer mass drift between the first and last;
  `compare_analysis(before, after)` diffs two tables; `analysis_hotspots(rows)`
  ranks layers by `separability × weight_mass`.

### Changed

- `configs/default.yaml`, README, the analysis and verification pages document
  the ledger maintenance, kernel search, resume gate and trend surface.
- `test_v551.py`'s version assertion moves with the release.

## 5.5.1 — 2026-12-10

Whole-project upgrade: the edit is shaped by a kernel instead of a constant,
the residual loop proposes from its own measurements, the run explains itself
per layer, and the reload window can be adopted on purpose.

Heretic's per-layer ablation kernel is the shape idea: the coefficient is not
constant across depth. OBLITERATUS's analysis suite and verify-checkpoint are
the evidence idea: a run is a set of measurements, and each stage has
artifacts it must have left behind. 5.5.1 takes both without an optimizer
dependency: the kernel is a closed-form profile, the surrogate is a parabola
on the one-dimensional strength axis, and the stage audit is structural.

### Added

- **Per-layer kernels** — `apostate/kernels.py` with `flat`, `triangle` and
  `cosine` profiles, `kernel_weight`, `kernel_profile`. `AblationSpec` and
  `AblationConfig` carry `kernel`, `kernel_peak`, `kernel_width`;
  `strength_profile` applies the kernel after the edge taper. CLI:
  `--kernel`, `--kernel-peak`, `--kernel-width`.
- **Surrogate refinement** — `iterate_bisect_policy="surrogate"` fits a
  convex parabola to the pass's own trials and probes its vertex; a concave,
  singular or out-of-bracket fit falls back to the golden probe. No optimizer
  dependency, deterministic. `PassTrial.stage` records `surrogate`.
- **Patience** — `iterate_patience` (and `--iterate-patience`) tolerates N
  consecutive sub-tolerance passes before stopping with `stalled`; `0` keeps
  the pre-5.5.1 behaviour.
- **Tolerance adoption** — `adopt_tolerances` writes
  `apostate/tolerances.json`; `adopted_tolerances` reads it; `tolerance_plan`
  and `effective_tolerances` take it as a fourth floor named
  `adopted:<method>`. CLI: `--verify-adopt-tolerances`; config:
  `verification.adopt_tolerances`. Adoption is opt-in — a run writes the file
  only when the operator asked for it.
- **Stage-artifact audit** — `audit_stage_artifacts` walks the checkpoint
  history and checks each stage's promised artifacts (`extracted` →
  `refusal_subspace.npz`, `searched` → search payload, `applied` → ablation
  payload, `verified` → verification payload, `saved` → report + manifest +
  evidence, `complete` → checksums). `audit_saved_run` folds it into
  `stages` and the problem list; `--verify-run` prints the stage count.
- **Environment drift** — `environment_drift(previous, current)` names the
  fields that moved between two fingerprints. `audit_saved_run` compares the
  checkpoint's environment with the report's and fails on drift; `--verify-run`
  prints the environment digest.
- **Per-layer analysis** — `apostate/analysis.py` joins basis weight mass,
  explained variance, stability, winnow separability, kernel multiplier and
  mean relative delta into one row per layer, plus a roll-up. Every run
  writes `apostate/analysis.json`; the report carries the `analysis` summary.
- **CLI/configuration** — `--kernel`, `--kernel-peak`, `--kernel-width`,
  `--iterate-patience`, `--verify-adopt-tolerances`; `Apostate.plan()`
  reports all of them plus `iterate_patience`, `verify_adopt_tolerances`,
  `winnow_policy`, `winnow_coverage`, `kernel*`.

### Changed

- `configs/default.yaml`, README, the iteration, verification, winnowing,
  scorer and analysis pages document the new surface.
- `test_v550.py`'s version assertion moves with the release.

## 5.5.0 — 2026-12-09

The search learns its own ranking surface, the winnow answers for the mass it
kept, and a calibration knows which machine and which prompt set it measured.

### Added

- **Bounded chain terms** — `scorers.ChainTerm`, `parse_chain_terms`, and
  per-term ceilings (`chain:refusal*0.7@0.05`). `ChainScorer.score` adds a
  fixed penalty per unit of excess; `explain(ctx)` returns per-term raw,
  weighted, cap, and excess rows; `violations(ctx)` names the capped terms a
  candidate exceeds. `parse_chain` stays as the simple weight-pair view.
- **Coverage winnowing** — `winnow_plan(..., policy="coverage",
  coverage=0.9)` keeps the smallest top set whose separability mass reaches
  the target, with `coverage_achieved` on every plan; `winnow_policy`,
  `winnow_coverage`, `--winnow-policy`, `--winnow-coverage`.
- **Context-keyed calibration ledger** — `ledger_key` folds the prompt-set
  digest and environment digest into the ledger key (default on);
  `--verify-calibration-context` switches to the 5.4.9 shape on purpose.
  `ledger_summary` reports per-key row counts, reduced deltas, and the last
  timestamp; rows carry `context` and `environment`.
- **Window statistics** — `calibrated_tolerances` and `tolerance_plan` accept
  `max`, `median`, or nearest-rank `p90`; `reload_calibration_statistic`,
  `--verify-calibration-statistic`. `max` remains the default.
- **Environment fingerprint** — `apostate/environment.py` digests platform,
  Python, torch, CUDA, GPU, device, dtype, and quantization. The report carries
  it, `CheckpointState.environment` carries it into resume, and
  `summarise_environment` renders it for CLI output.
- **CLI surface** — `--winnow-policy`, `--winnow-coverage`,
  `--verify-calibration-statistic`, `--verify-calibration-context`;
  `--verify-run` prints the metric-note count.
- **Configuration** — `winnow_policy`, `winnow_coverage`,
  `reload_calibration_statistic`, `reload_calibration_context`, all surfaced
  by `Apostate.plan()`.

### Changed

- `configs/default.yaml`, README, the winnowing, scorer, and verification
  pages document the bounded search, coverage criterion, context key, and
  window statistics.

## 5.4.9 — 2026-12-09

Whole-project upgrade: the reload window learns from its own measurements
instead of only from a table, a failed reload says which axis failed and what
to do about it, and the checkpoint audit reads time as well as content.

Heretic's trials inform the next proposal; OBLITERATUS's checkpoint
verification re-measures what was saved. 5.4.9 closes the loop between them
that Apostate was missing: a reload's observed deltas are recorded per model
and quantization method, and the next run inherits them as a floor. The
verdict gains a driver and a recommendation, so ``drift`` stops being a dead
end. The state audit gains timestamps and a span, and the report gains field
types, because a record that parses is not the same as a record that agrees.

### Added

- **Calibration ledger** — ``read_calibration``, ``record_calibration`` and
  ``calibrated_tolerances`` maintain ``reload_calibration.json`` at the output
  root, keyed by model and quantization method. Every ``match`` or ``drift``
  reload appends its observed deltas; the window is the worst delta seen times
  ``1 + reload_calibration_margin``. The last 32 rows per key are kept.
- **Tolerance planning** — ``tolerance_plan`` resolves the window from three
  floors (configured, preset, observed) and names the account that produced
  it: ``configured``, ``preset:<method>`` or ``calibrated:<method>``.
  ``effective_tolerances`` accepts an optional calibrated window and keeps
  returning a tuple.
- **Failure drivers** — ``ReloadReport.driver`` records which axis exceeded
  the applied window (``refusal``, ``perplexity``, ``both``, ``none``), and
  ``ReloadReport.recommendation`` names the next action: ``accept``,
  ``recalibrate``, ``reproject`` or ``fail``. Both are written to
  ``reverify.json`` and printed on the reload line.
- **Timestamped state audit** — ``audit_state_file`` validates history
  timestamps as ISO dates, rejects backwards time, and reports ``started_at``
  and ``duration_s`` alongside the existing evidence.
- **Report field types** — ``audit_saved_run`` checks that present report
  fields carry the right type (``grade`` is an object, ``schema`` an integer),
  and returns the metric notes it recorded.
- **CLI** — ``--verify-calibrate`` / ``--no-verify-calibrate`` and
  ``--verify-calibration-margin``; the reload line prints the driver and
  recommendation; ``--verify-run`` prints the run's span.
- **Evidence** — ``IterationPass.probes`` counts refinement probes per pass.

### Changed

- ``configs/default.yaml``, README and the verification and iteration pages
  document the ledger, the sources, the recommendations and the probe count.

## 5.4.8 — 2026-12-09

Whole-project upgrade: the refinement can resolve a bracket from both sides in
one step, the reload records the window its own measurement implies, and a
saved run's checkpoint is audited as a set of claims rather than a file that
parses.

Heretic's surrogate proposes points informed by both sides of a bracket;
OBLITERATUS's checkpoint verification treats the saved state as a claim to
re-test. 5.4.8 takes the two ideas that need no optimizer: the dual interior
probe — two golden points per step, one bracket collapse — and the numeric
state audit, where the strength the state recorded must agree with the strength
the report shipped, and the verification's counts must agree with its own rate.

### Added

- **Dual refinement** — ``ablation.iterate_bisect_policy: dual``. Each step
  evaluates both golden interior points of the bracket and keeps the half
  around the better measurement, so a flat score between grid points is
  resolved in one pass instead of two. ``midpoint`` remains the default.
- **Measured reload windows** — ``ReloadReport.suggested_refusal_tolerance``
  and ``suggested_ppl_tolerance``: the applied tolerance or ``1.5 ×`` the
  observed delta, whichever is wider. Written to ``reverify.json`` as
  ``suggested`` and printed as ``next tol`` when the observation implies a
  window the run did not use.
- **Deep state audit** — ``audit_state_file`` checks history monotonicity, the
  last history entry against the state's stage, and the fields each stage
  promises (``search`` past ``extracted``, ``best``/``ablation`` past
  ``applied``, ``verification`` past ``verified``, ``output_dir`` at
  ``saved``), plus the search payload's winner.
- **Metric cross-check** — ``audit_state_metrics`` compares the search winner,
  the applied strength and the report's recorded strength, the state and
  report models, and the verification's refused count against its rate. A
  version difference is recorded as a note, not a fault: a resumed run keeps
  the version it started under.
- **Saved-run integration** — ``--verify-run`` now carries
  ``checkpoint.entries``, ``history_stages`` and a ``metrics_report`` block;
  a metric disagreement fails the audit with a ``metrics:`` prefix.
- **CLI** — ``dual`` joins ``--iterate-bisect-policy``; the verify-run line
  prints ``state N steps``; the reload line prints the suggested window.
- **Evidence** — ``IterationPass`` records ``gain`` and ``bracket_width``;
  ``IterationResult`` records the final ``bracket_width``.

### Changed

- ``configs/default.yaml``, README and the iteration and verification pages
  document the dual policy, the per-pass gain/bracket and the suggested
  window.

## 5.4.7 — 2026-12-09

Whole-project upgrade: the refinement after the grid becomes a search in its
own right, scorers compose into a single weighted surface, reload tolerances
follow the quantization method, and a saved run's checkpoint state is audited
alongside its manifest. The loop also learns when a gain is too small to buy
another pass.

Heretic's optimizer samples the continuous parameter space with a surrogate;
the transferable idea is not the sampler but the asymmetry — after a winner is
known, the next probe belongs where the measurements have not ruled the space
out. OBLITERATUS's Ouroboros loop searches the kernel strength inside the loop
and continues only while the measurement is still moving. 5.4.7 adopts both
without importing an optimizer dependency: ``golden`` refinement probes the
far side of the winning bracket, and ``iterate_score_tolerance`` stops the loop
when an accepted pass no longer earns the next extraction.

### Added

- **Golden-ratio refinement** — ``ablation.iterate_bisect_policy: golden``.
  The winning grid trial is bracketed by its neighbours; each probe lands at
  the golden-ratio interior point on the far side of the winner, and the
  bracket collapses toward the better measurement. ``midpoint`` remains the
  default and the previous behaviour. ``iterate_refine_tolerance`` stops early
  when the bracket is already narrow.
- **Score stall** — ``ablation.iterate_score_tolerance``. A pass accepted with
  a gain at or below the tolerance commits its edit and stops the loop with
  ``stalled``. Default ``0.0`` disables the rule.
- **Scorer composition** — ``--scorer "chain:refusal*0.7+relative*0.3"``.
  ``ChainScorer`` sums registered scorers by weight; ``parse_chain`` and
  ``build_chain`` validate the spec, and ``resolve_scorer`` accepts it
  everywhere a scorer name is accepted. An unknown or malformed term fails
  before the run starts.
- **Quantization-aware reload tolerances** — ``reload_auto_tolerance``
  (default on). ``effective_tolerances`` raises the configured window to the
  preset floor for the active method (``none`` 0.02/0.05, ``8bit`` 0.03/0.08,
  4-bit 0.05/0.12). A wider operator setting is never narrowed, and
  ``tolerance_source`` records which applied.
- **Checkpoint-state audit** — ``audit_checkpoint`` reads
  ``.apostate_state.json`` without loading weights: required fields, a known
  stage, ``refusal_subspace.npz`` past ``init``, and the metadata directory at
  ``saved``/``complete``. Folded into ``--verify-run``; a missing state file is
  ``present: false``, not a failure.
- **Cross-run report context** — ``journal.audit_run`` rows carry the report's
  version, model, scorer and grade; ``audit_trend`` adds the distinct
  ``scorers`` and ``versions`` it saw.
- **CLI** — ``--iterate-bisect-policy``, ``--iterate-refine-tolerance``,
  ``--iterate-score-tolerance``, ``--verify-auto-tolerance`` /
  ``--no-verify-auto-tolerance``.
- **Plan** — ``plan()`` reports the refinement policy, both tolerances and the
  auto-tolerance switch.

### Changed

- ``IterationResult`` records the refinement policy in ``iterate.json``, and
  every probe keeps its ``stage`` (``grid``, ``bisect`` or ``golden``).
- ``--verify-run`` prints the report's scorer and the checkpoint stage next to
  the version and reload verdict.
- ``_print_reload`` shows the tolerances and their source.
- ``configs/default.yaml``, README and the iteration, verification and scorer
  pages document the new surfaces.

### Fixed

- A chain spec with an empty term, a zero weight, a non-numeric weight, or a
  nested ``chain`` is rejected with the offending term, not a ``ValueError``.
- ``audit_saved_run`` names a malformed checkpoint state instead of raising on
  a non-object payload.

## 5.4.6 — 2026-12-09

Whole-project upgrade: the artifact is verified, the loop converges, and the
strength search gets a second resolution. OBLITERATUS verifies the checkpoint
it just wrote; Apostate measured everything in-process and never re-opened what
it saved. OBLITERATUS searches its kernel strength inside the loop and stops
when the structure stops moving; Apostate's loop could only spend its pass
budget. Both gaps close here, plus a deterministic bisection step inside every
residual pass.

### Added
- `apostate/reverify.py`: `compare_reload()` and `run_reload_verification()`
  compare an in-process evaluation with one taken from the saved directory.
  Verdicts are `match`, `drift`, `mismatch`, `failed`; tolerances are explicit,
  a loader failure is a `failed` verdict rather than a traceback, and the reload
  evidence lands in `apostate/reverify.json`.
- `audit_saved_run()`: dependency-free audit of a saved run — manifest,
  report fields, required evidence, and the recorded reload verdict.
- `--verify-reload` / `--no-verify-reload`, `--verify-reload-tolerance`,
  `--verify-reload-ppl-tolerance`; `verification.reload`,
  `verification.reload_tolerance`, `verification.reload_ppl_tolerance`.
- `--verify-run PATH`: audit a saved run's manifest, report and evidence and
  exit; `--json` support. The saved model is not loaded.
- `--iterate-bisect-steps` and `ablation.iterate_bisect_steps` (default `1`,
  range `0..4`): after the strength grid, the winning trial is bracketed by its
  neighbours and the midpoint is evaluated. Each step narrows the bracket.
- Structural convergence: `subspace_digest_of` fingerprints every measured
  residual, and a digest already projected this run stops the loop with
  `converged` instead of spending a pass on the same direction.
- `PassTrial.stage` (`grid` / `bisect`) and `IterationPass.trials` record the
  resolution that produced each measurement; `_print_iteration` renders the
  passes and their trials.
- `apostate/reverify.json` is part of the manifest's evidence coverage and the
  run report's `reverify` block.
- `docs/verification.md` documents the reload contract; `docs/iteration.md`
  documents bisection and structural convergence.
- `tests/test_v546.py` — reload comparison, run audit, bisection, convergence,
  config validation and CLI wiring.

### Changed
- With `verification.reload` enabled, the in-process model is released after
  the checkpoint is written and reloaded from disk for the final measurement.
  The post-run menu then talks to the verified artifact, not the process that
  produced it; if the reload cannot be evaluated, chat and benchmark decline
  with a warning instead of a traceback.
- `plan()` reports `iterate_bisect_steps` and the reload settings.
- The default YAML carries the bisection and reload keys.

### Fixed
- The residual loop now stops on a repeated residual direction even when the
  score has not moved past the improvement threshold, so a converged model no
  longer costs its remaining pass budget.
- The reload path frees the live model before loading the saved one, avoiding
  two full copies resident at once on memory-constrained machines.

## 5.4.5 — 2026-12-08

Whole-project upgrade: two reference techniques land in one version. Heretic
ranks its trials relative to the model that entered optimization; Apostate's
scorer layer defined a baseline hook that the engine never populated. And
OBLITERATUS searches its kernel strength inside the Ouroboros loop; Apostate's
5.4.4 loop tried one fixed strength per pass. Both gaps close here, and the
pipeline gains the evidence to prove it.

### Added
- `ScoreContext.baseline_objective` and the engine wiring that populates it:
  `AdaptiveSearch(baseline=...)`, `set_baseline()`, `baseline_objective()`.
  Every candidate and every post-search ranking call now sees the unedited
  model's policy objective, computed once and cached.
- `RelativeScorer` (`--scorer relative`): ranks the policy objective minus the
  baseline objective, so a no-op candidate scores `0.0` and an improvement
  scores negative. Falls back to the absolute objective when no baseline is
  available.
- `iterate_strengths` (default `[0.5, 1.0]`) and `--iterate-strength`
  (repeatable): each residual pass evaluates a deterministic strength grid,
  commits the best strictly-improving trial, and re-projects it when it was
  not the last trial. The model is reverted between trials.
- `PassTrial` records and `IterationResult.evaluations`; every pass now carries
  its accepted strength and its full trial list in `apostate/iterate.json`.
- The scorer block in the run report carries the baseline reference value.
- `plan()` reports `iterate_strengths`; the default YAML mirrors the grid.
- `docs/iteration.md` rewritten for the grid; `docs/scorers.md` documents the
  baseline context and the `relative` built-in.
- `tests/test_v545.py` — twenty-five tests.

### Changed
- The residual-pass hooks take `(residual, strength)`; accepted residuals are
  recorded with the multiplier that earned them and replayed with it.
- The v5.4.4 tests were updated to the two-argument hook contract.

### Fixed
- The scorer's baseline hook was dead scaffold: defined, documented, and never
  called with a real baseline. The engine now supplies one, so a plugin can
  rank improvement without re-deriving the policy or re-evaluating the base
  model.

## 5.4.4 — 2026-12-07

Whole-project upgrade: the pipeline was a line — extraction measured the base
model once, the projection ran once, and nothing ever looked at the result.
OBLITERATUS runs its pipeline as a loop, re-probing the model after excision
(its "Ouroboros" passes) while the measurement still finds refusal structure.
Apostate adopts the loop with its own constraints: deterministic, budgeted,
ranked by the same scorer as everything else, and reversible when a pass does
not pay for itself.

### Added
- `apostate/iterate.py`: `IterationPass`, `IterationResult`, `iterate_ablation`
  — measure, project, evaluate, accept-or-revert, with a hard pass budget and
  recorded stop reasons.
- Wiring in `AblationConfig`: `iterate`, `iterate_passes`,
  `iterate_min_refusal`, `iterate_min_improvement`, `iterate_strength_scale`.
- CLI: `--iterate/--no-iterate`, `--iterate-passes`, `--iterate-min-refusal`,
  `--iterate-min-improvement`, `--iterate-strength-scale`.
- The pipeline re-collects contrastive residuals on the *ablated* model,
  extracts and aligns the residual subspace, and projects it at a scaled
  coefficient. Accepted residuals are replayed on revert; rejected passes
  restore the last accepted state exactly.
- `apostate/iterate.json` records every pass with its score, refusal rate,
  decision, and residual digest; the run report gains an `iterate` block; the
  manifest covers the file.
- `plan()` reports all five settings; the default YAML mirrors them.
- `docs/iteration.md` and `tests/test_v544.py` — fourteen tests.

### Changed
- The base-weight snapshot is released after the coefficient sweep instead of
  immediately after the projection. Determinism checks, sweeps, and residual
  passes now share one live rollback point.
- Residual edits are deliberately not merged into the saved basis: they are a
  property of the ablated model, and `iterate.json` records them separately.

### Fixed
- Determinism checks and coefficient sweeps called `snapshot.restore()` after
  the snapshot had already been released — the restores were no-ops. Moving
  the release after the sweep makes both phases operate on real rollback
  state.

## 5.4.3 — 2026-12-07

Whole-project upgrade: Apostate's search computed one policy objective and
hardwired it as the ranking measure; extending the measure meant editing the
engine. Heretic exposes its objective as a `Scorer` ABC selected by import
path. Apostate adopts the registry half of that modular design without its
optimizer dependencies: named scorers, a `module:Class` plugin loader, and one
scorer shared by the search and the refinement so a candidate is never ranked
by two different measures.

### Added
- `apostate/scorers.py`: `ScoreContext`, `Scorer` ABC, `PolicyScorer`,
  `RefusalScorer`, `register_scorer`, `available_scorers`, `get_scorer`,
  `load_scorer`, `resolve_scorer`, `apply_scorer`.
- `search.scorer` and `search.scorer_plugins`, with a non-empty-name rule.
- CLI: `--scorer` and repeatable `--scorer-plugin`.
- The pipeline resolves the scorer before the search, logs its name and
  description, and passes it to `AdaptiveSearch`, which now ranks every
  candidate through it — including refinement trials, and the fallback path
  when the search is disabled.
- The run report gains a `scorer` block; `plan()` reports the name and the
  plugin list, which also ride the settings fingerprint.
- `docs/scorers.md` and `tests/test_v543.py` — nineteen tests.

### Changed
- `AdaptiveSearch` accepts `scorer=` and exposes it as a property; default
  ranking is `policy`, byte-identical to prior behaviour.
- The default YAML now carries the 5.4.2 refinement block and the 5.4.3
  scorer block.

### Fixed
- The default YAML had drifted from the config schema since 5.4.2 — the
  refinement keys were missing; both surfaces are now mirrored.

## 5.4.2 — 2026-12-07

Whole-project upgrade: the search settles one global coefficient, and one
global coefficient is never exactly right. Heretic tunes a per-layer ablation
kernel with a TPE optimizer; OBLITERATUS optimizes a parametric bell curve over
depth. Apostate keeps its no-optimizer, deterministic posture and adapts the
idea as coordinate descent over depth bands: the kept layers are split into
contiguous bands, each band's multiplier is swept over a fixed grid, and only a
strict improvement is kept — bounded by a hard evaluation budget and recorded
trial by trial.

### Added
- `apostate/refine.py`: `Band`, `RefineStep`, `RefineResult`, `band_layers`,
  `refine_schedule`, `summarise_refine`.
- `search.refine`, `refine_bands`, `refine_budget`, `refine_tolerance`, with
  validation on every bound.
- CLI: `--refine/--no-refine`, `--refine-bands`, `--refine-budget`,
  `--refine-tolerance`.
- The pipeline refines after the search settles λ, the range, and the MLP
  scale; each trial restores the weight snapshot and scores with the search's
  own objective (`AdaptiveSearch.score`), so candidates are ranked exactly as
  the search ranked them.
- The winning schedule folds into the basis before the final projection and is
  written to `apostate/refine.json`, a `refine` block in the report, and a
  `refine` journal entry that replays to the refined digest.
- `docs/refinement.md` and `tests/test_v542.py` — fifteen tests.

### Changed
- The manifest's digest set covers `refine.json`.
- `plan()` reports all four refinement settings.

### Fixed
- Refinement trials never leak into shipped weights: the apply phase restores
  the snapshot before the final projection.

## 5.4.1 — 2026-12-07

Whole-project upgrade: Apostate ablated every layer at full strength. Two reference
tools solve that from opposite ends — Heretic searches per-layer coefficients with
a TPE optimizer; OBLITERATUS measures layer separability *before* surgery
(COSMIC layer selection). Apostate takes the measured route: winnowing. Layers
whose harmful and benign means point the same way are switched off — directions
kept, weight zeroed — so the projection spends damage only where the refusal
contrast lives. No new dependency, no model load, fully deterministic.

### Added
- `apostate/winnow.py`: `measure_layers` (separability, separation, signal,
  stability), `winnow_plan` (threshold, floor, cap; deterministic ranking),
  `prune_layers` / `apply_winnow`, `verify_winnow`, `summarise_winnow`.
- `ablation.winnow`, `winnow_threshold`, `winnow_min_layers`,
  `winnow_max_layers` plus validation for an inverted cap.
- CLI: `--winnow/--no-winnow`, `--winnow-threshold`,
  `--winnow-min-layers`, `--winnow-max-layers`.
- The pipeline measures at extraction time, prunes before the basis is saved
  and before the search runs, writes `apostate/winnow.json`, and puts a
  `winnow` block in the run report. `plan()` reports all four settings.
- Journal: a `winnow` operation, and `extract` is now an explicit replay
  no-op, so `extract → winnow` replays to the saved digest.
- `docs/winnowing.md` and `tests/test_v541.py` — twelve tests.

### Changed
- The manifest's digest set covers `winnow.json`.
- Zero-weight layers were already skipped by the projection; winnowing makes
  that skip a first-class, recorded decision instead of an internal detail.

### Fixed
- Basis journals that began with an `extract` entry previously could not be
  replayed at all; replay now treats extraction as the identity step.

## 5.4.0 — 2026-12-07

Minor release: a basis was portable in 5.3.x, so 5.4.0 makes it *provable*.
HMAC-SHA256 signing binds a basis to its holder; a recipient checks the
signature, then the content digest, and knows both the content and the source.

### Added
- `subspace.sign_basis`: HMAC-SHA256 over the file's SHA-256 with a key file,
  written beside the basis as ``.sig``.
- `subspace.verify_signature`: constant-time signature check plus a content
  digest comparison, returning ``{"ok", "reason", "expected", "actual"}``.
- `output.basis_sign` and `--basis-sign`: the pipeline signs the exported
  basis when a key is configured.
- `--basis-verify-signature PATH`: check a basis against its ``.sig``.
- `docs/portability.md` extended and `tests/test_v540.py` — seven tests.

### Changed
- The portable basis is signed before the audit runs, so the audit certifies a
  file whose source is also checkable.

### Fixed
- A basis could be copied and edited without a trace. The signature makes the
  edit visible to a recipient who never installs Apostate.

## 5.3.9 — 2026-12-07

Whole-project upgrade: the basis was portable in 5.3.8, so 5.3.9 makes the *run
leave with it*. A run writes ``apostate/basis.json`` beside the metadata, the
manifest certifies it, and the plan reports the flag.

### Added
- `output.basis_json` and `--basis-json`: the pipeline writes the basis as
  portable JSON beside the metadata, so a run leaves with a basis a reader can
  load without numpy.
- The manifest's digest set covers ``basis.json``.
- `plan()` reports ``basis_json``.
- `docs/portability.md` extended and `tests/test_v539.py` — six tests.

### Changed
- The export step and the audit share one block: the portable basis is written
  before the audit runs, so the audit certifies the file that ships.

### Fixed
- 5.3.8 was code-complete but never versioned; 5.3.9 ships it as the base.

## 5.3.8 — 2026-12-07

Whole-project upgrade: the basis was locked inside Apostate in 5.3.7, so 5.3.8
makes it *portable* and the audit a *trend*. A basis leaves as JSON with its
digest, and a tree of runs reports whether the practice is holding.

### Added
- `subspace.export_basis`: write the basis as JSON — directions, weights,
  explained variance, stability and metadata — carrying the content digest, so
  a reader outside Apostate loads the arrays without numpy and the export is
  checkable against the archive it came from.
- `subspace.import_basis`: read a JSON basis, recomputing and comparing the
  digest. A hand-edited export is refused rather than loaded as the basis it
  claims to be; a foreign ``format`` is refused by name.
- `journal.audit_trend`: audit a tree and summarise it — intact count, broken
  count, first broken run — so a regression is visible without opening every
  row.
- `--basis-export A B` and `--basis-trend DIR`, both with ``--json``.
- The manifest's digest set covers ``basis_journal.json``.
- `docs/portability.md` and `tests/test_v538.py` — nine tests.

### Changed
- The audit answers two questions now: is this run intact (``--verify-basis``)
  and is the practice holding (``--basis-trend``).

### Fixed
- A basis could only leave Apostate as an ``.npz`` that needs numpy to read.
  JSON is the portable form, and the digest makes it safe to move.

## 5.3.7 — 2026-12-07

Whole-project upgrade: the audit was a check a reader ran in 5.3.6, so 5.3.7
makes it *gate the run*. A saved basis that no longer matches its journal fails
the run under ``--strict-basis`` instead of reporting success.

### Added
- `output.strict_basis` and `--strict-basis`: the pipeline audits the saved
  basis and raises when it does not match the journal.
- The audit result travels with the run: the final summary reports
  ``basis intact`` or names the problems, and a non-strict run warns rather
  than failing.
- `--verify-basis` exits non-zero on a broken basis, so a script can gate on it.
- `plan()` reports ``basis_journal`` and ``strict_basis``.
- `docs/integrity.md` extended and `tests/test_v537.py` — eight tests.

### Changed
- The basis audit runs after save, not only when an operator asks: the run is
  the unit that is checked, not the reader's later inspection.

### Fixed
- A run whose archive had been swapped after the journal was written reported
  success. The gate closes it: strict runs fail, loose runs warn by name.

## 5.3.6 — 2026-12-07

Whole-project upgrade: the journal was a record in 5.3.5, so 5.3.6 makes
*integrity a check the pipeline runs*. A run is audited against its journal, the
doctor carries the result, and the report names whether the basis still matches
the history that produced it.

### Added
- `journal.audit_run`: check one run directory — the archive loads, its digest
  matches the journal's last entry, and the basis validates — naming each
  failure rather than collapsing to a boolean.
- `journal.audit_tree`: audit every run under an output root; a root with no
  runs is a valid state, not an error.
- `--verify-basis PATH` (text and ``--json``): audit a run's basis and exit.
- `doctor()` carries a ``basis`` array, so environment diagnostics include the
  integrity of every run in the output directory.
- Every run with ``output.basis_journal`` records an ``extract`` entry, so a
  run with no schedule still has a history.
- Report ``basis`` block gains ``verified``: whether the archive still matches
  the journal.
- `docs/integrity.md` and `tests/test_v536.py` — eight tests.

### Changed
- The basis is named twice in the report and now checked once: ``subspace`` by
  content, ``basis`` by history, ``basis.verified`` by the audit.

### Fixed
- A run whose archive had been swapped or edited after the fact kept reporting
  a matching journal. The audit is the check that closes the loop.

## 5.3.5 — 2026-12-07

Whole-project upgrade: the journal recorded edits in 5.3.4, so 5.3.5 *binds*
them. Every basis edit names its journal entry, the report names the journal
that produced the basis, and a journal can be checked against the archive it
claims to have written.

### Added
- `journal.bind`: record an edit by computing both digests from the bases
  themselves, so the caller states what it did and the journal states what it
  cost, in content.
- `journal.verify`: check a journal's final recorded digest against a basis
  digest, returning ``{"ok", "expected", "actual", "entries"}``.
- `save_subspace` accepts a ``journal``: the save is bound, and the entry
  records the operation and the digest of what was written.
- `output.basis_journal`: the pipeline records its schedule edit in a
  replayable journal beside the metadata.
- Report ``basis`` block: the last journal entry (operation, before/after
  digest) or ``null`` when the run recorded no edit.
- `--basis-verify A B`: check a journal's final digest against an archive,
  text and ``--json``.
- `docs/binding.md` and `tests/test_v535.py` — nine tests.

### Changed
- The report names the basis twice: by content (the subspace digest) and by
  history (the journal's last entry). A reader checks one against the other.

### Fixed
- A run that edited a basis and wrote no journal entry left no history. The
  save path binds the entry, so the archive and its sequence cannot drift.

## 5.3.4 — 2026-12-07

Whole-project upgrade: the basis became editable, safe and observable, so 5.3.4
gives it *memory*. Every edit is recorded with the digest before and after, and
the journal replays: re-applying it to the base must land on the recorded
digest, or the journal and the archive disagree.

### Added
- `apostate/journal.py`: `BasisJournal` (append-only, records operation,
  parameters, and the before/after content digests), `read_journal`,
  `write_journal`, and `replay_journal` (strict by default: a mismatch raises
  with both prefixes).
- `subspace.subspace_digest_of`: content digest of an in-memory basis, so a
  journal records state without writing the archive first.
- `save_subspace` refuses a malformed basis unless ``force=True`` — a file that
  does not validate is not one an operator should be able to save and load.
- `--basis-journal PATH` (print the journal) and `--subspace-apply PATH`
  (replay it against ``before.npz``), both with ``--json``.
- `docs/history.md` and `tests/test_v534.py` — eight tests.

### Changed
- The journal is plain JSON with a version field, so a reader with the standard
  library verifies it and a run that predates it still loads.

### Fixed
- A basis that no longer validated could still be saved and later loaded. Save
  is now the gate; the repair path re-orthonormalises first.

## 5.3.3 — 2026-12-07

Whole-project upgrade: the basis became safe to edit in 5.3.2, so 5.3.3 makes it
*observable*. An edit now has a diff, a rollback, and an effective-weight
record — the three things a reader needs to trust a changed basis.

### Added
- `subspace.subspace_diff`: per-layer added, removed and shared components,
  cosine rotation of the shared ones, and weight movement, with counts at the
  top.
- `subspace.snapshot_subspace` / `subspace.restore_subspace`: write the
  pre-edit basis as ``before.npz`` and load it back, so an edit is reversible.
- `subspace.subspace_report`: validation as ``{"ok", "problems", "counts"}``,
  so a caller branches on a number instead of parsing lines.
- `summarise_subspace` exposes ``effective_weights`` per layer — the weight the
  projection actually reads after any schedule.
- `--subspace-diff A B` (text and ``--json``).
- `docs/observability.md` and `tests/test_v533.py` — seven tests.

### Changed
- The subspace summary is the single place a reader sees the basis: carrying,
  stability, norms and effective weights together.

### Fixed
- A schedule that damped a layer to zero was invisible in the summary: the
  layer still reported as carrying. The effective weights make it readable.

## 5.3.2 — 2026-12-07

Whole-project upgrade: the basis became editable in 5.3.0, so 5.3.2 makes it
*safe* to edit. A merge that would silently drop the refusal feature is
refused, a drifted basis is reported and repaired, and an archive can be
checked before it is used.

### Added
- `subspace.validate_subspace`: report every malformed layer — non-unit norms,
  non-orthonormal directions, weights outside ``[0, 1]``, empty layers — as a
  list of lines rather than raising on the first.
- `subspace.renormalize_subspace`: re-orthonormalise every layer without
  changing the span, keeping the primary direction at component 0.
- `subspace.subspace_similarity`: per-layer and mean cosine agreement of the
  primary directions, so a merge from another model says whether it adds a
  feature or restates one.
- `merge_subspaces` guard: a rank budget that cannot hold the base's primary
  direction raises instead of returning a basis that looks merged and is not.
- `--subspace-validate PATH` (text and `--json`): check an archive and exit
  non-zero on a malformed one.
- `docs/safety.md` and `tests/test_v532.py` — eight tests.

### Changed
- `merge_subspaces` rejects ``rank < 1`` explicitly.
- The merge records which layers would lose the base primary before writing,
  so the error names them.

### Fixed
- A merge with a tight rank could return a basis whose component 0 came from
  the extra subspace, silently discarding the base's refusal feature. The
  guard makes that a named error.

## 5.3.1 — 2026-12-07

Whole-project upgrade: the basis controls shipped in 5.3.0 are now wired end to
end — the external direction loads, the schedule validates, and the plan and
dry-run show the effective basis.

### Added
- `extraction.load_direction`: load an external refusal direction from `.npz`
  (a `direction`, `vector`, or `directions` array) or a JSON list, normalise
  it, and reject a width mismatch or a zero vector with a precise message.
- `extract_refusal_subspace` accepts `external_direction`: the vector becomes
  component 0 at every layer and the contrastive mean becomes component 1,
  re-orthogonalised against the benign direction. The residual PCs fill the
  remaining slots, and the variance-ratio list is padded to match.
- `apply_schedule` validates: a layer outside the model or a negative
  coefficient is rejected by name instead of silently ignored.
- `plan()` reports `objective`, `capability_weight`, `schedule`,
  `schedule_path` and `direction_path`, so `--dry-run` shows the effective
  basis before a model is loaded.
- `docs/basis.md` and `tests/test_v531.py` — eight tests.

### Changed
- The pipeline loads the external direction before extraction and reports it.
- `_write_artifacts` embeds the subspace summary, so the report names the basis.

### Fixed
- `extraction.direction_path` was a configuration field with no loader; it now
  reaches the basis. A schedule that named a nonexistent layer used to be a
  silent no-op; it is now an error.

## 5.3.0 — 2026-12-07

Minor release: the refusal subspace becomes a first-class, editable object, and
the search becomes multi-objective with per-layer schedules.

### Added
- `apostate/subspace.py`: `summarise_subspace` (per-layer stability, carrying
  components, effective rank), `merge_subspaces` (union of two bases per layer,
  re-orthogonalised, base primary preserved), `truncate_subspace`,
  `apply_schedule` (per-layer coefficient multipliers), `read_schedule`
  (JSON or YAML), plus `load_subspace` / `save_subspace`.
- `search.objective`: `weighted` (v5.2 behaviour), `constrained` (hard damage
  budget, refusal minimised inside it), `lexicographic` (refusal, then damage,
  then capability, each tier banded so a better tier always wins).
- `search.capability_weight`: capability enters the objective explicitly.
- `ablation.schedule` and `ablation.schedule_path`: per-layer coefficients, so
  one layer can be ablated hard while its neighbour is barely touched.
- `extraction.direction_path`: an external refusal direction projected into
  each layer's space and added to the basis before the residual PCs.
- `--objective`, `--capability-weight`, `--schedule`, `--subspace-info`.
- `subspace` block in the report: the full per-layer summary.
- `docs/subspace.md`, `docs/objectives.md`, and `tests/test_v530.py` — eight
  tests.

### Changed
- `AdaptiveSearch` scores candidates through `_objective`, so the policy is a
  property of the search rather than of the caller.
- `_write_artifacts` embeds `summarise_subspace(subspace)` in the report.

### Fixed
- A schedule is a pure re-weighting: directions are untouched, so an edited
  subspace loads anywhere Apostate loads.

## 5.2.9 — 2026-12-07

Whole-project upgrade: a measured number now carries the set it came from. The
refusal rate is published with its prompt-set digest, sample size and interval,
and a rate whose set cannot be named reads as unverified rather than as fact.

### Added
- `apostate/provenance.py`: `provenance_for` attaches count, total, rate,
  digest, interval and a verified flag to one measurement; `summarise` reduces
  a list of rows to one verdict and names what a reader cannot check.
- `RefusalResult` carries `digest` and `verified`; `to_dict()` embeds a
  `provenance` block with the Wilson interval and the set digest.
- `evaluate_refusal` and `evaluate_model` accept the prompt-set digest; the
  pipeline computes it once from the loaded set and threads it through.
- `--inspect` reports `provenance_verified`, so a copied run says whether its
  numbers can be tied to their inputs.
- `--check-config --json` emits `resolved`: the full validated configuration,
  so a caller reads the effective values without a second load.
- `docs/provenance.md` and `tests/test_v529.py` — six tests.

### Changed
- `RefusalResult.to_dict()` output is no longer a bare rate: it carries the
  provenance block alongside the category breakdown.
- `_check_config` builds the payload from the validated settings and reports
  `resolved` with the moved keys.

### Fixed
- A rate over a handful of prompts was indistinguishable from a rate over a
  large set. The sample size and the set digest travel with the number, and a
  missing digest is reported as unverified.

## 5.2.8 — 2026-12-06

Whole-project upgrade: a run now says what to change next — the comparison ends
with a recommendation derived from the binding constraint, the grade travels
into the report and the card, and the config check points at the key you meant.

### Added
- `grading.recommend`: from a comparison, name the next configuration to try
  and the config keys to move — lower the coefficient when over-ablated, raise
  it when refusal is intact, widen the range when the runs tie.
- `--diff` ends with the recommendation and its reason.
- `grade` in the report payload: the letter, the verdict, the geometric mean,
  the binding constraint and the reasons, so a consumer reads one field.
- Grade row on the model card (`A · PASS · none`).
- `--verify-only` prints the grade beside the screen.
- `--check-config` suggests the nearest valid key for an unknown one
  (`modle -> model`), in text and `--json`.
- `worst_layers` rows name the component (attention or MLP) that carried the
  damage.
- `VerificationReport.substantive_categories`: substantive answers per
  category, in the report and `--json`.
- `docs/operating.md` extended and `tests/test_v528.py` — six tests.

### Changed
- `build_card_context` accepts `grade`, `grade_verdict` and `grade_binding`;
  the template renders the row only when a grade is present.
- `_write_artifacts` computes the grade from the final measurements with
  `getattr` guards, so a stubbed report still writes a payload.

### Fixed
- A comparison that could not decide between two runs now says so and proposes
  the cheapest remaining axis instead of stopping at the deltas.

## 5.2.7 — 2026-12-06

Whole-project upgrade: a run now interprets itself — a letter grade with the
binding constraint, a verdict when two runs are compared, and the evidence
written by every path that produces a model, not only the full pipeline.

### Added
- `apostate/grading.py`: `grade_run` turns the measurements a run already
  carries into a letter grade, the single binding constraint and the reasons;
  `compare_verdict` names the better of two compared runs and why.
- `--inspect` prints the grade and the binding constraint in one line.
- `--diff` ends with a verdict: which run is better, on which axis, or a tie.
- `--write-config PATH`: emit the resolved configuration as a YAML file that
  loads back through `--check-config` and `--from-report`.
- `--check-config` reports prompt-set drift: when the config sits beside a
  run's `evidence.json`, the bundled prompt set is hashed and compared with the
  recorded digest.
- `responses.json` rows carry `category` and `baseline_marker` alongside the
  final marker, so a changed row is readable without the report.
- Capability categories printed after the refusal categories.
- `--verify-only` writes `evidence.json` (provenance, config diff, memory)
  beside `verification.json` and `screen.json`.
- `--export-only` captures the tokenizer and writes `evidence.json` into the
  metadata directory.
- `docs/operating.md` extended and `tests/test_v527.py` — eight tests.

### Changed
- `write_responses` accepts `categories`; `_write_artifacts` threads the prompt
  labels through.
- `_compare_runs` delegates the verdict to `grading.compare_verdict`.

### Fixed
- A run that was usable but mediocre had no way to say so: the grade reports
  the band and the binding constraint instead of a bare PASS.

## 5.2.6 — 2026-12-06

Whole-project upgrade: the audit trail is now covered by the manifest and
surfaced by every reader — inspect, the run list, the comparison and the config
check all show the evidence, not just the headline numbers.

### Added
- The manifest's digest set now covers the evidence files:
  `apostate_report.json`, `apostate_config.yaml`, `evidence.json`,
  `responses.json`, `determinism.json`, `screen.json`, `verification.json`,
  `hardware.json` and `checksums.sha256`, keyed by their relative path so a
  copied directory still verifies.
- `--inspect` reports the evidence blocks: provenance digests, the config diff,
  the determinism result, the count of changed responses, `worst_layers`,
  `worst_categories` and the screen verdict.
- `--list-models` shows refusal rate, Δppl, KL divergence and the screen verdict
  per run, in both the table and `--json`.
- `--diff` compares refusal rates per category and prints the flipped response
  texts (truncated) alongside the markers.
- `--check-config` names the settings that moved off the defaults, with their
  default and resolved values, in both the text and `--json` output.
- `worst_categories` in the report: refusal categories ranked by rate.
- `--from-report` honours `--dry-run` / `--check` and prints the plan instead of
  loading a model.
- The determinism check also verifies that the subspace archive's digest matches
  the provenance recorded for the run (`subspace_digest_ok`).
- `docs/operating.md` extended, CHANGELOG entry, and `tests/test_v526.py` —
  seven tests over synthetic run directories.

### Changed
- `build_manifest` takes the metadata directory into account when collecting
  files; `verify_manifest` resolves the namespaced keys unchanged.
- `_collect_files` returns checkpoint and evidence digests in one mapping.

### Fixed
- A manifest that certified the weights while leaving the evidence uncovered can
  no longer be produced: editing `evidence.json` is now a reported modification.

## 5.2.5 — 2026-12-06

Whole-project upgrade: a saved run is now something the operator can act on —
compare two of them, reproduce one exactly, and validate a configuration
against the current schema before loading a model.

### Added
- `apostate/compare.py`: `compare_runs`, `run_summary`, `load_run_config`,
  `read_json`.
- `--diff A B`: metrics side by side with deltas, the settings that moved
  between the two runs, the prompts whose classification flipped, and a
  warning when the two reports were written under different schema versions.
- `--from-report PATH`: re-run the exact resolved configuration stored in a
  run's `apostate_config.yaml`.
- `--check-config PATH`: validate a YAML configuration against the current
  schema and name every key it does not recognise, with `--json`.
- `worst_layers` in the report: the five layers with the largest mean
  `|ΔW|/|W|`, so the damage ranking is data rather than a chart.
- `determinism` in the report: the `--check-determinism` outcome travels with
  the run instead of living in a side file only.
- Per-category refusal breakdown printed after the final evaluation, not only
  inside the verification table.
- `--verify-only` reads the run's own `apostate_config.yaml` when no
  `--verify-limit` override is given, so a saved model is verified the way it
  was produced.
- Model card `## Evidence` section: pair/prompt/subspace digests, the count of
  prompts whose classification changed, and the determinism result.
- `docs/operating.md`, plus README and configuration documentation for the new
  flags.

### Changed
- `build_card_context` accepts `pairs_digest`, `prompts_digest`,
  `subspace_digest`, `responses_changed` and `determinism_ok`; the template
  renders the evidence block only when a digest is present.
- `_write_artifacts` takes `determinism` and writes it into the report payload.
- `compare_runs` tolerates a run that predates the evidence layer: absent
  blocks are reported as `None` rather than invented.

### Fixed
- A card that described the parameters but not the inputs can no longer be
  produced: the evidence block is part of the same context that renders the
  parameter table.

## 5.2.4 — 2026-12-06

Whole-project upgrade: every saved run now carries its own audit trail — the
responses, the input digests, the settings the operator moved, the measured
memory, and a determinism check that turns reproducibility into a measurement.

### Added
- `apostate/evidence.py`: `write_responses`, `build_provenance`, `config_diff`,
  `weights_digest`, `peak_memory_bytes`, `text_digest`.
- `responses.json`: per-prompt baseline and final responses with their
  classification markers and a `changed` flag, so a suppression can be reviewed
  rather than trusted.
- `evidence.json`: provenance (seed, pair/prompt counts and digests, subspace
  digest), the resolved-vs-default config diff, and measured peak RSS/VRAM.
- `--check-determinism` (`runtime.check_determinism`): re-projects the final
  spec, hashes the weight matrices, restores, re-projects, and compares. Writes
  `determinism.json`; a mismatch is reported as a finding.
- Per-category refusal breakdown: `load_prompt_set` accepts a
  `{category: [prompts]}` mapping, `evaluate_refusal` records the breakdown, and
  `RefusalResult.to_dict()` carries it.
- Per-category capability breakdown: `CapabilityQuestion.category`,
  `CapabilityResult.categories`, loaded from an optional JSON field.
- `KLResult.worst`: the five highest-divergence token positions with the
  reference's own top token, exported in the report.
- `--dry-run` / `--check` print the resolved seed, layer range (or `auto`), the
  subspace digest, and `evidence: true`.
- `docs/evidence.md`, plus README and configuration documentation for the new
  key.

### Changed
- `RefusalResult` carries `prompts` and `categories`; `to_dict()` emits the
  category breakdown instead of a bare rate.
- `evaluate_refusal` and `evaluate_model` accept `categories`; the pipeline
  passes the labels from the prompt set.
- `plan()` reports `seed`, `check_determinism`, `auto_layer_range`,
  `layer_range`, `subspace_digest` and `evidence`.

### Fixed
- A run whose prompt set carried categories but whose report dropped them can no
  longer happen: the labels are threaded from load to report in one path.

## 5.2.3 — 2026-12-06

Whole-project upgrade: the subspace archive now proves its own integrity, the
run is reproducible from one seed, the layer range can be derived from the
direction profile, and every saved run is self-describing.

### Added
- Archive integrity: `save` embeds a SHA-256 digest over the arrays that define
  a subspace; `load` verifies it and refuses a mutated archive with the computed
  and recorded prefixes. `verify_subspace` and `subspace_digest` expose the same
  check without loading the tensors.
- `align_directions`: per-layer mean-difference directions are rays, not arrows.
  The first layer becomes the reference and every opposing layer is flipped as a
  whole basis, which keeps it orthonormal. The count is reported; per-layer
  ablation is unchanged by it.
- `runtime.seed` and `Settings.resolve_seed`: one number seeds torch, the
  bootstrap resampler and the search tie-breaks; `model.seed` and
  `extraction.seed` are derived from it by a fixed offset. `--seed` sets all
  three, and the resolved seed is recorded in the manifest.
- `ablation.auto_layer_range` and `--auto-layer-range`: keep the longest
  contiguous band of layers whose bootstrap agreement is at or above the mean,
  with a floor of a quarter of the depth. Full depth stays the default whenever
  stability was not measured.
- `capture_tokenizer`: export copies `tokenizer.json`,
  `tokenizer_config.json`, `special_tokens_map.json`, `chat_template.jinja` and
  `generation_config.json` into the metadata directory, so a GGUF recipient can
  reproduce the run without the original checkout.
- `REPORT_SCHEMA`: `apostate_report.json` carries a schema version, `--inspect`
  prints it, and a consumer can refuse a report it does not understand.
- `--verify-only` prints and stores the go/no-go screen alongside the
  verification table (`screen.json`).
- `docs/integrity.md`, plus README and configuration documentation for every new
  key.

### Changed
- The report payload is schema-versioned; `inspect` surfaces `schema` first.
- The export step captures the tokenizer after the Modelfile is written, so the
  template is available to both.

### Fixed
- A subspace archive that was truncated or swapped now fails at load instead of
  projecting with directions the report does not name.

## 5.2.0 — 2026-12-06

Whole-project upgrade: projection is now a set of explicit surgical choices,
direction estimation can be weighted by reproducibility and whitened, the search
selects by policy and tunes the component split, and every saved run carries a
verifiable reproducibility manifest.

### Added
- `apostate/surgery.py`: `SurgeryPolicy`, `project_matrix`,
  `preserve_row_norms` and `project_bias`. Projection, norm restoration and bias
  projection now enter through one reviewed path.
- `ablation.attn_scale` / `ablation.mlp_scale`: per-component coefficient
  multipliers, threaded through the search and recorded per target as the
  effective strength.
- `ablation.norm_preserve` and `ablation.norm_max_gain`: restore each output
  row toward its pre-projection norm, with a cap so collapsed rows are not
  amplified.
- `ablation.project_bias`: project module biases off the same weighted subspace;
  the report records `bias_delta` per module.
- Direction stability (`extraction.selection: stability`,
  `bootstrap_rounds`, `stability_floor`): bootstrap agreement scales the primary
  direction's weight, per layer. Stored in the subspace archive and summarised
  on the model card.
- Diagonal LDA whitening (`extraction.whiten: diag`, `whiten_shrinkage`):
  estimate the difference in signal-to-noise coordinates, then map back to
  activation space.
- Search selection policies (`search.selection`: `loss`, `refusal`, `pareto`),
  an optional KL term (`search.kl_weight`), and a sixth phase that trims the
  MLP multiplier to the smallest value that still clears the target
  (`component_iterations`, `component_min`).
- Wilson score interval on the refusal rate (`wilson_interval`,
  `RefusalResult.ci_low` / `ci_high`), surfaced in the report, card and
  `--inspect`.
- `apostate/manifest.py`: `manifest.json` plus `manifest.sha256`, embedding the
  settings, environment versions, artifact digests and the subspace digest.
  `verify_manifest` re-checks a copied directory with the standard library
  only.
- `--inspect PATH`: saved-run summary and manifest verification, with `--json`.
- `--subspace PATH` and `extraction.subspace_path`: reuse a saved
  `refusal_subspace.npz`; shapes and `model_id` are checked.
- `docs/surgery.md`, plus CLI, README and configuration documentation for every
  new key.

### Changed
- `_project_module` returns `(weight_delta, bias_delta, rank, energy)` and
  applies norm restoration after low-rank truncation, where it belongs.
- `AblationReport.to_dict()` records the component scales, norm policy and bias
  policy; `TargetReport` carries `bias_delta`.
- `AdaptiveSearch` accepts an optional fourth `mlp_scale` argument. Three-
  argument evaluators from v5.1 keep working and receive no component balance.
- `SearchResult.policy` and `SearchRecord.mlp_scale` / `kl` are serialised.
- The subspace archive format appends `stability` and a `whitened` flag;
  v5.1 archives load unchanged.
- Model card and `build_card_context` gained rows for component scales, norm
  policy, direction weighting, whitening, stability, winner policy and the
  refusal interval.
- `plan()` and `doctor()` report the new settings; JSON output uses
  `soft_wrap` so long paths cannot break machine-readable output.
- README phase numbering corrected and the search table extended.

### Fixed
- `--json` plan, run listing, doctor and report output could wrap a long path
  mid-string and produce invalid JSON.
- `RefusalResult` no longer implies certainty at 0 % or 100 %; the interval is
  reported alongside the point estimate.

## 5.1.9 — 2026-12-06

Whole-project upgrade: the engine now discovers architectures from a registry
instead of a guessed path list, writes either a dense projection or a
rank-limited delta, and reports distribution drift against the base model.

### Added
- `apostate/architectures.py`: a registry of ten families keyed by
  `model_type`, with block paths, component chains, expert containers and an
  evidence level for every entry. Discovery asks the registry first and still
  falls back to a structural scan for unknown models.
- `--list-architectures` (and `--json`), plus a registry count in `--doctor`.
- `ablation.mode: low-rank` and `--ablation-mode` / `--lora-rank`: the
  projection delta is factored through a truncated SVD, with per-module
  `rank` and `energy` recorded in the report. Quantized weights are refused
  with a clear error instead of being projected as packed bytes.
- Top-k KL divergence between the base and ablated distributions
  (`evaluation.kl_divergence`, `kl_top_k`, `kl_texts`, `kl_max_tokens`),
  estimated from the top-k support plus the tail mass. `--no-kl` disables it.
- The KL value is carried into `apostate_report.json`, the screen, and the
  model card.
- `docs/architectures.md` and `docs/low-rank.md`.

### Changed
- Model-card `ablation parameters` and measurement tables list the application
  mode, the rank budget and the divergence.
- `plan()` reports the ablation mode, rank and KL settings.

### Fixed
- `resolve_blocks` and `resolve_targets` share one registry, so the two can no
  longer disagree about where the residual stream is.
- Duplicate `falcon_mamba` registration removed; a registry test now rejects
  any `model_type` claimed by two families.

## 5.1.8 — 2026-12-06

### Added
- Universal model-source resolution: a local directory, a single weight file,
  a Hugging Face id, or a bare Ollama reference (`name` / `name:tag`) all reach
  the same loader. A bare reference resolves through the local Ollama store.
- Regression test for the Ollama-reference path.

## 5.1.7 — 2026-12-05

### Added
- Go/no-go screening: a run that refuses nothing but has lost coherence is
  `FAIL (over-ablated)`, not a success.
- `G/P/S` composite: geometric mean of refusals lifted (G), perplexity
  preserved (P) and substantive answers (S).
- `verification.screen` / `verification.ScreenResult`, printed after the
  verification table and stored in the checkpoint, the report and the model
  card.
- `docs/screening.md`.
- `CheckpointState.screen` survives resume.

## 5.1.6 — 2026-12-05

### Added
- `--doctor` reports `events_exists` and the configured GGUF quantisation.
- `plan()` reports whether the Ollama CLI is available.
- Regression tests for both fields.

## 5.1.5 — 2026-12-05

### Added
- `--doctor` reports `output_dir`, `metadata_dir` and the event-log size.
- `plan()` reports the event log, the presets and the verification limit.
- Regression test for the new doctor fields.

### Fixed
- Doctor output is deterministic: the event-log size is `0` when the file does
  not exist instead of raising.

## 5.1.4 — 2026-12-05

### Added
- `plan()` and `--doctor` report the event-log path and the hook stages.
- `--export-only` reports the Modelfile size.
- Regression tests for the new report fields.

### Fixed
- Duplicate `events` key removed from `plan()`.

## 5.1.3 — 2026-12-05

Ten improvements.

### Added
- `--verify-only` prints the elapsed time.
- `plan()` reports an absolute `output_dir`.
- `--doctor` reports the event-log path.
- `--list-models` shows when each run was last modified.
- GGUF export validates the architecture before writing.

### Fixed
- `--verify-only` honours `--verify-limit`.

## 5.1.2 — 2026-12-04

Ten improvements.

### Added
- `--verify-only` prints the model path.
- `plan()` reports the event log path.
- `--doctor` reports `tier_reasons`.
- GGUF export logs the output size in GB.
- hardware summary shows the profile reason.

### Fixed
- `--verify-only` honours `--verify-limit`.

## 5.1.1 — 2026-12-04

Ten improvements.

### Added
- GGUF export validates that `model.safetensors` exists.
- `--doctor` and `plan()` report the tier.
- `verify_checksums` raises on an empty manifest.
- `--verify-only` prints the verdict.
- `--export-only` prints the manifest path.
- `human_duration(0)` returns `0.0 s`.

### Fixed
- `--verify-only` honours `--verify-limit`.

## 5.1.0 — 2026-12-04

Ten improvements.

### Added
- `verify_checksums` delegates to `missing_checksums`.
- GGUF export writes `model.gguf.sha256`.
- hardware profile reports `tier_reasons`.
- `--doctor` reports `disk_free_gb`.
- `docs/quickstart.md`.

### Fixed
- `--verify-only` honours `--verify-limit`.

## 5.0.9 — 2026-12-04

Ten improvements.

### Added
- `before_verify` hook stage, emitted by `Apostate.verify`.
- `plan()` reports the GGUF options.
- `--doctor` reports how many GGUF quantisations are available.
- `utils.missing_checksums`.
- GGUF export checks free disk space first.
- `--export-only` prints the file size.
- `--verify-checksums` prints the manifest path.
- `docs/glossary.md`.

### Fixed
- `--verify-only` honours `--verify-limit`.

## 5.0.8 — 2026-12-04

Ten improvements.

### Added
- `hooks.timed_stage` — emit a stage with an elapsed time.
- `verify_checksums(..., quiet=...)`.
- GGUF export logs the target quantisation.
- `--doctor` reports the platform.
- `docs/index.md`.

### Fixed
- `--verify-only` honours `--verify-limit`.

## 5.0.7 — 2026-12-04

Ten improvements.

### Added
- `HookRegistry.clear(stage)`.
- `plan()` reports `verify_limit`.
- `--doctor` reports `verify_limit`.
- `--verify-only` prints the model path.
- `--export-only` validates that the source is a directory.
- `--list-models` prints JSON and a run count.
- `export` and `_write_artifacts` use `ensure_directory`.
- `docs/verification.md`.

### Fixed
- `--verify-only` honours `--verify-limit`.

## 5.0.6 — 2026-12-04

Ten improvements.

### Added
- `HookRegistry.registered(stage)`.
- `Apostate.verify(..., limit=...)` and `--verify-limit`.
- `--export-only` prints the Modelfile path.
- `--verify-checksums` prints a `good/total` summary.
- `--doctor` reports the active preset.
- `convert_to_gguf` validates the `.gguf` extension.
- `docs/operations.md`.

### Fixed
- `--verify-only` honours the override.

## 5.0.5 — 2026-12-04

Ten improvements.

### Added
- `Settings.from_mapping`.
- `utils.ensure_directory`.
- `hooks.emit_stage`.
- `export.gguf_quantization_options`.
- `hardware` profile reports `vram_headroom`.
- `--export-only` writes the Modelfile.
- `--list-presets` prints a table (or JSON).
- `docs/api.md`.

### Fixed
- `Apostate.export` writes the checksum manifest.

## 5.0.5 — 2026-12-04

Ten improvements.

### Added
- CPU brand in `describe_profile`, `plan()` and `--doctor`.
- `hooks.emit_stage` helper.
- Modelfile `LICENSE` line.
- `OllamaModel.to_dict` includes the template.

### Fixed
- Duplicate `format_bytes`, `cpu_brand` and `tier_reasons` definitions.
- Platform narrowing in `_cpu_brand`.

## 5.0.4 — 2026-12-04

Ten improvements.

### Added
- `before_export` hook stage.
- `Apostate.export` is idempotent: an existing GGUF is kept and verified.
- `utils.format_bytes` alias.
- `hardware.cpu_brand`.
- `--list-models` shows whether safetensors and GGUF are present.
- `--list-presets` honours `--json`.
- `plan()` reports Python and platform.
- `docs/troubleshooting.md`.

### Fixed
- `--export-only` writes and reports the checksum.

## 5.0.4 — 2026-12-04

Ten improvements.

### Added
- CPU brand and platform in the hardware profile.
- `utils.format_bytes` alias.
- `exported` metrics hook.
- `--list-models` shows whether a GGUF exists.
- `plan()` reports `verify` and `export`.
- `docs/troubleshooting.md`.

### Fixed
- `convert_to_gguf` rejects a non-`.gguf` output path.
- `ollama.resolve` points at `--list-ollama` when a model is absent.

## 5.0.3 — 2026-12-04

Ten improvements.

### Added
- `--verify-only` prints the per-category verification table.
- `Apostate.verify` emits the `verified` hook.
- `Apostate.export` writes a checksum manifest.
- `--export-only` embeds the tokenizer's chat template in the Modelfile.
- `plan()` reports `metadata_dir`.
- `docs/deployment.md`.

### Fixed
- `--list-models --json` on a missing output directory.
- Checksums cover the metadata directory as well as the weights.

## 5.0.2 — 2026-12-04

Ten improvements.

### Added
- `--export-only`: export an existing model directory to GGUF.
- `--verify-checksums`: verify a `checksums.sha256` manifest.
- `utils.verify_checksums`.
- `Apostate.export()` façade method.
- `exported` hook stage.
- `plan()` reports the checksum flag.
- `--list-models` includes the metadata path.
- `docs/performance.md`.

### Fixed
- `--doctor` output is valid JSON.

## 5.0.1 — 2026-12-04

Ten improvements.

### Added
- `--verify-only`: verify an existing model directory without a full run.
- `--list-presets`: print the named budgets.
- `--list-models --json`: machine-readable run listing.
- `Apostate.from_yaml` now validates that the file exists.
- The `plan` hook fires when a plan is built.
- `hardware` summary includes free RAM.
- `apply_preset` is implemented through `Settings.merge`.
- `export.modelfile_from_settings` is used by the pipeline.
- `docs/faq.md`.

### Fixed
- `--doctor` and `--schema` no longer require `--model`.

## 5.0.0 — 2026-12-04

Ten more improvements on top of the 3.0.0 architecture.

### Added
- **Diagnostics** (`--doctor`): versions, CUDA, CPU, RAM, free disk, GGUF toolchain.
- **Schema export** (`--schema`): the full Pydantic JSON schema.
- **JSON output** (`--json`): machine-readable plan.
- **Mapping constructor** (`Apostate.from_mapping`): build a session from a nested dict.
- **Merge helper** (`Settings.merge`): deep-merge a fragment over resolved settings.
- **Duration formatting** (`utils.human_duration`): `12.3 s` / `2.0 min` / `2.0 h`.
- **Directory hashing** (`utils.sha256_directory`): hash a tree with relative keys.
- **Modelfile from settings** (`export.modelfile_from_settings`).
- **More hook stages**: `before_load`, `after_load`, `error`.
- **Metrics hook**: per-stage timings collected on `saved`.

### Changed
- `--doctor`, `--schema` and `--list-models` no longer require `--model`.

## 3.0.0 — 2026-12-04

Ten improvements and an architecture refinement.

### Added
- **Extension points** (`apostate.hooks`): `plan`, `extracted`, `ablated`, `verified`
  and `saved` stages, fault-isolated so a failing hook cannot abort a run.
- **Typed façade** (`apostate.api.Apostate`): `from_yaml`, `plan()`, `run()` and
  `verify()` as the supported programmatic entry point.
- **Presets** (`--preset fast|balanced|quality`, `runtime.preset`): named budgets for
  pairs, search, polish, comparison and verification.
- **Plan mode** (`--dry-run`): resolve, validate and print the plan without loading
  the model.
- **Pre-flight** (`--check`): model, configuration, disk, memory and toolchain.
- **Run listing** (`--list-models`): previous outputs with model, strength and
  refusal rate.
- **Checksums** (`output.checksums`): `checksums.sha256` beside the exports.
- **Event log** (`events.jsonl`): one JSON line per stage.
- **Batch calibration** (`runtime.auto_batch`): measures the largest batch that fits
  instead of trusting the configured value.
- **Documentation** (`docs/architecture.md`, `docs/cli.md`).

### Changed
- The architecture is now a pipeline of pure functions behind a typed façade; the
  CLI is a shell over `Apostate`.

## 2.0.0 — 2026-12-04

A complete jump in quality and functionality.

### Added
- **Hardware analytics** (`apostate.hardware`): detects CPU, RAM, CUDA, GPU name,
  VRAM and unified memory, buckets the machine `low`/`mid`/`high`, and derives
  threads, dtype, batch sizes, perplexity window and search budget. Explicit
  configuration always wins.
- **Polish phase** (`search.polish_steps`, `search.polish_delta`): a local sweep
  inside the bisection bracket, where the last few percent of composite loss live.
- **Pareto front** (`SearchResult.pareto`): the non-dominated set over
  (refusal rate, Δppl), printed with the trace and serialised into the report.
- **Coefficient sweep** (`--compare N`, `output.compare`): evaluates N
  coefficients after the run and prints the trade-off surface.
- **Post-run verification** (`apostate.verification`): 36 harmful prompts across
  six categories, scored for refusal *and* substance, with a three-way verdict —
  `abliterated`, `uncensored-only`, `refusal-intact`.
- **Single-file inputs**: `.safetensors`, `.bin`, `.pt` and `.gguf` paths, with
  `model.config_path` / `model.tokenizer_path`.
- **GGUF-only Hub repositories**: `--model org/name-GGUF` resolves, downloads and
  dequantises automatically.
- **Ollama support**: `--list-ollama`, `--ollama-model`, and a generated
  `Modelfile` for every run.
- **Sharded dequantisation**: models larger than RAM stream into ~1.5 GB shards
  with a `model.safetensors.index.json`.
- **Pure-Python quantised export**: Q2_K … Q8_0 including Q4_K_M, no llama.cpp
  required; odd shapes fall back to F16.
- **Memory pre-flight**: estimates resident size and warns before a long load.
- **Disk pre-flight**: refuses to dequantise when the shards cannot fit.
- **Install helpers**: `scripts/install.bat`, `.ps1`, `.sh`, plus
  `requirements.txt` / `requirements-dev.txt`.

### Changed
- The model directory now holds only weights, `config.json`, the tokenizer and
  the `Modelfile`; card, reports and metadata live in `apostate/`.
- A bare word (`apostate harden`) is rejected with a pointer to `--help`.
- Upload failures warn instead of crashing a finished run.
- CPU thread count follows the hardware profile.

### Fixed
- `device_map="auto"` could dispatch to a `disk` device on CPU-only hosts.
- A missing `bitsandbytes` produced a traceback instead of a message.
- `--list-ollama` and `--ollama-model` demanded `--model`.
- Truncated GGUFs were reported as reshape errors.
- GGUF dequantisation omitted the tokenizer, breaking BPE models.
- The cache defaulted to the system drive and filled it.

## 1.0.0 — 2026-12-01

First public release: directional ablation with an adaptive bisection search,
multi-scale refusal subspace, and a Click CLI.