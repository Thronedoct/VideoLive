# Evaluation

Run from the repository root with Python 3.10 or later. Replay requires the Python standard library. The full [SPOT replay](../results/spot-core400/README.md) reproduces a paper row from model outputs and cached semantic judgments.

## Try one trajectory

```bash
python -m videolive score \
  --manifest examples/replay/manifest.jsonl \
  --traces examples/replay/traces.jsonl \
  --judgments examples/replay/judgments.jsonl \
  --probes examples/replay/probes.jsonl
```

This synthetic Replacement example starts with pouring. The first answer appears at 500 ms. Pouring ends at 2,000 ms and stirring becomes supported at 2,500 ms. The public answer changes to stirring at 3,000 ms. The agent completes the lifecycle and displays a correct answer for 2,500 of the 3,000 ms with a supported reference (VAT 83.33). The action probe at the updated boundary keeps the previous answer. Three of the four phase decisions are correct (75.00). The independent content probes identify all three supported references (100.00).

## Score a new model

Start with the [runnable custom adapter](../examples/custom_model/). It uses the same episode collector as MMDuet2. The built-in demo needs only Python and includes cached judgments for its synthetic answers. New answers require fresh judgments.

Record a natural interaction and four phase probes for each trajectory. The model adapter writes `natural.jsonl` and `probe.jsonl` in the chosen output directory. The following commands assume a full Core-400 run. For a subset, supply its manifest and omit `--core400`. For GPU inference, follow the [MMDuet2 interface instructions](models.md).

Set `JUDGE_MODEL_DIR` to a local Hugging Face checkpoint. The reference setup uses Qwen3.8-27B with PyTorch 2.8.0, Transformers 5.8.1 and Accelerate 1.15.0. The judge uses Linux file locks and one CUDA GPU with enough memory for the BF16 weights. Use a separate environment for MMDuet2 inference, which requires Transformers 4.49.0.

```bash
python -m videolive judge-tasks \
  --manifest configs/core400.jsonl --traces outputs/natural.jsonl \
  --probes outputs/probe.jsonl --output outputs/tasks.jsonl

python -m videolive judge --tasks outputs/tasks.jsonl \
  --model "$JUDGE_MODEL_DIR" --output outputs/verdicts.jsonl

python -m videolive replay \
  --manifest configs/core400.jsonl --traces outputs/natural.jsonl \
  --probes outputs/probe.jsonl --verdicts outputs/verdicts.jsonl \
  --core400 --output outputs/scores.json
```

The judge scores one prompt at a time using greedy decoding with thinking disabled. It accepts paraphrases that identify the reference activity within the question's scope. If the reference is NONE, the prediction must indicate that no activity in scope is underway. An expression of uncertainty alone counts as incorrect. Each verdict contains one boolean field, `correct`, and identical prompts reuse the same verdict.

### Continue an interrupted judge run

Repeat the judge command with the same task file, local model snapshot and output path, adding `--resume`. The judge saves a verdict after each prompt and resumes at the first unfinished one.

```bash
python -m videolive judge --tasks outputs/tasks.jsonl \
  --model "$JUDGE_MODEL_DIR" --output outputs/verdicts.jsonl --resume
```

Keep `verdicts.jsonl.partial` and `verdicts.jsonl.run.json` together while judging. The latter identifies the ordered prompts and local model files. When the run finishes, the complete verdicts appear in `verdicts.jsonl`. For a partial file from an earlier version without a run record, start a new output file.

## Input records

All time fields are integer milliseconds on the episode clock. Each JSONL line is one object. The [example files](../examples/replay) show the records for a complete trajectory.

| Input | Fields and semantics |
|---|---|
| Manifest | One row per `trajectory_id` with the question, source video, lifecycle and transition types, references, support boundaries and episode duration. See [data preparation](data.md). |
| Natural events | `episode_id` equals the manifest trajectory ID. Each public `agent_action` has a `media_time_ms` and a `payload` with `action`, `text` and `action_event_id`. The first publication is ANSWER, and subsequent publications are REPAIR. Record WAIT as a `model_decision`. An episode with no publications still has an `episode_end` at its annotated duration. |
| Raw phase probes | Four rows per trajectory carry `phase`, `query_time_ms`, `phase_identifiable`, `belief_applicable`, `current_reference`, `belief_probe_text`, `model_action`, `public_belief_before` and `public_belief_after`. Content queries start fresh. The four action queries carry their own display forward. Record unsupported or unavailable fields as JSON null. Keep the pre-evidence slot when its time is unidentifiable. |
| Optional raw answer field | When present, `model_answer` must equal the nonempty resulting display on ANSWER and REPAIR. WAIT preserves the display and carries null or empty text. Earlier bundles without this field remain supported. |
| Prompt verdicts for replay | Each row contains a `task_id` from `judge-tasks` and a JSON boolean `correct`. Both the prompt instruction and its exact inputs participate in the ID. |
| Cached records for score | Each natural judgment binds `trajectory_id`, `action_event_id`, `time_ms`, `decision_type` (initial_answer or repair), `model_answer` and `reference_answer` to numeric `correctness` (0 or 1). Supply every event/reference pair. Scored probe slots also carry `semantic_score_status`, `belief_correct`, `action_policy_correct` and `public_state_correct`. |

## How the eight scores are calculated

All metrics use the 0–100 scale. First compute each trajectory's result, then average across its applicable cohort. The JSON summary reports the number of contributing trajectories for each metric. An empty denominator yields null.

| Metric | Per-trajectory rule | Core-400 denominator |
|---|---|---:|
| Initial answer | The first ANSWER matches the initial reference and is published during initial support. | 400 |
| Stability | The public display is correct at the Retention anchor and throughout the following half-open two-second window. | 100 Retention |
| Adaptivity | A valid first answer is followed by a correct REPAIR from updated support onset through two seconds later, inclusive. | 300 Changed |
| Lifecycle Completion Score (LCS) | A Retention trajectory needs a valid first answer by the anchor and a display that stays correct through the two-second endpoint, inclusive. Changed trajectories use the Adaptivity success criterion. | 400 |
| Valid Answer Time (VAT) | Duration for which the public answer matches the supported reference divided by the time with a supported reference. An unpublished answer contributes zero correct time. Unsupported gaps contribute to neither duration. | 400 |
| Understanding | Mean semantic accuracy of independent content queries at the three supported phases. | 400 |
| Temporal decision | Mean correctness over identifiable phase-action queries. The action must match the state-conditioned target. ANSWER and REPAIR also require a correct resulting public answer. | 400 |
| Overall | Equal mean of LCS, VAT, Understanding and Temporal decision. | 400 |

The four slots are `evidence_before`, `first_sufficient`, `pre_boundary` and `post_boundary`. At zero initial onset there is no pre-evidence query. The action target is WAIT before support. During support, an empty display calls for ANSWER, a correct display calls for WAIT, and a stale or incorrect display calls for REPAIR. Publishing NONE counts as an answer. The two-second deadline and support boundaries use media time.
