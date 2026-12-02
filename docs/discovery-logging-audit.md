# Discovery logging: audit and implemented specification

As of 2026-12-02. This audit describes the code before implementation, focusing
on the default `iterative_embedding_filter` and the source of the OpenInference
instrumentation pinned in `uv.lock` (version 2.5.3).
No runtime logs were available for the initial audit. The agreed JSON logs and
mandatory boundary validation have since been implemented and verified with
simulated SDK responses and a real disk cache. No real LLM calls were made.

## Audit findings

The original logging supported some analysis but could not fully reconstruct
every discovery decision by agent, query, and round. The main gaps were mapping
boundary ranks to agent names, reliably exporting emitted reasoning, and using
unique call identifiers throughout the process.

| Required information | Available evidence | Limitation |
| --- | --- | --- |
| All available agents, such as `A1` | Stage-1 input | `DataAgent.name` is the unique identifier; there is no separate ID field. Custom-span I/O is not exported by file tracing. |
| Agents in the boundary window | Rank, table/column description, and L2 values in the INFO log | Ranked lines do not contain agent names. |
| Candidates selected by the boundary LLM | Accumulated `rank → is_relevant` decisions | No explicit candidate list with names for each query; ranks are specific to a query. |
| Individual decision for each candidate | Name, `is_relevant`, matched queries, and covered/missing aspects | The INFO line has no round identifier; rejection explanations are not required. |
| Confirmed agents in each round | `confirmed=[...]` with a round number | Boundary selection and individual confirmation are different decisions. |
| Additional discovery rounds | Round number, queries, completeness flags, new queries, and several stop messages | There is no uniform completion message for every exit path, particularly the round limit. |
| Specialized calls | Roles for Boundary Finder, Relevance, Completeness, Decomposer, and Schema Description | Boundary Finder and Decomposer receive no round/query/expansion identifier. |
| Reasoning emitted by the model | Raw conversation in the runner; SDK tracing for actual model calls | There is no general discovery transcript writer. Actual reasoning content depends on the provider and SDK. |
| Cache reuse | Results still enter filter logs and internal custom spans | There is no cache-hit flag or new SDK model call on a hit; custom-span I/O is missing from file exports. |

## Existing output files

`register_default_hooks()` in `src/scripts/utils/setup.py` writes stage I/O,
`usage.csv`, and `usage.json`. Normal script runs enable file tracing and use
`logging.conf` to write INFO messages to `stderr.log`. `stdout.log` captures
standard output.

- `stage_1_input.json`: the query and all data agents with their names and sources.
- `stage_1_output_filtered_relevant_agents.json`: all agents and the final relevant
  subset, without a complete history of selection decisions.
- `stderr.log`: discovery rounds, boundary ranks and decisions, individual
  decisions, confirmed agents, and several stop reasons.
- `traces.jsonl`: exported SDK and custom spans. The pinned OpenInference version
  exports custom spans as CHAIN spans with names but does not copy their `data`,
  including input and output, into attributes. Actual model calls also generate
  instrumented SDK spans with model input and output.
- `usage.csv` / `usage.json`: roles, display names, models, and token usage. The
  `call_id` generated there is not passed through as a shared identifier in
  decision logs or transcripts. Reasoning-token counts are not decision
  explanations.

The Markdown/JSON transcript writer is registered only in the completeness
evaluation worker, in `src/scripts/completeness_evaluation/worker.py`,
`on_llm_completed`. It writes every received role except
`EXECUTION_DATA_AGENT_QUERY`. This evaluation starts execution with a prepared
plan, so its writer is not a general transcript export for normal discovery runs.

## Specific gaps and their causes

### A boundary rank is not an agent identifier

`_build_ranked_lines()` in `stages/discovery/_llm_steps.py` knows the agent name
but writes only `[rank] description ... (L2=...)`. `BoundaryResult` contains only
ranks, relevance decisions, and a requested window expansion.

The same rank can refer to different agents for different queries. Two agents
with identical table descriptions cannot be reliably distinguished using this
log line. Newly added lines from a window expansion are not individually written
at INFO level; only the old and new window sizes and the number of new agents
are logged. Returned candidates exclude already confirmed agents without
separately logging that distinction.

### Custom-span data is omitted from file exports and overwritten internally

OpenInference 2.5.3 processes Response, Generation, Function, MCP, Handoff, and
Agent span data in `OpenInferenceTracingProcessor.on_span_end()`. It does not
copy input and output from `CustomSpanData.data`. `FileSpanExporter` exports only
the resulting OpenTelemetry attributes. The merged custom-span payloads are
therefore missing from the default `traces.jsonl`, including the final filter
summary stored there.

`tracing.own_span()` explicitly passes these payloads to Langfuse when enabled.
The following key collision also matters for that export path.

`llm/runner.py` uses the display name as the key for input and output in the
current custom span. `observability/tracing.py` merges these dictionaries by
replacing entries with the same key.

Boundary Finder and Decomposer are called without `agent_name`. Multiple queries,
window expansions, and rounds consequently use the same key for each role.
Earlier values are overwritten in the shared internal custom span. This does not
mean that every instrumented SDK span is lost; those separate records must be
analyzed independently and are not newly created on cache hits.

Relevance calls use `round N - agent_name` as their display names, while
Completeness calls use `round N`. The INFO line for an individual decision still
omits the round number. The local span export format writes `parent_id` but no
own top-level `span_id` or `trace_id`, so these fields alone do not provide a
fully linkable hierarchy.

### Decision explanations come from emitted reasoning

`AgentRelevanceResult` contains `is_relevant`, `covered_aspects`, and
`missing_aspects`. The prompt requests empty covered/missing strings for
irrelevant agents, so `false` does not necessarily explain why an agent was
rejected. Boundary, Completeness, and Decomposer outputs have no explicit
explanation field.

The runner retains `continuation_input`, including reasoning items supplied by
the SDK, and passes it to `AGENT_COMPLETED`. The default hooks do not save these
raw items as a separate transcript. For the requested logging, the user agreed
that emitted reasoning and the actual decision are sufficient. No additional
explanation field is required; its absence alone is therefore not a requirement
gap.

### Missing calls cannot be explained unambiguously

Schema description runs only when schema comments are missing. The corresponding
call/skip messages in `agent_registry/utils.py` use DEBUG level and do not appear
under the current INFO configuration. Registry data can also come from an
in-memory cache.

On an LLM cache hit, the runner fires `AGENT_COMPLETED` again with stored usage
without executing the SDK runner again. Usage tracking does not distinguish this
case from an actual call, so a usage entry does not prove that a new network
request occurred.

The LLM cache key also omits the model and reasoning configuration. After a model
change, an earlier result may therefore be reused while usage tracking records
the currently configured model name. The CSV alone does not establish which model
actually generated a stored result.

`AGENT_COMPLETED` is fired only after a successful return. Failed calls are
therefore absent from this hook history and its derived usage entries. Provider
HTTP retries are not recorded as separate domain events.

## Agreed requirements

The interview established the following requirements:

1. **Scope:** All discovery, including schema description, boundary expansions,
   individual relevance checks, Completeness, and Decomposer.
2. **Explanations:** Emitted model reasoning and the actual decision are
   sufficient. No additional explanation field or generated explanation is
   required. Decisions are often true/false; specialized calls can instead
   return new queries or descriptions.
3. **Identity:** Calls must be clearly associated with their run, discovery round,
   query, phase, boundary expansion when applicable, and existing agent name.
   Boundary candidates and confirmed agents remain distinguishable.
4. **Minimal content:** Each log file contains only the information needed for its
   decision. Contents are agreed separately for each log type.
5. **Cache:** Cache hits are visible. Additional logging of retries, errors, or
   other call history is outside the requested expansion.
6. **File format:** All agreed discovery decision logs use JSON.
7. **Boundary file:** One file per boundary call, with round, query, and window
   indices in its name, such as `boundary_r0_q0_w0.json`. It includes cache-hit
   status, the actual user prompt with search query and ranked list, agent names
   with ranks and true/false decisions, emitted reasoning, and `expand_to_rank`.
   The query does not need a second copy outside the prompt.
8. **Prompt scope:** Logs store the fully rendered user prompt with the supplied
   data. Static system instructions for a role are not duplicated in each file.
9. **Individual relevance decisions:** All agents checked in a discovery round
   share one JSON file, such as `relevance_r0.json`. Each agent entry contains
   its name, short references to matched query IDs, cache-hit status, emitted
   reasoning, and the actual `is_relevant`, `covered_aspects`, and
   `missing_aspects` result. Agent entries are under `agents`, with their user
   prompts stored separately in `prompts`.
10. **Completeness file:** One JSON file per check, such as
    `completeness_r0.json`, with cache-hit status, the user prompt containing the
    original query, coverage of agents confirmed so far, and failed search
    queries, emitted reasoning, and `is_complete`, `data_not_available`, and
    `queries`.
11. **Decomposer file:** One JSON file per call, such as `decomposer_r0.json`,
    with cache-hit status, the user prompt containing the original query and
    failed search queries, emitted reasoning, and generated `queries`.
12. **Schema description:** All corresponding LLM calls share
    `schema_descriptions.json`. Each agent entry contains its name, cache-hit
    status, emitted reasoning, and generated table/column/database descriptions.
    User prompts containing schemas are stored separately in `prompts`, keyed
    by agent name. These calls happen before the filter rounds.
13. **Round overview:** A compact `discovery.json` contains queries and IDs per
    round, candidates actually forwarded to individual relevance checks per
    query, the final confirmed agents, and the stop reason. Prompts and reasoning
    remain in the detail files.
14. **Mandatory boundary validation:** Before accepting a response, verify that
    every rank actually shown in the current prompt has exactly one decision.
    Duplicate or unshown ranks are also invalid. This applies to fresh and cached
    responses. Expanded windows are checked against the ranks actually shown,
    rather than every rank up to the window size. An incomplete response must
    not enter candidate selection.
15. **Invalid boundary response:** Discovery aborts with a clear error identifying
    missing, duplicate, or unknown ranks. No additional corrective LLM call is
    started automatically.

The boundary ranking currently contains natural-language table and column
descriptions with L2 values. It does not consistently contain technical table
or column names, and it has no agent names. Logging preserves the actual input
and supplements it with the rank-to-agent mapping from the filter.

## Agreed log files

The five LLM log types, round overview, mandatory boundary validation, and abort
behavior for invalid responses have been confirmed and implemented. Files are
written to the configured output directory. Detail files correspond to checks
actually executed or served from the LLM cache; grouped files are written at the
end of discovery.

| File | Grouping | Content |
| --- | --- | --- |
| `boundary_rN_qM_wK.json` | One boundary call | User prompt, ranks/agent names/decisions, reasoning, cache-hit status, `expand_to_rank`, and actual filter handling where it differs from the response |
| `relevance_rN.json` | All individual checks in a round | Per agent: name, query IDs, cache-hit status, reasoning, `is_relevant`, `relevance_ground_truth`, `covered_aspects`, and `missing_aspects` |
| `completeness_rN.json` | One completeness check | User prompt, cache-hit status, reasoning, `is_complete`, `data_not_available`, and `queries` |
| `decomposer_rN.json` | One decomposer call | User prompt, cache-hit status, reasoning, and `queries` |
| `schema_descriptions.json` | All schema-description calls | Per agent: name, cache-hit status, reasoning, and generated descriptions |
| `discovery.json` | Entire discovery run | Queries/IDs per round, actual candidates per query, final agents, and stop reason |

All five LLM log types contain a separate `prompts` object. For individual calls,
it contains `user`. In relevance and schema-description logs, it contains an
object with `user` for each agent. Agent entries are stored separately under
`agents`. The rendered user prompt is retained. Reasoning comes unchanged from
the actual SDK conversation, including on cache hits. If no readable reasoning
was supplied, the value is empty (`null`); no explanation is generated.

Each boundary and individual relevance decision contains `relevance_ground_truth`. The reference
comes from `extra.relevant_data_agents` in the original input query: `true` for
listed agents and `false` for other agents. If the reference list is missing,
the value is `null`; an explicitly empty list produces `false`. This annotation
also applies to subquery windows and cache hits but describes relevance to the
original query. It is used only for logging, never in LLM prompts or cache keys.

Round, query, and window expansion are linked through filenames and query IDs.
`wK` is the window index: `w0` is the initial window, `w1` the first expanded
window, and so on. The existing output directory associates these files with
the run. Logging metadata is added outside the hashed LLM arguments so existing
cache entries remain reusable.

**Boundary edge cases.** The first decision for a rank remains effective even
if an expansion produces a different decision. Already confirmed agents may
appear in another window but are not forwarded to individual checks again.
The original filter could default to false for a rank with no decision in any
prior boundary response. Each response is now validated against all ranks
actually shown before its decisions are accepted. Missing decisions, duplicate
ranks, or decisions for unshown ranks cause the invalid response and validation
error to be logged and discovery to abort. Parallel boundary checks are stopped.
Gaps in the ranks of an expanded window are allowed: validation covers the shown
subset, not the entire numeric range.

The actual LLM response and its handling by the filter remain distinguishable.
Additional annotations are limited to differing decisions or already confirmed
agents. The original proposal to log missing decisions as null and continue
with a false default was replaced by mandatory completeness validation.

**Invalid boundary response.** Discovery aborts with a clear error message.

## Verification

All 18 tests in the suite pass. Coverage includes multiple rounds, expanded
windows, grouping, query association, Decomposer, schema descriptions, old cache
payloads without a cache-hit field, aborts for missing/duplicate/unknown ranks,
and cancellation of parallel calls. Lint and type checks for the changed modules
also pass.

Additional tests cover ground-truth labels from the normal input path, missing
versus empty reference lists, and changed labels with fully cached LLM results.
They also verify prompt association by agent, suppression of additional logs and
collector activity with logging disabled, and mandatory boundary validation
remaining active.

- A discovery run with multiple phases can be traced through its JSON files by
  round, query, window expansion, candidate, and final agent.
- Replaying the same run with a complete cache preserves decisions and reasoning,
  marks cache hits, and requires no new model calls.
- Missing, duplicate, or unshown boundary ranks abort before candidate selection,
  including when responses are cached.
- Expanded windows that omit previously rejected ranks require decisions only
  for the subset actually shown; gaps in the rank sequence are valid.
- Relevance decisions in a round share the `agents` array; complete user prompts
  are separately foldable under `prompts`.

An ADR is not currently needed: no costly-to-reverse architecture decision has
been made between substantive alternatives.

## Extension: prompt objects and logging toggle

The new requirement supersedes the earlier prompt exclusions for individual
relevance checks and schema descriptions. Every logged LLM call includes its
prompt in a separate JSON object so a viewer can fold it. All six additional
discovery log types are controlled by one toggle. This extension has been
confirmed and implemented:

1. **Prompt structure:** A separate `prompts` object in each file. For individual
   calls it contains `user`; in grouped agent files it contains an object with
   `user` for each agent. The original agent arrays are under `agents`, alongside
   `prompts`.
2. **Toggle:** `discovery.decision_logging` defaults to `true`, preserving the
   existing behavior. `false` suppresses all six new files and collection of
   their prompt/reasoning payloads. Mandatory boundary validation remains active.
3. **Overview:** `discovery.json` remains the flow overview. Actual prompts are
   stored in the five LLM log types. The overview has no LLM call of its own and
   therefore no LLM prompt of its own.

The agreed prompt scope remains the rendered user prompt. User prompts are
available in the SDK conversation even on hits for older cache entries.
Rendered instructions and user messages are also available in the runner before
cache lookup; both are part of the existing cache key. Logging metadata and
the toggle must not change that key.

## Cache: stored content and association

The current LLM runner stores an `AgentRunResult` as a pickle value. It contains
the structured decision (`output`), SDK conversation (`continuation_input`),
and usage. The conversation may contain reasoning items. The runner passes the
decision and conversation to `AGENT_COMPLETED` even on cache hits. A compact log
export can therefore use the same path for fresh and reused results.

For Chat Completions, the pinned Agents SDK version 0.20.0 copies
`reasoning_content` unchanged into `reasoning.summary[].text`. The name
`summary` does not mean the SDK shortened that text. Readable thinking blocks
may also appear in `reasoning.content`; the existing Markdown renderer reads
only `summary`. An export must account for the readable reasoning fields
actually present.

| Required information | From the stored result | Available when discovery runs again |
| --- | --- | --- |
| Decision, coverage, or new queries | Yes, in `output` | Yes |
| Reasoning emitted by the SDK | If originally present in `continuation_input` | Yes, from the stored result |
| Search query and emitted messages | In the stored conversation | Yes |
| Agent names behind boundary ranks | No separately stored mapping | Yes, from the current ranking |
| Discovery round and window expansion | No separate metadata | Yes, from the current filter flow |
| Cache hit | Hit status is determined per invocation | `Cache.get()` returns `found`; the runner reports the hit through its observer and `cache_hit` |

An old cache file alone is not a complete historical run record. Its filename
is a hash; the hashed arguments and call metadata are not separately stored.
Historical round association and boundary-to-agent mapping therefore cannot be
reliably reconstructed from that file alone. A replay obtains these associations
from the current discovery context. The cache cannot supply reasoning that was
not originally stored.

A pure cache replay requires every needed entry to exist. A throw-on-miss mode
can prevent new model calls when entries are missing. Logging identifiers should
be added outside the hashed call arguments to preserve existing cache matching.
The existing `load_cache_file()` helper expects an older wrapper structure and
is not a suitable reader for results stored directly by the current runner.

No real application cache files were found during the initial audit. The
configured cluster cache at `/mnt/labstore/.../.cache` is unavailable locally.
The storage structure and SDK conversion were inspected, but neither actual
reasoning in an existing cluster cache nor its completeness was verified.
