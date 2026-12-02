# Collaborative Query Processing

The system answers a query using independent data sources. Discovery identifies
which sources can contribute before planning and execution.

## Language

**Data agent**:
An independently queryable data source identified by its unique agent name.
_Avoid_: LLM role, boundary rank

**Boundary candidate**:
A **Data agent** retained by a boundary decision for a search query and passed
to an individual relevance check, excluding agents already confirmed.
_Avoid_: Confirmed agent, final selection

**Confirmed agent**:
A **Data agent** accepted by the individual relevance check as able to contribute
to the original query through at least one matched search query.
_Avoid_: Boundary candidate

**Relevance ground truth**:
The reference set of **Data agents** known to contribute to the original query,
used to evaluate discovery decisions.
_Avoid_: Model relevance decision

**Discovery round**:
An iteration that searches for data relevant to the current queries and, when
candidates exist, checks their individual relevance and the resulting coverage.
_Avoid_: Boundary expansion, LLM turn

**Boundary expansion**:
An enlargement of the **Boundary window** examined for one search query within
a **Discovery round**.
_Avoid_: Discovery round

**Boundary window**:
The ranked set of **Data agents** shown together for relevance assessment against
one search query.
_Avoid_: Discovery round

**Discovery completeness**:
The judgment that the **Confirmed agents** collectively cover all data needs
of the original query.
_Avoid_: Execution completeness, result completeness
