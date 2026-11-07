


# General Standards
The following rules apply to all work done in this repository, and by every agent and in every session. They are not suggestions and need to be followed in all cases, unless authorized by the user.


## General Programming
- Do not implement large changes (500+ lines of code) unless you are given permission to.
- Prefer integrating small, simple, and reusable interfaces over complex generalizations.
- Loosely follow UNIX design: a component, shell script, etc., serves one purpose and is supposed to play nicely with everything else.
- Do not add error handling at every level, as poor design needs to expose errors and work around them.
- All variables names must be spelled out in full and abbreviations are strictly prohibited, unless they are clearly related to some mathematical object.
- Names describe content, not type or shape.
- Booleans read as assertions.
- Functions are verb phrases naming the effect.
- No single letters as names, including loop variables unless it is clear what it is used for from context.


## Comments and Docstrings
Every function, method, and class gets a docstring.

Follow the convention already in this repo: a prose summary in 1-2 sentences only, then you are strictly required use to `@param` for each argument, and a `@return` if the function returns something. The following is an example:

```python
def aggregate_per_rank_durations(performance_dataframe, call_path_prefix):
    """
    Sums Caliper per-rank durations within a call-path subtree, then averages the
    resulting totals across ranks to produce one duration per run.

    @param performance_dataframe: Polars frame of raw Caliper records, one row per
        (run, rank, call path node).
    @param call_path_prefix: Call path subtree to aggregate, e.g. "cg/haloexchange".
    @return: Polars frame with one row per run and a single averaged duration column
        in seconds per process.
    """
```

Rules for the prose:
- Short. One to two sentences. If the summary needs a paragraph, the function is doing too much — split it.
- Describe the algorithm or intent, not a restatement of the code. "Ranks candidates by epistemic uncertainty and returns the top K" is useful. "Loops over candidates and appends to a list" is not.
- Document units, shapes, and orderings wherever they exist — seconds vs. milliseconds, `(batch_size, number_of_quantiles)`, "quantiles in the order declared in the config". These are the facts that actually cause bugs here.
- State non-obvious preconditions: which split a scaler was fit on, whether an input must already be transformed, whether a database connection is read-only.

Inline comments: use them for *why*, not *what*. A comment explaining a non-obvious choice, a domain constraint, or a subtle indexing rule earns its place; a comment narrating the line below it does not. Do not add banner comments or section dividers.


