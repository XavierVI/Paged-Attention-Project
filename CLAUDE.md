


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



# Additional Constraints for Class Project
Assignment Goals
- Gain experience defining a modest research question in operating and distributed systems and stating it as a hypothesis that an experiment can confirm or refute. (Required)
- Gain experience designing and conducting a reproducible systems experiment, including choosing baselines, workloads, and metrics. (Required)
- Gain experience writing a technical report that documents an experiment and its findings, including findings that do not support the original hypothesis. (Required)
- Gain experience using AI agents to rapidly extend and instrument existing system software code bases. (Required)

## Project Overview
The final project asks you to answer one simple research question about system software in six weeks. Each project tests a clear hypothesis that does one of the following: (1) builds on an existing class assignment, (2) reproduces a finding from a paper we have studied or will study this semester, or (3) examines a modest extension of existing work. Six weeks is not enough time to build a new system from scratch, so you are expected to start from existing source code bases, either our class assignments or publicly available systems, and to use AI agents aggressively to modify, instrument, and test them.

By hypothesis, we mean a specific, measurable prediction about how a system will behave, stated before you run the experiment that tests it. "Raft makes the file system slower" is not a hypothesis in this sense; "Replicating LFS writes across three Raft replicas on one machine increases median 4KB write latency by at least a factor of two, while median read latency served by the leader stays within 10% of the unreplicated system" is. A hypothesis does not need to be correct. A well-designed experiment that refutes your hypothesis, together with an explanation of why the system behaved as it did, is a successful project.

## The project proceeds in three two-week steps:
Proposal (November 6 to November 20): Work with me to define a research question, a hypothesis, and a plan to test it, and write that plan up as a 2-3 page proposal (up to 4 pages for pairs). Aim to have a draft I have commented on by November 16 so that you can begin implementation then.
Implementation (November 16 to November 30): Implement the changes, instrumentation, and experiment harness your proposal describes, using AI agents as heavily as is useful. By the end of this step you should have run at least a small-scale version of each experiment end to end, and you will turn in a status update describing what works, what does not, and how your plan has changed.
Evaluation and Report (November 30 to December 11): Run the full experiments, analyze the results against your hypothesis, and write a report documenting the project and its findings.

Clearly defined: You can state the question and hypothesis in two or three sentences, and the hypothesis names the system, the metric, and the conditions under which you will measure it.
Achievable: One student (or two, for a pair) can implement, measure, and write it up in four weeks of part-time work with AI assistance, and a smaller fallback version still tests part of the hypothesis.
Achievable: One student (or two, for a pair) can implement, measure, and write it up in four weeks of part-time work with AI assistance, and a smaller fallback version still tests part of the hypothesis.
Built on software you can use: You have already obtained, built, and run the code base you will start from, on hardware you will have access to through December 11. Do not plan around a GPU, cluster, license, or data set you do not yet have.
Measurable: You know which numbers you will report, how you will collect them, and what you will compare them against before you write any code.

## Example Projects
The following examples show the scale of project I expect and how each topic can be turned into a testable hypothesis. You may propose one of these, a variant of one, or a project of your own that meets the requirements above.
- Paged key-value cache for a simple LLM: Add a key-value (KV) cache to an existing minimal LLM inference implementation (e.g., llama2.c or nanoGPT) and then convert it to fixed-size pages in the style of - - PagedAttention. A hypothesis might predict that the KV cache changes per-token decode time from growing linearly with sequence length to roughly constant, and that paged allocation wastes less than 10% of cache memory compared to preallocating a contiguous maximum-length cache per request.
- Reproducing vLLM memory fragmentation results: Kwon et al. report that existing serving systems use only 20.4%-38.2% of KV cache memory to store token state, compared to 96.3% for vLLM. Reproduce this comparison on local hardware with smaller models, for example by instrumenting vLLM and a contiguous-allocation baseline, and test whether the gap persists at the model sizes and batch sizes your hardware supports.
- The cost of distributing LFS: The GLFS assignment wraps the LFS assignment in a gRPC server and a client library that mirrors the LFS_Log interface, which makes it a ready-made foundation for distributed file system projects. Write simple benchmarks (for example, file creation, sequential and random reads and writes of varying sizes, and directory lookups) and run them against local LFS and against GLFS with the server on the same machine and on a different machine. A hypothesis might predict how much of each operation's latency comes from RPC overhead versus LFS itself, and at what operation size the network cost stops dominating. Note that the GLFS skeleton defines only the lookup and stat RPCs, so budget time to complete the rest.
- Raft replication for GLFS: Starting from the GLFS assignment, replicate file system operations through an existing Raft library (e.g., hashicorp/raft or etcd-io/raft), or replicate only metadata operations and compare that against replicating both data and metadata. A hypothesis might predict the latency and bandwidth cost of consensus as a function of operation size and replica count, and identify which component (network round trips, log persistence, or LFS itself) dominates that cost.
- A cleaner for LFS: Design and demonstrate an initial segment cleaner for the LFS assignment. A hypothesis might predict how the cleaner's write cost varies with disk utilization under a uniform overwrite workload, compared against the curves Rosenblum and Ousterhout report for Sprite LFS, or whether a cost-benefit cleaning policy outperforms a greedy policy on a workload with hot and cold files.
