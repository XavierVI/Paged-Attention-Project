"""A single generation request and the per-request bookkeeping the scheduler needs."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from paged_attn.kv_cache.block_allocator import BlockTable


class RequestState(Enum):
    """Where a request sits in the scheduler: queued, holding blocks, or done."""

    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Request:
    """
    One generation request, tracking both its tokens and the scheduling events it went
    through so the benchmark can attribute latency to queueing versus preemption.

    The cache invariant is that the blocks hold `prompt_token_ids` followed by all but the
    last of `generated_token_ids`: the newest sampled token is written only on the decode
    step that feeds it back in. Preemption therefore just frees the block table, and
    re-admission recomputes exactly those cached tokens.

    All times are seconds measured from the start of the run, so an open-loop arrival
    process can be replayed against engines of different speeds. `admission_step` is kept
    alongside `admission_time` because the last-come-first-served victim rule wants a
    discrete admission order.
    """

    request_id: int
    prompt_token_ids: list[int]
    max_new_tokens: int
    arrival_time: float
    state: RequestState = RequestState.WAITING
    block_table: BlockTable | None = None
    generated_token_ids: list[int] = field(default_factory=list)
    token_times: list[float] = field(default_factory=list)
    admission_time: float | None = None
    admission_step: int | None = None
    finish_time: float | None = None
    preemption_count: int = 0
    recomputed_token_count: int = 0

    @property
    def prompt_length(self) -> int:
        """
        Tokens in the prompt, the quantity a shortest-prompt-first policy orders on.

        @return: Length of the prompt in tokens.
        """
        return len(self.prompt_token_ids)

    @property
    def context_length(self) -> int:
        """
        Tokens currently cached, which is what the request's KV footprint is proportional to.

        @return: Cached token count, zero while the request holds no blocks.
        """
        return 0 if self.block_table is None else self.block_table.num_tokens

    @property
    def final_write_cursor(self) -> int:
        """
        Highest number of tokens this request's cache will ever hold, which is where its
        write cursor comes to rest. One below the total token count because the newest
        sampled token is written on the following decode step, and after the last step
        there is no following step.

        Known at arrival, since the trace fixes `max_new_tokens`. Slots at or above this
        index can never be written, whatever state the request is in, which is what
        separates internal fragmentation from reserved space.

        @return: Resting value of the write cursor, in tokens.
        """
        return self.prompt_length + self.max_new_tokens - 1

    @property
    def is_finished(self) -> bool:
        """
        Whether the request has produced its full token budget.

        @return: True once `max_new_tokens` tokens have been generated.
        """
        return len(self.generated_token_ids) >= self.max_new_tokens

    @property
    def pending_token_id(self) -> int:
        """
        The token sampled but not yet written to the cache, fed in on the next decode step.

        @return: Most recently generated token identifier.
        """
        return self.generated_token_ids[-1]

    def cached_token_ids(self) -> list[int]:
        """
        Rebuilds the token sequence a prefill must write to restore this request, which is
        the prompt plus every generated token except the pending one.

        @return: Token identifiers in position order.
        """
        return self.prompt_token_ids + self.generated_token_ids[:-1]
