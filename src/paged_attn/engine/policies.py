"""Scheduling policies: who gets admitted next, and who gets preempted under pressure.

A policy is the pair of decisions the paper leaves open (§4.5): the order the waiting
queue is drained in, and which running sequence gives up its blocks when the pool runs
dry. Recovery is always recompute, so a preempted request simply returns to the queue.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from paged_attn.engine.request import Request


def order_by_arrival(requests: list[Request]) -> list[Request]:
    """
    Orders the waiting queue first-come-first-served.

    @param requests: Waiting requests, in any order.
    @return: The same requests ordered by arrival time, then request identifier.
    """
    return sorted(requests, key=lambda request: (request.arrival_time, request.request_id))


def order_by_prompt_length(requests: list[Request]) -> list[Request]:
    """
    Orders the waiting queue shortest-prompt-first, which trades head-of-line blocking for
    unfairness to long prompts. This orders by KV footprint, not by service time: true
    shortest-job-first would need the output length, which is not knowable in advance.

    @param requests: Waiting requests, in any order.
    @return: The same requests ordered by prompt length, then arrival time.
    """
    return sorted(requests, key=lambda request: (request.prompt_length, request.arrival_time))


def select_last_admitted(running: list[Request]) -> Request:
    """
    Picks the most recently admitted request as the preemption victim, the last-come
    first-served rule vLLM uses because the newest sequence has the least work to redo.

    @param running: Requests currently holding blocks; must be non-empty.
    @return: The victim to preempt.
    """
    return max(running, key=lambda request: (request.admission_step, request.request_id))


def select_longest_context(running: list[Request]) -> Request:
    """
    Picks the longest-context request as the preemption victim, which frees the most blocks
    per preemption but pays the largest recompute bill to restore it.

    @param running: Requests currently holding blocks; must be non-empty.
    @return: The victim to preempt.
    """
    return max(running, key=lambda request: (request.context_length, request.request_id))


@dataclass(frozen=True)
class SchedulingPolicy:
    """
    One scheduling configuration: queue order, victim rule, and whether the engine admits
    mid-flight or only between batches.

    With `admits_continuously` false the engine is a static-batching baseline: it fills a
    batch, runs it to completion, and only then admits again, so preemption never fires.
    """

    name: str
    order_waiting_requests: Callable[[list[Request]], list[Request]]
    select_preemption_victim: Callable[[list[Request]], Request]
    admits_continuously: bool = True


CONTINUOUS_FCFS_LAST_COME_FIRST_SERVED = SchedulingPolicy(
    name="continuous-fcfs-lcfs",
    order_waiting_requests=order_by_arrival,
    select_preemption_victim=select_last_admitted,
)
CONTINUOUS_FCFS_LONGEST_CONTEXT = SchedulingPolicy(
    name="continuous-fcfs-longest",
    order_waiting_requests=order_by_arrival,
    select_preemption_victim=select_longest_context,
)
CONTINUOUS_SHORTEST_PROMPT_FIRST = SchedulingPolicy(
    name="continuous-shortest-prompt-lcfs",
    order_waiting_requests=order_by_prompt_length,
    select_preemption_victim=select_last_admitted,
)
STATIC_BATCHING = SchedulingPolicy(
    name="static-fcfs",
    order_waiting_requests=order_by_arrival,
    select_preemption_victim=select_last_admitted,
    admits_continuously=False,
)

ALL_POLICIES = (
    CONTINUOUS_FCFS_LAST_COME_FIRST_SERVED,
    CONTINUOUS_FCFS_LONGEST_CONTEXT,
    CONTINUOUS_SHORTEST_PROMPT_FIRST,
    STATIC_BATCHING,
)
