"""Engine behaviour under memory pressure: every request finishes, nothing leaks, and
preemption plus recompute changes only timing, never output.
"""
import time

import torch

from paged_attn.engine.engine import InferenceEngine
from paged_attn.engine.policies import (
    CONTINUOUS_FCFS_LAST_COME_FIRST_SERVED,
    CONTINUOUS_FCFS_LONGEST_CONTEXT,
    STATIC_BATCHING,
    select_last_admitted,
    select_longest_context,
)
from paged_attn.engine.request import Request, RequestState
from paged_attn.kv_cache.block_allocator import BlockAllocator
from paged_attn.kv_cache.contiguous_allocator import RESERVATION_RULES, BuddyBlockAllocator
from paged_attn.model.config import ModelConfig
from paged_attn.model.transformer import PagedTransformer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BLOCK_SIZE = 4
PROMPT_LENGTHS = [6, 8, 10, 12]
MAX_NEW_TOKENS = 8
TINY_CONFIG = ModelConfig(
    vocab_size=97, hidden_size=64, num_layers=3, num_attention_heads=8,
    num_kv_heads=2, intermediate_size=128, max_position_embeddings=64,
)


def build_engine(
    num_blocks, policy, max_batch_size=4, arrival_times=None, reservation_rule=None
):
    """
    Builds a tiny engine with one request per entry in `PROMPT_LENGTHS`.

    @param num_blocks: Blocks in the pool, the knob that creates memory pressure.
    @param policy: Scheduling policy to run under.
    @param max_batch_size: Concurrency cap.
    @param arrival_times: Arrival time in seconds per request, defaulting to all at zero.
    @param reservation_rule: Reservation rule for the Orca baselines, which also selects the
        buddy pool they allocate from. None runs paged allocation.
    @return: Engine with its requests already queued.
    """
    torch.manual_seed(0)
    model = PagedTransformer(TINY_CONFIG).to(DEVICE).to(torch.float32).eval()
    cache = model.new_cache(num_blocks, BLOCK_SIZE, torch.float32, DEVICE)
    if reservation_rule is None:
        allocator = BlockAllocator(num_blocks=num_blocks, block_size=BLOCK_SIZE)
    else:
        allocator = BuddyBlockAllocator(num_blocks=num_blocks, block_size=BLOCK_SIZE)
    engine = InferenceEngine(
        model, cache, allocator, policy, max_batch_size, reservation_rule=reservation_rule
    )

    generator = torch.Generator().manual_seed(1)
    for request_id, prompt_length in enumerate(PROMPT_LENGTHS):
        prompt = torch.randint(
            0, TINY_CONFIG.vocab_size, (prompt_length,), generator=generator
        ).tolist()
        engine.add_request(
            Request(
                request_id=request_id,
                prompt_token_ids=prompt,
                max_new_tokens=MAX_NEW_TOKENS,
                arrival_time=0.0 if arrival_times is None else arrival_times[request_id],
            )
        )
    return engine


def test_every_request_finishes_and_all_blocks_return():
    """A roomy pool runs every request to its token budget and leaves the pool empty."""
    engine = build_engine(num_blocks=64, policy=CONTINUOUS_FCFS_LAST_COME_FIRST_SERVED)
    engine.run()

    assert len(engine.finished) == len(PROMPT_LENGTHS)
    assert all(request.state is RequestState.FINISHED for request in engine.finished)
    assert all(
        len(request.generated_token_ids) == MAX_NEW_TOKENS for request in engine.finished
    )
    assert engine.allocator.num_free_blocks == engine.allocator.num_blocks
    assert engine.preemption_count == 0
    assert len(engine.collect_token_rows()) == len(PROMPT_LENGTHS) * MAX_NEW_TOKENS


def test_tight_pool_preempts_and_still_finishes():
    """A pool too small for the whole batch forces preemption without losing requests."""
    engine = build_engine(num_blocks=8, policy=CONTINUOUS_FCFS_LAST_COME_FIRST_SERVED)
    engine.run()
    request_rows = engine.collect_request_rows()

    assert engine.preemption_count > 0
    assert sum(row["recomputed_tokens"] for row in request_rows) > 0
    assert len(engine.finished) == len(PROMPT_LENGTHS)
    assert engine.allocator.num_free_blocks == engine.allocator.num_blocks


def test_preemption_does_not_change_generated_tokens():
    """Recompute restores a request exactly, so output matches an unpreempted run."""
    roomy = build_engine(num_blocks=64, policy=CONTINUOUS_FCFS_LAST_COME_FIRST_SERVED)
    roomy.run()
    tight = build_engine(num_blocks=8, policy=CONTINUOUS_FCFS_LAST_COME_FIRST_SERVED)
    tight.run()

    assert tight.preemption_count > 0
    roomy_tokens = {request.request_id: request.generated_token_ids for request in roomy.finished}
    tight_tokens = {request.request_id: request.generated_token_ids for request in tight.finished}
    assert roomy_tokens == tight_tokens


def test_static_batching_admits_only_between_batches():
    """The static baseline fills a batch and drains it before admitting again."""
    engine = build_engine(num_blocks=64, policy=STATIC_BATCHING, max_batch_size=2)
    engine.run()

    admission_steps = sorted({request.admission_step for request in engine.finished})
    assert len(admission_steps) == 2  # four requests, two at a time
    # No request is admitted while an earlier batch is still generating.
    first_batch_finish = max(
        request.finish_time
        for request in engine.finished
        if request.admission_step == admission_steps[0]
    )
    assert engine.finished[-1].admission_time > first_batch_finish


def test_requests_wait_for_their_arrival_time():
    """A request that arrives later is not admitted before its arrival time."""
    engine = build_engine(
        num_blocks=64,
        policy=CONTINUOUS_FCFS_LAST_COME_FIRST_SERVED,
        arrival_times=[0.0, 0.0, 0.25, 0.25],
    )
    engine.run()

    for request in engine.finished:
        assert request.admission_time >= request.arrival_time
    # The late pair cannot have been admitted in the opening step.
    late_admissions = [request.admission_step for request in engine.finished[-2:]]
    assert min(late_admissions) > 0


def test_victim_rules_pick_the_sequences_they_name():
    """Last-come-first-served picks the newest admission; longest-context picks the biggest."""
    engine = build_engine(num_blocks=64, policy=CONTINUOUS_FCFS_LONGEST_CONTEXT)
    engine.step()  # admits every request, so contexts differ by prompt length

    newest = select_last_admitted(engine.running)
    longest = select_longest_context(engine.running)
    assert newest.admission_step == max(
        request.admission_step for request in engine.running
    )
    assert longest.context_length == max(request.context_length for request in engine.running)


def test_reserving_allocator_runs_every_request_without_preempting():
    """
    An extent covering the whole sequence is taken at admission, so decode never asks the
    pool for anything and no request is ever a preemption victim. Every extent still has to
    come back, which is what catches a leak in the contiguous release path.
    """
    engine = build_engine(
        num_blocks=64,
        policy=CONTINUOUS_FCFS_LAST_COME_FIRST_SERVED,
        reservation_rule=RESERVATION_RULES["model-maximum"],
    )
    engine.run()
    request_rows = engine.collect_request_rows()

    assert len(engine.finished) == len(PROMPT_LENGTHS)
    assert all(
        len(request.generated_token_ids) == MAX_NEW_TOKENS for request in engine.finished
    )
    assert engine.preemption_count == 0
    assert sum(row["recomputed_tokens"] for row in request_rows) == 0
    assert engine.allocator.num_free_blocks == engine.allocator.num_blocks


def test_reservation_waste_is_visible_before_any_request_finishes():
    """
    The measurement has to report a reservation's dead space while its request is still
    running. Reserving the model maximum for a sequence that stops far short of it is the
    waste the paper attributes to Orca, and paged allocation must show almost none of it.
    """
    reserving = build_engine(
        num_blocks=64,
        policy=CONTINUOUS_FCFS_LAST_COME_FIRST_SERVED,
        reservation_rule=RESERVATION_RULES["model-maximum"],
    )
    reserving.run()
    paged = build_engine(num_blocks=64, policy=CONTINUOUS_FCFS_LAST_COME_FIRST_SERVED)
    paged.run()

    # The opening step has admitted requests but finished none, so a state-keyed rule would
    # report nothing dead here.
    assert reserving.occupancy_samples[0].internal_fragmentation_bytes > 0
    assert paged.occupancy_samples[0].internal_fragmentation_bytes == 0

    def mean_internal_fragmentation(engine):
        samples = engine.occupancy_samples
        return sum(sample.internal_fragmentation_bytes for sample in samples) / len(samples)

    # Paged waste is bounded by one block per sequence; a model-maximum reservation is not.
    assert mean_internal_fragmentation(reserving) > 10 * mean_internal_fragmentation(paged)


def test_stored_rows_are_raw_measurements():
    """
    The engine reports clock readings and per-token times, not latencies or percentiles, so
    every summary stays a query against the stored rows.
    """
    engine = build_engine(num_blocks=64, policy=CONTINUOUS_FCFS_LAST_COME_FIRST_SERVED)
    configuration = engine.run()

    assert set(configuration) == {
        "policy", "num_blocks", "block_size", "max_batch_size",
        "reservation_rule", "steps", "wall_seconds",
    }

    request_row = engine.collect_request_rows()[0]
    # Timestamps, not durations: a latency is a difference the reader takes.
    assert request_row["arrival_time_s"] <= request_row["admission_time_s"]
    assert request_row["admission_time_s"] <= request_row["first_token_time_s"]
    assert request_row["first_token_time_s"] <= request_row["finish_time_s"]
    assert not any(key.endswith("_ms") for key in request_row)

    token_rows = engine.collect_token_rows()
    assert len(token_rows) == len(PROMPT_LENGTHS) * MAX_NEW_TOKENS
    first_request_times = [
        row["token_time_s"] for row in token_rows if row["request_id"] == 0
    ]
    assert len(first_request_times) == MAX_NEW_TOKENS
    assert first_request_times == sorted(first_request_times)


def test_queue_depth_counts_only_arrived_requests():
    """
    A request whose arrival time is still in the future is not queued. Counting the whole
    waiting list reported the entire remaining workload as queued on the opening step.
    """
    engine = build_engine(
        num_blocks=64,
        policy=CONTINUOUS_FCFS_LAST_COME_FIRST_SERVED,
        arrival_times=[0.0, 0.0, 30.0, 30.0],
    )
    # `run` starts this clock; stepping directly leaves it at zero, which would put every
    # arrival in the past.
    engine.run_start_time = time.perf_counter()
    engine.step()

    assert engine.occupancy_samples[0].queued_request_count == 0
    assert engine.occupancy_samples[0].running_request_count == 2
    assert len(engine.waiting) == 2
