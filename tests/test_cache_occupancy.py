"""Occupancy measurement: the four allocated-or-free categories partition the pool, the
write cursor's resting point decides which side a request's unwritten slots fall on, and
external fragmentation only exists where the allocator can be short of a contiguous run.
"""
from paged_attn.bench.cache_occupancy import measure_cache_occupancy
from paged_attn.engine.request import Request, RequestState
from paged_attn.kv_cache.block_allocator import BlockAllocator, BlockTable
from paged_attn.kv_cache.contiguous_allocator import ContiguousBlockAllocator, ContiguousBlockTable

BLOCK_SIZE = 4
NUM_BLOCKS = 8
BYTES_PER_ENTRY = 10


def build_paged_request(
    request_id,
    allocator,
    prompt_length,
    max_new_tokens,
    written_tokens,
    state=RequestState.RUNNING,
):
    """
    Builds a request holding a paged block table with `written_tokens` slots filled.

    @param request_id: Identifier for the request.
    @param allocator: Paged pool to take blocks from.
    @param prompt_length: Prompt tokens, which with `max_new_tokens` fixes where the write
        cursor comes to rest.
    @param max_new_tokens: Token budget the request stops at.
    @param written_tokens: Slots already written, that is, the current cursor position.
    @param state: Scheduler state to report; the classification must ignore it.
    @return: Request with a live block table.
    """
    block_table = BlockTable(allocator)
    block_table.append_tokens(written_tokens)
    return Request(
        request_id=request_id,
        prompt_token_ids=[0] * prompt_length,
        max_new_tokens=max_new_tokens,
        arrival_time=0.0,
        state=state,
        block_table=block_table,
    )


def build_reserving_request(
    request_id,
    allocator,
    prompt_length,
    max_new_tokens,
    reservation_token_count,
    written_tokens,
    state=RequestState.RUNNING,
):
    """
    Builds a request holding one contiguous extent sized past what it will ever write,
    which is the Orca case the measurement has to attribute correctly.

    @param request_id: Identifier for the request.
    @param allocator: Extent pool to reserve from.
    @param prompt_length: Prompt tokens.
    @param max_new_tokens: Token budget the request stops at.
    @param reservation_token_count: Tokens the extent covers, normally far above the
        request's resting cursor.
    @param written_tokens: Slots already written.
    @param state: Scheduler state to report; the classification must ignore it.
    @return: Request with a live contiguous block table.
    """
    block_table = ContiguousBlockTable(allocator, reservation_token_count=reservation_token_count)
    block_table.append_tokens(written_tokens)
    return Request(
        request_id=request_id,
        prompt_token_ids=[0] * prompt_length,
        max_new_tokens=max_new_tokens,
        arrival_time=0.0,
        state=state,
        block_table=block_table,
    )


def test_categories_partition_the_pool():
    """Token state, internal fragmentation, reserved and free must sum to capacity."""
    allocator = BlockAllocator(num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE)
    requests = [
        build_paged_request(0, allocator, prompt_length=5, max_new_tokens=8, written_tokens=5),
        build_paged_request(1, allocator, prompt_length=7, max_new_tokens=1, written_tokens=7),
    ]
    occupancy = measure_cache_occupancy(0, 0.0, allocator, requests, [], BYTES_PER_ENTRY)

    assert occupancy.capacity_bytes == NUM_BLOCKS * BLOCK_SIZE * BYTES_PER_ENTRY
    assert (
        occupancy.token_state_bytes
        + occupancy.internal_fragmentation_bytes
        + occupancy.reserved_bytes
        + occupancy.free_bytes
        == occupancy.capacity_bytes
    )
    # The first request's cursor rests at 12, past its 8 allocated slots, so its 3 unwritten
    # slots are reserved. The second rests at 7, so the 8th slot of its last block is dead.
    assert occupancy.token_state_bytes == 12 * BYTES_PER_ENTRY
    assert occupancy.reserved_bytes == 3 * BYTES_PER_ENTRY
    assert occupancy.internal_fragmentation_bytes == 1 * BYTES_PER_ENTRY


def test_unwritten_slots_split_at_the_resting_cursor():
    """
    Slots the cursor will still reach are reserved; slots past where it stops are internal
    fragmentation, even though the request is running and holds both.
    """
    allocator = BlockAllocator(num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE)
    # 5 written tokens occupy two blocks, so three of the eight slots are unwritten. A
    # budget of 8 puts the resting cursor at 12, beyond every slot held.
    growing = measure_cache_occupancy(
        0,
        0.0,
        allocator,
        [build_paged_request(0, allocator, prompt_length=5, max_new_tokens=8, written_tokens=5)],
        [],
        BYTES_PER_ENTRY,
    )
    assert growing.token_state_bytes == 5 * BYTES_PER_ENTRY
    assert growing.reserved_bytes == 3 * BYTES_PER_ENTRY
    assert growing.internal_fragmentation_bytes == 0

    allocator = BlockAllocator(num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE)
    # A budget of 1 puts the resting cursor at 5, exactly where it already is, so the same
    # three slots can never be written.
    done_growing = measure_cache_occupancy(
        0,
        0.0,
        allocator,
        [build_paged_request(0, allocator, prompt_length=5, max_new_tokens=1, written_tokens=5)],
        [],
        BYTES_PER_ENTRY,
    )
    assert done_growing.token_state_bytes == 5 * BYTES_PER_ENTRY
    assert done_growing.reserved_bytes == 0
    assert done_growing.internal_fragmentation_bytes == 3 * BYTES_PER_ENTRY


def test_classification_ignores_request_state():
    """
    The same allocation reports the same split whether the request is running or finished.
    Keying off the state instead reported a reservation's dead space as reserved for the
    whole run and relabelled it only on the single finished step.
    """
    rows = []
    for state in (RequestState.RUNNING, RequestState.FINISHED):
        allocator = ContiguousBlockAllocator(num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE)
        request = build_reserving_request(
            0,
            allocator,
            prompt_length=4,
            max_new_tokens=4,
            reservation_token_count=4 * BLOCK_SIZE,
            written_tokens=4,
            state=state,
        )
        rows.append(measure_cache_occupancy(0, 0.0, allocator, [request], [], BYTES_PER_ENTRY))

    running, finished = rows
    assert running.internal_fragmentation_bytes == finished.internal_fragmentation_bytes
    assert running.reserved_bytes == finished.reserved_bytes
    assert running.token_state_bytes == finished.token_state_bytes
    # The extent covers 16 slots; the cursor rests at 7, so 9 slots are dead on arrival.
    assert running.internal_fragmentation_bytes == 9 * BYTES_PER_ENTRY


def test_reserved_drains_while_internal_fragmentation_holds():
    """
    As a reserving request generates, reserved space shrinks toward zero while the dead
    part of its extent stays exactly where it was, which is what makes it a level on the
    occupancy series rather than a spike on the finishing step.
    """
    samples = []
    for written_tokens in (4, 7):
        allocator = ContiguousBlockAllocator(num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE)
        request = build_reserving_request(
            0,
            allocator,
            prompt_length=4,
            max_new_tokens=4,
            reservation_token_count=4 * BLOCK_SIZE,
            written_tokens=written_tokens,
        )
        samples.append(measure_cache_occupancy(0, 0.0, allocator, [request], [], BYTES_PER_ENTRY))

    early, late = samples
    assert early.reserved_bytes == 3 * BYTES_PER_ENTRY
    assert late.reserved_bytes == 0
    assert early.internal_fragmentation_bytes == late.internal_fragmentation_bytes


def test_fixed_size_pool_reports_no_external_fragmentation():
    """A paged pool hands out single blocks, so no free block is ever unusable."""
    allocator = BlockAllocator(num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE)
    occupancy = measure_cache_occupancy(
        0,
        0.0,
        allocator,
        [build_paged_request(0, allocator, prompt_length=5, max_new_tokens=8, written_tokens=5)],
        [],
        BYTES_PER_ENTRY,
        minimum_pending_block_demand=2,
    )
    assert occupancy.external_fragmentation_bytes == 0


def test_contiguous_pool_reports_free_space_too_scattered_to_use():
    """
    Freeing a short reservation between two long ones leaves a run shorter than the pending
    demand, and those free blocks are external fragmentation even though they are free.
    """
    allocator = ContiguousBlockAllocator(num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE)
    first = ContiguousBlockTable(allocator, reservation_token_count=2 * BLOCK_SIZE)
    middle = ContiguousBlockTable(allocator, reservation_token_count=2 * BLOCK_SIZE)
    last = ContiguousBlockTable(allocator, reservation_token_count=2 * BLOCK_SIZE)
    middle.free()

    holder = Request(
        request_id=0,
        prompt_token_ids=[0] * BLOCK_SIZE,
        max_new_tokens=1,
        arrival_time=0.0,
        state=RequestState.RUNNING,
        block_table=first,
    )
    first.append_tokens(BLOCK_SIZE)
    occupancy = measure_cache_occupancy(
        0, 0.0, allocator, [holder], [], BYTES_PER_ENTRY, minimum_pending_block_demand=3
    )

    # Two free blocks sit in the hole and two at the tail; neither run can hold three.
    assert occupancy.external_fragmentation_bytes == 4 * BLOCK_SIZE * BYTES_PER_ENTRY
    assert occupancy.external_fragmentation_bytes <= occupancy.free_bytes
    assert last.num_tokens == 0
