"""DuckDB store for experiment output: one row per run, per scheduler step, per request, and
per generated token.

Nothing stored here is aggregated. `runs` holds only configuration, so it carries no
quantity that could also be computed from the rows beneath it; every measurement lives at
the finest grain it was taken at, and every mean, total and percentile is a query. That is
why the per-token series is stored in full rather than as a mean and a p99: a stored
percentile cannot be re-cut by request, by policy or by time window, and a stored mean
cannot be re-weighted by step duration.

The per-step occupancy series is the bulk of the data and is always read by group -- mean
internal fragmentation per policy, occupancy over time for one run -- which is what a
columnar store is for.

Writes are keyed by a `run_id` derived from the configuration and seed, and every table for
one run is written in a single transaction that first deletes any earlier rows under that
key. Re-running a configuration therefore replaces it rather than appending a duplicate,
and a run that dies partway through leaves the database as it was.
"""
from __future__ import annotations

import hashlib
import pathlib

import duckdb
import pyarrow

# Arrow type for each SQL type used above, so a batch is built with the table's exact schema
# instead of whatever Arrow would infer from the first values it sees.
ARROW_TYPES = {
    "TEXT": pyarrow.string(),
    "BIGINT": pyarrow.int64(),
    "DOUBLE": pyarrow.float64(),
    "TIMESTAMP": pyarrow.timestamp("us"),
}

RUN_COLUMNS = (
    ("run_id", "TEXT"),
    ("model", "TEXT"),
    ("dataset", "TEXT"),
    ("policy", "TEXT"),
    ("allocator", "TEXT"),
    ("seed", "BIGINT"),
    ("num_blocks", "BIGINT"),
    ("block_size", "BIGINT"),
    ("max_batch_size", "BIGINT"),
    ("num_requests", "BIGINT"),
    ("request_rate_per_second", "DOUBLE"),
    ("reservation_rule", "TEXT"),
    ("bytes_per_entry", "BIGINT"),
    ("capacity_bytes", "BIGINT"),
    ("steps", "BIGINT"),
    ("wall_seconds", "DOUBLE"),
    ("recorded_at", "TIMESTAMP"),
)

OCCUPANCY_COLUMNS = (
    ("run_id", "TEXT"),
    ("step_index", "BIGINT"),
    ("elapsed_seconds", "DOUBLE"),
    ("capacity_bytes", "BIGINT"),
    ("token_state_bytes", "BIGINT"),
    ("internal_fragmentation_bytes", "BIGINT"),
    ("reserved_bytes", "BIGINT"),
    ("external_fragmentation_bytes", "BIGINT"),
    ("free_bytes", "BIGINT"),
    ("used_blocks", "BIGINT"),
    ("free_blocks", "BIGINT"),
    ("minimum_pending_block_demand", "BIGINT"),
    ("running_request_count", "BIGINT"),
    ("queued_request_count", "BIGINT"),
)

# Clock readings, not latencies. Queue delay, time to first token and end-to-end time are
# each a difference between two of these columns and are taken in the query.
REQUEST_COLUMNS = (
    ("run_id", "TEXT"),
    ("request_id", "BIGINT"),
    ("prompt_length", "BIGINT"),
    ("max_new_tokens", "BIGINT"),
    ("final_write_cursor", "BIGINT"),
    ("arrival_time_s", "DOUBLE"),
    ("admission_time_s", "DOUBLE"),
    ("first_token_time_s", "DOUBLE"),
    ("finish_time_s", "DOUBLE"),
    ("admission_step", "BIGINT"),
    ("preemptions", "BIGINT"),
    ("recomputed_tokens", "BIGINT"),
)

# One row per generated token: the series every inter-token latency is derived from.
TOKEN_COLUMNS = (
    ("run_id", "TEXT"),
    ("request_id", "BIGINT"),
    ("token_index", "BIGINT"),
    ("token_time_s", "DOUBLE"),
)

TABLE_COLUMNS = {
    "runs": RUN_COLUMNS,
    "occupancy": OCCUPANCY_COLUMNS,
    "requests": REQUEST_COLUMNS,
    "tokens": TOKEN_COLUMNS,
}

RUN_IDENTITY_FIELDS = (
    "model",
    "dataset",
    "policy",
    "allocator",
    "seed",
    "num_blocks",
    "block_size",
    "max_batch_size",
    "num_requests",
    "request_rate_per_second",
)


def build_run_id(configuration: dict) -> str:
    """
    Derives the key that identifies one experimental cell, so repeating a configuration
    overwrites its previous result instead of adding a second copy.

    @param configuration: Run row containing at least every field in `RUN_IDENTITY_FIELDS`.
    @return: Twelve hex characters identifying this configuration and seed.
    """
    identity = "|".join(str(configuration[field]) for field in RUN_IDENTITY_FIELDS)
    return hashlib.sha1(identity.encode()).hexdigest()[:12]


class ExperimentDatabase:
    """
    Append target for experiment runs, one DuckDB file holding every run ever recorded.

    Not safe for two processes writing at once: DuckDB takes an exclusive lock on the file,
    so a parallel sweep needs one database per worker and a merge afterwards.
    """

    def __init__(self, path: pathlib.Path) -> None:
        """
        Opens or creates the database and makes sure every table exists.

        @param path: Database file; parent directories are created if missing.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.connection = duckdb.connect(str(path))
        for table_name, columns in TABLE_COLUMNS.items():
            column_definitions = ", ".join(f"{name} {sql_type}" for name, sql_type in columns)
            self.connection.execute(f"CREATE TABLE IF NOT EXISTS {table_name} ({column_definitions})")
            # Databases written before a column existed gain it here, with NULL in old rows.
            for name, sql_type in columns:
                self.connection.execute(
                    f"ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS {name} {sql_type}"
                )

    def record_run(
        self,
        run_row: dict,
        occupancy_rows: list[dict],
        request_rows: list[dict],
        token_rows: list[dict],
    ) -> str:
        """
        Writes one run's four row sets under a single key, in one transaction. Any rows
        previously stored for the same configuration and seed are deleted first.

        @param run_row: Configuration of the run; must cover `RUN_IDENTITY_FIELDS`.
        @param occupancy_rows: Per-step cache state, one row per scheduler step.
        @param request_rows: Per-request clock readings, one row per finished request.
        @param token_rows: Per-token clock readings, one row per generated token.
        @return: The `run_id` the rows were written under.
        """
        run_id = build_run_id(run_row)
        self.connection.execute("BEGIN TRANSACTION")
        try:
            for table_name in TABLE_COLUMNS:
                self.connection.execute(f"DELETE FROM {table_name} WHERE run_id = ?", [run_id])
            self._insert("runs", [{**run_row, "run_id": run_id}])
            self._insert("occupancy", [{**row, "run_id": run_id} for row in occupancy_rows])
            self._insert("requests", [{**row, "run_id": run_id} for row in request_rows])
            self._insert("tokens", [{**row, "run_id": run_id} for row in token_rows])
            self.connection.execute("COMMIT")
        except Exception:
            self.connection.execute("ROLLBACK")
            raise
        return run_id

    def _insert(self, table_name: str, rows: list[dict]) -> None:
        """
        Inserts rows into one table as a single Arrow batch, filling any column the caller
        omitted with NULL. A row-at-a-time `executemany` took minutes per run on the token table.

        @param table_name: Target table, a key of `TABLE_COLUMNS`.
        @param rows: Rows to insert; extra keys are ignored.
        """
        if not rows:
            return
        columns = TABLE_COLUMNS[table_name]
        batch = pyarrow.table(
            {name: [row.get(name) for row in rows] for name, _ in columns},
            schema=pyarrow.schema([(name, ARROW_TYPES[sql_type]) for name, sql_type in columns]),
        )
        column_list = ", ".join(name for name, _ in columns)
        self.connection.register("pending_batch", batch)
        try:
            self.connection.execute(
                f"INSERT INTO {table_name} ({column_list}) SELECT {column_list} FROM pending_batch"
            )
        finally:
            self.connection.unregister("pending_batch")

    def close(self) -> None:
        """Closes the connection, releasing the file lock."""
        self.connection.close()
