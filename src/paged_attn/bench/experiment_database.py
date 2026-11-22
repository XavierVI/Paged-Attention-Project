"""DuckDB store for experiment output: one row per run, one per scheduler step, one per request.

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

RUN_COLUMNS = (
    ("run_id", "TEXT"),
    ("dataset", "TEXT"),
    ("policy", "TEXT"),
    ("allocator", "TEXT"),
    ("seed", "BIGINT"),
    ("num_blocks", "BIGINT"),
    ("block_size", "BIGINT"),
    ("max_batch_size", "BIGINT"),
    ("num_requests", "BIGINT"),
    ("request_rate_per_second", "DOUBLE"),
    ("bytes_per_entry", "BIGINT"),
    ("capacity_bytes", "BIGINT"),
    ("steps", "BIGINT"),
    ("wall_seconds", "DOUBLE"),
    ("generated_tokens", "BIGINT"),
    ("tokens_per_second", "DOUBLE"),
    ("requests_per_second", "DOUBLE"),
    ("preemptions", "BIGINT"),
    ("recomputed_tokens", "BIGINT"),
    ("mean_kv_utilization", "DOUBLE"),
    ("peak_kv_utilization", "DOUBLE"),
    ("mean_running_batch", "DOUBLE"),
    ("recorded_at", "TIMESTAMP"),
)

OCCUPANCY_COLUMNS = (
    ("run_id", "TEXT"),
    ("step_index", "BIGINT"),
    ("capacity_bytes", "BIGINT"),
    ("token_state_bytes", "BIGINT"),
    ("internal_fragmentation_bytes", "BIGINT"),
    ("reserved_bytes", "BIGINT"),
    ("external_fragmentation_bytes", "BIGINT"),
    ("free_bytes", "BIGINT"),
    ("running_request_count", "BIGINT"),
    ("waiting_request_count", "BIGINT"),
)

REQUEST_COLUMNS = (
    ("run_id", "TEXT"),
    ("request_id", "BIGINT"),
    ("prompt_length", "BIGINT"),
    ("generated_tokens", "BIGINT"),
    ("arrival_time_s", "DOUBLE"),
    ("queue_delay_ms", "DOUBLE"),
    ("time_to_first_token_ms", "DOUBLE"),
    ("mean_inter_token_ms", "DOUBLE"),
    ("p99_inter_token_ms", "DOUBLE"),
    ("end_to_end_ms", "DOUBLE"),
    ("preemptions", "BIGINT"),
    ("recomputed_tokens", "BIGINT"),
)

TABLE_COLUMNS = {
    "runs": RUN_COLUMNS,
    "occupancy": OCCUPANCY_COLUMNS,
    "requests": REQUEST_COLUMNS,
}

RUN_IDENTITY_FIELDS = (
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

    def record_run(
        self,
        run_row: dict,
        occupancy_rows: list[dict],
        request_rows: list[dict],
    ) -> str:
        """
        Writes one run's three row sets under a single key, in one transaction. Any rows
        previously stored for the same configuration and seed are deleted first.

        @param run_row: Summary fields for the run; must cover `RUN_IDENTITY_FIELDS`.
        @param occupancy_rows: Per-step occupancy, one row per scheduler step.
        @param request_rows: Per-request latency rows, one per finished request.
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
            self.connection.execute("COMMIT")
        except Exception:
            self.connection.execute("ROLLBACK")
            raise
        return run_id

    def _insert(self, table_name: str, rows: list[dict]) -> None:
        """
        Inserts rows into one table, filling any column the caller omitted with NULL.

        @param table_name: Target table, a key of `TABLE_COLUMNS`.
        @param rows: Rows to insert; extra keys are ignored.
        """
        if not rows:
            return
        column_names = [name for name, _ in TABLE_COLUMNS[table_name]]
        placeholders = ", ".join("?" for _ in column_names)
        self.connection.executemany(
            f"INSERT INTO {table_name} ({', '.join(column_names)}) VALUES ({placeholders})",
            [[row.get(name) for name in column_names] for row in rows],
        )

    def close(self) -> None:
        """Closes the connection, releasing the file lock."""
        self.connection.close()
