"""Database abstraction layer for the chat analytics assistant.

Loads cleaned CSV data into SQLite tables and provides a connection
for the LangChain SQL Agent.

In production, replace this module with a PostgreSQL/TimescaleDB connection.
"""

import sqlite3
from pathlib import Path

import pandas as pd

from .data_cleaning import (
    clean_revenue,
    clean_telemetry,
    load_revenue,
    load_telemetry,
)


class DataStore:
    """Manages an SQLite database loaded from CSV fleet data.

    Uses :memory: by default for fast, ephemeral operation.
    Pass a file path for persistence across sessions.
    """

    def __init__(
        self,
        telemetry_path: str | Path | None = None,
        revenue_path: str | Path | None = None,
        db_path: str = ":memory:",
    ):
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None
        self._loaded = False

        if telemetry_path and revenue_path:
            self.load_from_csv(telemetry_path, revenue_path)

    def _get_or_create_connection(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self._db_path)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def get_connection(self) -> sqlite3.Connection:
        """Return the active SQLite connection."""
        return self._get_or_create_connection()

    def load_from_csv(self, telemetry_path: str | Path, revenue_path: str | Path) -> None:
        """Load and clean CSVs, then write to SQLite tables."""
        # Reuse existing data cleaning pipeline
        telemetry_raw = load_telemetry(telemetry_path)
        revenue_raw = load_revenue(revenue_path)

        telemetry_clean = clean_telemetry(telemetry_raw)
        revenue_clean = clean_revenue(revenue_raw)

        self.load_from_dataframes(telemetry_clean, revenue_clean)

    def load_from_dataframes(
        self, telemetry_df: pd.DataFrame, revenue_df: pd.DataFrame
    ) -> None:
        """Load pre-cleaned DataFrames into SQLite tables."""
        conn = self._get_or_create_connection()

        # Prepare telemetry for SQLite (convert datetime to string)
        tel = telemetry_df.copy()
        if "timestamp" in tel.columns:
            tel["timestamp"] = tel["timestamp"].astype(str)
        if "date" in tel.columns:
            tel["date"] = pd.to_datetime(tel["date"]).dt.strftime("%Y-%m-%d")

        # Prepare revenue for SQLite
        rev = revenue_df.copy()
        if "date" in rev.columns:
            rev["date"] = pd.to_datetime(rev["date"]).dt.strftime("%Y-%m-%d")

        # Select columns for telemetry table
        tel_cols = [
            "vehicle_id", "timestamp", "speed", "soc", "temperature",
            "lat", "lng", "date", "hour",
        ]
        tel_out = tel[[c for c in tel_cols if c in tel.columns]]

        # Select columns for revenue table
        rev_cols = ["vehicle_id", "date", "daily_revenue"]
        rev_out = rev[[c for c in rev_cols if c in rev.columns]]

        # Write to SQLite
        tel_out.to_sql("telemetry", conn, if_exists="replace", index=False)
        rev_out.to_sql("revenue", conn, if_exists="replace", index=False)

        # Create indexes for query performance
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tel_vehicle ON telemetry(vehicle_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tel_date ON telemetry(date)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tel_vehicle_date ON telemetry(vehicle_id, date)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_rev_vehicle ON revenue(vehicle_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_rev_date ON revenue(date)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_rev_vehicle_date ON revenue(vehicle_id, date)")
        conn.commit()

        self._loaded = True

    def get_langchain_db(self):
        """Wrap the active SQLite connection as a LangChain SQLDatabase.

        Uses StaticPool to share our existing :memory: connection with
        LangChain's SQL tools (a naive from_uri would create a separate empty DB).
        """
        from langchain_community.utilities import SQLDatabase
        from sqlalchemy import create_engine
        from sqlalchemy.pool import StaticPool

        conn = self._get_or_create_connection()
        engine = create_engine(
            "sqlite://",
            creator=lambda: conn,
            poolclass=StaticPool,
        )
        return SQLDatabase(engine=engine)

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None
            self._loaded = False
