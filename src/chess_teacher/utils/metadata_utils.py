from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass, field
from datetime import date, datetime, time
from functools import cache
from pathlib import Path
from typing import Any, cast

import polars as pl

from chess_teacher.utils.exception_utils import MetadataError
from chess_teacher.utils.general_utils import load_yaml, quote_ident, quote_literal, require_ident
from chess_teacher.utils.logging import get_logger

logger = get_logger()


def _dataframe_columns_lower(df: pl.DataFrame) -> set[str]:
    return {column.lower() for column in df.columns}


def _resolve_dataframe_column(df: pl.DataFrame, column_name: str) -> str:
    """Return the actual DataFrame column name (case-insensitive match)."""
    for column in df.columns:
        if column.lower() == column_name:
            return column
    raise KeyError(column_name)


_POSTGRES_TO_POLARS: dict[str, pl.DataType] = cast(
    dict[str, pl.DataType],
    {
        "text": pl.Utf8,
        "varchar": pl.Utf8,
        "character varying": pl.Utf8,
        "char": pl.Utf8,
        "character": pl.Utf8,
        "integer": pl.Int64,
        "int": pl.Int64,
        "int4": pl.Int64,
        "bigint": pl.Int64,
        "int8": pl.Int64,
        "boolean": pl.Boolean,
        "bool": pl.Boolean,
        "date": pl.Date,
        "timestamp": pl.Datetime(),
        "timestamp without time zone": pl.Datetime(),
        "timestamptz": pl.Datetime(time_zone="UTC"),
        "timestamp with time zone": pl.Datetime(time_zone="UTC"),
        "time": pl.Time,
        "double precision": pl.Float64,
        "float8": pl.Float64,
        "real": pl.Float32,
        "float4": pl.Float32,
        "json": pl.Object,
        "jsonb": pl.Object,
    },
)


def postgres_type_to_polars(data_type: str) -> pl.DataType:
    """Map a PostgreSQL column type string to a Polars dtype."""
    base = data_type.strip().lower().split("(")[0].strip()
    try:
        return _POSTGRES_TO_POLARS[base]
    except KeyError:
        raise MetadataError(f"No Polars mapping for PostgreSQL data_type: {data_type!r}")


# TODO: add other schema functionality (https://docs.sqlalchemy.org/en/21/core/metadata.html#sqlalchemy.schema.Column)
# e.g. foreignkey, constraint (constraint: maybe a nice class to define? )


@dataclass(frozen=True)
class ColumnMetadata:
    name: str
    data_type: str
    comment: str | None = None
    nullable: bool = True
    default: Any | None = None

    def __post_init__(self) -> None:
        """Normalize entries"""
        name = require_ident(self.name.strip().lower(), what="column name")
        object.__setattr__(self, "name", name)
        # TODO: moet niet ook require_indent?
        object.__setattr__(self, "data_type", self.data_type.strip().lower())
        if self.comment is not None:
            object.__setattr__(self, "comment", self.comment.strip() or None)

        # double check that name & data_type are not empty string
        if (not self.name) or (not self.data_type):
            logger.log_and_raise(
                MetadataError(
                    f"Column name and data_type cannot be empty. "
                    f"Got name='{self.name}', data_type='{self.data_type}'"
                )
            )

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> ColumnMetadata:
        try:
            name = raw.get("name", "")
            data_type = raw.get("data_type", "")
            comment = raw.get("comment", None)
            nullable = raw.get("nullable", True)
            default = raw.get("default", None)
            col = ColumnMetadata(
                name=name,
                data_type=data_type,
                comment=comment,
                nullable=bool(nullable),
                default=default,
            )
        except Exception as e:
            logger.log_and_raise(MetadataError(f"Error parsing column metadata from dict: {e}"))
        return col

    def polars_dtype(self) -> pl.DataType:
        """Polars dtype corresponding to this column's PostgreSQL data_type."""
        return postgres_type_to_polars(self.data_type)

    def column_def_sql(self) -> str:
        parts: list[str] = [quote_ident(self.name), self.data_type]
        if not self.nullable:
            parts.append("NOT NULL")
        if self.default is not None:
            parts.append(f"DEFAULT {self._format_default_value()}")
        return " ".join(parts)

    def _format_default_value(self) -> str:
        """Format default value as valid SQL literal.

        Handles: str, int, float, bool, (date)(time), None
        """
        if self.default is None:
            return "NULL"
        if isinstance(self.default, bool):
            return "TRUE" if self.default else "FALSE"
        if isinstance(self.default, int | float):
            return str(self.default)
        if isinstance(self.default, str):
            return quote_literal(self.default)
        if isinstance(
            self.default,
            (date | datetime | time),
        ):
            return quote_literal(self.default.isoformat())
        # Fallback: convert to string and quote
        return quote_literal(str(self.default))


@dataclass(frozen=True)
class IndexMetadata:
    name: str
    columns: tuple[str, ...]
    where: str | None = None

    def __post_init__(self) -> None:
        name = require_ident(self.name.strip().lower(), what="index name")
        object.__setattr__(self, "name", name)
        if not self.columns:
            logger.log_and_raise(MetadataError("Index must declare at least one column."))
        normalized_columns = tuple(
            require_ident(column.strip().lower(), what="index column").lower()
            for column in self.columns
        )
        object.__setattr__(self, "columns", normalized_columns)
        where = self.where.strip() if self.where else None
        if where is not None:
            if ";" in where:
                logger.log_and_raise(
                    MetadataError(f"Index {name!r} where clause cannot contain ';'")
                )
            object.__setattr__(self, "where", where)
        else:
            object.__setattr__(self, "where", None)

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> IndexMetadata:
        name = raw.get("name", "")
        columns_raw = raw.get("columns") or []
        if isinstance(columns_raw, str):
            columns_list: list[str] = [columns_raw]
        elif isinstance(columns_raw, list):
            columns_list = [str(column) for column in columns_raw]
        else:
            columns_list = []
        where_raw = raw.get("where")
        where = str(where_raw).strip() if where_raw is not None else None
        return IndexMetadata(name=str(name), columns=tuple(columns_list), where=where)


def _parse_indexes_from_raw(
    raw: dict[str, Any],
    *,
    column_names: set[str],
    primary_key: tuple[str, ...],
) -> tuple[IndexMetadata, ...]:
    indexes_raw = raw.get("indexes") or []
    if not indexes_raw:
        return ()
    if not isinstance(indexes_raw, list):
        raise MetadataError("'indexes' must be a list when present")

    parsed: list[IndexMetadata] = []
    for entry in indexes_raw:
        if not isinstance(entry, dict):
            raise MetadataError("Each index entry must be a mapping/object")
        index = IndexMetadata.from_dict(entry)
        missing = [column for column in index.columns if column not in column_names]
        if missing:
            raise MetadataError(
                f"Index {index.name!r} references columns not present in table: {missing}"
            )
        if tuple(index.columns) == primary_key:
            logger.warning(
                "Skipping index %r: columns %s match primary_key (Postgres already indexes PK).",
                index.name,
                list(index.columns),
            )
            continue
        parsed.append(index)
    return tuple(parsed)


@dataclass(frozen=True, init=False)
class TableMetadata:
    schema_name: str
    table_name: str
    columns: tuple[ColumnMetadata, ...]
    comment: str | None = None
    primary_key: tuple[str, ...] = field(default_factory=tuple)
    indexes: tuple[IndexMetadata, ...] = field(default_factory=tuple)

    def __init__(
        self,
        key: str | None = None,
        *,
        schema_name: str | None = None,
        table_name: str | None = None,
        columns: tuple[ColumnMetadata, ...] | None = None,
        comment: str | None = None,
        primary_key: tuple[str, ...] | None = None,
        indexes: tuple[IndexMetadata, ...] | None = None,
        yaml_path: str | Path | None = None,
    ):
        """Initialize TableMetadata.

        Two modes:
        1. Load from YAML by key: TableMetadata(key="mykey", yaml_path="path/to/metadata.yml")
        2. Direct: TableMetadata(schema_name="schema", table_name="table", columns=[...])
        """
        # Mode 1: Load from YAML by key
        if key is not None and (schema_name is None and table_name is None and columns is None):
            if yaml_path is None:  # find yml from folder where TableMetadata is initialized
                caller_frame = inspect.stack()[1]
                caller_file = Path(caller_frame.filename)
                yaml_path = caller_file.parent / "metadata.yml"

            loaded = _cached_metadata(key, str(yaml_path))
            object.__setattr__(self, "schema_name", loaded.schema_name)
            object.__setattr__(self, "table_name", loaded.table_name)
            object.__setattr__(self, "columns", loaded.columns)
            object.__setattr__(self, "comment", loaded.comment)
            object.__setattr__(self, "primary_key", loaded.primary_key)
            object.__setattr__(self, "indexes", loaded.indexes)
        # Mode 2: Direct initialization
        else:
            if schema_name is None or table_name is None or columns is None:
                logger.log_and_raise(
                    MetadataError(
                        "Either provide 'key' for YAML loading, or provide schema_name, table_name, and columns"
                    )
                )
            object.__setattr__(self, "schema_name", schema_name)
            object.__setattr__(self, "table_name", table_name)
            object.__setattr__(self, "columns", columns)
            object.__setattr__(self, "comment", comment)
            object.__setattr__(self, "primary_key", primary_key or ())
            object.__setattr__(self, "indexes", indexes or ())

    @staticmethod
    def _load_from_yaml_by_key(
        key: str,
        path: str | Path,
        *,
        visiting: frozenset[tuple[str, str]] | None = None,
    ) -> TableMetadata:
        """Load a table metadata from YAML by key.

        Expects YAML structure with top-level keys:
            tables:
              mykey:
                schema: schema_name
                table: table_name
                columns: [...]
              otherkey:
                ...
        """
        try:
            data = load_yaml(path)

            tables = data.get("tables")
            if not isinstance(tables, dict):
                raise MetadataError("metadata.yml must contain a 'tables' mapping at the top level")

            if key not in tables:
                available_keys = list(tables.keys())
                raise MetadataError(
                    f"Key '{key}' not found in tables. Available keys: {available_keys}"
                )

            table_data = tables[key]
            if not isinstance(table_data, dict):
                raise MetadataError(f"Table config for key '{key}' must be a mapping/object")

            marker = (str(Path(path).resolve()), key)
            stack = visiting or frozenset()
            if marker in stack:
                raise MetadataError(f"metadata copy cycle at key '{key}' in {path}")
            if "copy_from" in table_data:
                result = TableMetadata._from_copy(
                    table_data,
                    source_path=Path(path),
                    visiting=stack | {marker},
                )
            else:
                result = TableMetadata._from_dict_raw(table_data)
        except Exception as exc:
            logger.log_and_raise(
                exc, "Error loading TableMetadata from YAML for key '{key}' at path '{path}': {exc}"
            )
        return result

    @staticmethod
    def _from_copy(
        raw: dict[str, Any],
        *,
        source_path: Path,
        visiting: frozenset[tuple[str, str]] | None = None,
    ) -> TableMetadata:
        """Copy columns, key, and indexes from another YAML table, under a new name."""
        forbidden = [name for name in ("columns", "primary_key", "indexes") if name in raw]
        if forbidden:
            raise MetadataError("A copied table must not redefine " + ", ".join(forbidden))
        copy_from = raw.get("copy_from")
        if not isinstance(copy_from, dict):
            raise MetadataError("copy_from must name the source metadata path and table key")
        source_key = copy_from.get("key")
        source_rel = copy_from.get("path")
        if not isinstance(source_key, str) or not source_key.strip():
            raise MetadataError("copy_from.key must be the source table key")
        if not isinstance(source_rel, str) or not source_rel.strip():
            raise MetadataError("copy_from.path must be the source metadata file")
        schema_name = require_ident(raw.get("schema", ""), what="schema name").lower()
        table_name = require_ident(raw.get("table", ""), what="table name").lower()
        resolved = (source_path.parent / source_rel).resolve()
        source = TableMetadata._load_from_yaml_by_key(
            source_key.strip(),
            resolved,
            visiting=visiting,
        )
        if source.schema_name == schema_name and source.table_name == table_name:
            raise MetadataError("A copied table must use a different schema or table name")
        comment = raw.get("comment")
        comment = (
            comment.strip() if isinstance(comment, str) and comment.strip() else source.comment
        )
        copied = object.__new__(TableMetadata)
        object.__setattr__(copied, "schema_name", schema_name)
        object.__setattr__(copied, "table_name", table_name)
        object.__setattr__(copied, "columns", source.columns)
        object.__setattr__(copied, "comment", comment)
        object.__setattr__(copied, "primary_key", source.primary_key)
        object.__setattr__(copied, "indexes", source.indexes)
        return copied

    @staticmethod
    def _from_dict_raw(raw: dict[str, Any]) -> TableMetadata:
        """Internal method to create TableMetadata from dict without going through __init__.

        Expects table configuration with top-level keys:
            schema: schema_name
            table: table_name
            columns: [...]
        """
        schema_name = require_ident(
            raw.get("schema", ""),
            what="schema name",
        ).lower()
        table_name = require_ident(
            raw.get("table", ""),
            what="table name",
        ).lower()

        columns_raw = raw.get("columns")
        if not isinstance(columns_raw, list) or not columns_raw:
            raise MetadataError("metadata must contain a non-empty 'columns' list")
        parsed_columns = [ColumnMetadata.from_dict(c) for c in columns_raw]

        comment = raw.get("comment")
        comment = comment.strip() if isinstance(comment, str) and comment.strip() else None

        pk_raw = raw.get("primary_key") or raw.get("primaryKey") or []
        if isinstance(pk_raw, str):
            pk_list: list[str] = [pk_raw]
        elif isinstance(pk_raw, list):
            pk_list = [str(x) for x in pk_raw]
        else:
            pk_list = []
        primary_key = tuple(require_ident(x, what="primary key column").lower() for x in pk_list)

        if primary_key:
            column_names = {c.name for c in parsed_columns}
            missing = [c for c in primary_key if c not in column_names]
            if missing:
                raise MetadataError(f"primary_key columns not present in columns: {missing}")
            columns_by_name = {c.name: c for c in parsed_columns}
            pk_cols = [columns_by_name[name] for name in primary_key]
            pk_set = set(primary_key)
            non_pk_cols = [c for c in parsed_columns if c.name not in pk_set]
            columns = tuple([*pk_cols, *non_pk_cols])
        else:
            columns = tuple(parsed_columns)

        column_names = {column.name for column in columns}
        indexes = _parse_indexes_from_raw(
            raw,
            column_names=column_names,
            primary_key=primary_key,
        )

        # Create without using __init__
        obj = object.__new__(TableMetadata)
        object.__setattr__(obj, "schema_name", schema_name)
        object.__setattr__(obj, "table_name", table_name)
        object.__setattr__(obj, "columns", columns)
        object.__setattr__(obj, "comment", comment)
        object.__setattr__(obj, "primary_key", primary_key)
        object.__setattr__(obj, "indexes", indexes)
        return obj

    def column_names(self) -> set[str]:
        return {column.name for column in self.columns}

    def columns_by_name(self) -> dict[str, ColumnMetadata]:
        return {column.name: column for column in self.columns}

    def required_load_columns(self) -> tuple[str, ...]:
        """
        Columns that must be present in load data.

        Required when NOT NULL and no database default — the DB cannot fill these in.
        """
        return tuple(
            column.name for column in self.columns if not column.nullable and column.default is None
        )

    def validate_dataframe_for_load(
        self,
        df: pl.DataFrame,
        *,
        log: logging.Logger | None = None,
    ) -> None:
        """
        Verify a Polars DataFrame can be loaded into this table.

        - Required columns (NOT NULL, no default): must be present; error if missing.
          When the frame has rows, required columns must not contain nulls.
        - Other table columns: may be absent; logged at INFO if missing (DB fills NULL/default).
        """
        log = log or logger
        table = self.qualified_name_sql()
        df_columns = _dataframe_columns_lower(df)

        required = self.required_load_columns()
        required_set = set(required)
        missing_required = [column for column in required if column not in df_columns]
        if missing_required:
            raise MetadataError(
                f"DataFrame is missing required columns for {table}: {missing_required}. "
                f"Required: {list(required)}. Present: {sorted(df_columns)}."
            )

        optional = tuple(column.name for column in self.columns if column.name not in required_set)
        missing_optional = [column for column in optional if column not in df_columns]
        if missing_optional:
            log.info(
                "DataFrame is missing optional columns for %s (nullable and/or DB default): %s.",
                table,
                missing_optional,
            )

        if df.height == 0:
            return

        null_required = []
        for column in required:
            actual = _resolve_dataframe_column(df, column)
            if df[actual].null_count() > 0:
                null_required.append(column)

        if null_required:
            raise MetadataError(
                f"DataFrame has null values in required columns for {table}: {null_required}."
            )

    def qualified_name_sql(self) -> str:
        """Return the full name of the table in the format "schema.table"."""
        return f"{quote_ident(self.schema_name)}.{quote_ident(self.table_name)}"

    def create_table_sql(self, *, if_not_exists: bool = True) -> str:
        cols_sql = ",\n  ".join(c.column_def_sql() for c in self.columns)
        constraints: list[str] = []
        if self.primary_key:
            pk_cols = ", ".join(quote_ident(c) for c in self.primary_key)
            constraints.append(f"PRIMARY KEY ({pk_cols})")
        if constraints:
            cols_sql = cols_sql + ",\n  " + ",\n  ".join(constraints)

        ine = "IF NOT EXISTS " if if_not_exists else ""
        return f"CREATE TABLE {ine}{self.qualified_name_sql()} (\n  {cols_sql}\n);"

    def create_indexes_sql(self) -> list[str]:
        qname = self.qualified_name_sql()
        statements: list[str] = []
        for index in self.indexes:
            cols = ", ".join(quote_ident(column) for column in index.columns)
            sql = f"CREATE INDEX IF NOT EXISTS {quote_ident(index.name)} ON {qname} ({cols})"
            if index.where:
                sql += f" WHERE {index.where}"
            statements.append(sql + ";")
        return statements

    def create_schema_sql(self, *, if_not_exists: bool = True) -> str:
        ine = "IF NOT EXISTS " if if_not_exists else ""
        return f"CREATE SCHEMA {ine}{quote_ident(self.schema_name)};"

    def comment_sql(self) -> list[str]:
        stmts: list[str] = []
        qname = self.qualified_name_sql()
        if self.comment:
            stmts.append(f"COMMENT ON TABLE {qname} IS {quote_literal(self.comment)};")
        for col in self.columns:
            if col.comment:
                stmts.append(
                    f"COMMENT ON COLUMN {qname}.{quote_ident(col.name)} IS {quote_literal(col.comment)};"
                )
        return stmts

    def ddl(self) -> list[str]:
        return [self.create_schema_sql(), self.create_table_sql(), *self.comment_sql()]


@cache
def _cached_metadata(key: str, yaml_path: str) -> TableMetadata:
    """Parse each table once per process. Metadata files do not change at runtime."""
    return TableMetadata._load_from_yaml_by_key(key, yaml_path)
