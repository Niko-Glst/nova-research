"""JSON form of what the data libraries return, without pickle.

An unknown type raises TypeError: a capture that silently lost information
would replay as a different run.
"""

from __future__ import annotations

import base64
import builtins
import importlib
import io
import json
import urllib.error
from collections import namedtuple
from datetime import date, datetime

import numpy as np
import pandas as pd

TAG = "$t"

# Callers catch specific classes, so a recorded failure comes back as its own.
_EXCEPTION_MODULES = ("builtins", "urllib", "json", "socket", "ssl", "http", "requests",
                      "curl_cffi", "yfinance", "praw", "prawcore")


class RecordedError(Exception):
    """A recorded exception whose class could not be rebuilt."""


def encode(value):
    """A JSON-serialisable form of `value`."""
    if value is None or type(value) in (bool, int, float, str):
        return value
    if value is pd.NaT:
        return {TAG: "nat"}
    if value is pd.NA:
        return {TAG: "na"}
    if isinstance(value, pd.DataFrame):
        return {TAG: "frame", "index": encode(value.index), "columns": encode(value.columns),
                "data": [_column(value.iloc[:, i]) for i in range(value.shape[1])]}
    if isinstance(value, pd.Series):
        return {TAG: "series", "index": encode(value.index), "name": encode(value.name),
                "data": _column(value)}
    if isinstance(value, pd.MultiIndex):
        return {TAG: "multiindex", "values": [encode(v) for v in value],
                "names": [encode(n) for n in value.names]}
    if isinstance(value, pd.RangeIndex):
        return {TAG: "range", "start": value.start, "stop": value.stop, "step": value.step,
                "name": encode(value.name)}
    if isinstance(value, pd.Index):
        return {TAG: "index", "name": encode(value.name), **_column(value)}
    if isinstance(value, pd.Timestamp):
        return {TAG: "timestamp", "v": value.isoformat(),
                "tz": None if value.tz is None else str(value.tz)}
    if isinstance(value, datetime):
        return {TAG: "datetime", "v": value.isoformat()}
    if isinstance(value, date):
        return {TAG: "date", "v": value.isoformat()}
    if isinstance(value, np.datetime64):
        return encode(pd.Timestamp(value))
    if isinstance(value, np.ndarray):
        return {TAG: "array", "dtype": str(value.dtype), "v": [encode(v) for v in value.tolist()]}
    if isinstance(value, np.generic):
        return encode(value.item())
    if isinstance(value, bytes):
        return {TAG: "bytes", "v": base64.b64encode(value).decode("ascii")}
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return {TAG: "namedtuple", "fields": list(value._fields), "v": [encode(v) for v in value]}
    if isinstance(value, tuple):
        return {TAG: "tuple", "v": [encode(v) for v in value]}
    if isinstance(value, list):
        return [encode(v) for v in value]
    if isinstance(value, dict):
        if all(isinstance(k, str) for k in value) and TAG not in value:
            return {k: encode(v) for k, v in value.items()}
        return {TAG: "dict", "items": [[encode(k), encode(v)] for k, v in value.items()]}
    # subclasses of the plain types (str enums, yfinance number wrappers)
    for plain in (bool, int, float, str):
        if isinstance(value, plain):
            return plain(value)
    raise TypeError(f"Cannot record a value of type {type(value).__name__}")


def _column(values) -> dict:
    if isinstance(values.dtype, pd.CategoricalDtype):
        raise TypeError("Cannot record a categorical column")
    return {"dtype": str(values.dtype), "values": [encode(v) for v in values.astype(object)]}


def _array(column: dict):
    return pd.array([decode(v) for v in column["values"]], dtype=column["dtype"]) \
        if column["dtype"] != "object" else np.array(
            [decode(v) for v in column["values"]] + [None], dtype=object)[:-1]


def decode(data):
    """The value `encode` was given."""
    if isinstance(data, list):
        return [decode(v) for v in data]
    if not isinstance(data, dict):
        return data
    kind = data.get(TAG)
    if kind is None:
        return {k: decode(v) for k, v in data.items()}
    if kind == "nat":
        return pd.NaT
    if kind == "na":
        return pd.NA
    if kind == "frame":
        index = decode(data["index"])
        frame = pd.DataFrame(
            {i: pd.Series(_array(c), index=index, dtype=c["dtype"])
             for i, c in enumerate(data["data"])}, index=index)
        frame.columns = decode(data["columns"])
        return frame
    if kind == "series":
        column = data["data"]
        return pd.Series(_array(column), index=decode(data["index"]), dtype=column["dtype"],
                         name=decode(data["name"]))
    if kind == "multiindex":
        return pd.MultiIndex.from_tuples([decode(v) for v in data["values"]],
                                         names=[decode(n) for n in data["names"]])
    if kind == "range":
        return pd.RangeIndex(data["start"], data["stop"], data["step"], name=decode(data["name"]))
    if kind == "index":
        return pd.Index(_array(data), dtype=data["dtype"], name=decode(data["name"]))
    if kind == "timestamp":
        stamp = pd.Timestamp(data["v"])
        return stamp if data["tz"] is None else stamp.tz_convert(data["tz"])
    if kind == "datetime":
        return datetime.fromisoformat(data["v"])
    if kind == "date":
        return date.fromisoformat(data["v"])
    if kind == "array":
        return np.array([decode(v) for v in data["v"]], dtype=data["dtype"])
    if kind == "bytes":
        return base64.b64decode(data["v"])
    if kind == "namedtuple":
        return namedtuple("Recorded", data["fields"])(*[decode(v) for v in data["v"]])
    if kind == "tuple":
        return tuple(decode(v) for v in data["v"])
    if kind == "dict":
        return {decode(k): decode(v) for k, v in data["items"]}
    raise ValueError(f"Unknown tag in capture: {kind!r}")


def dumps(value) -> str:
    return json.dumps(encode(value), ensure_ascii=False)


def loads(text: str):
    return decode(json.loads(text))


# --------------------------------------------------------------------------
# Exceptions
# --------------------------------------------------------------------------


def encode_error(error: BaseException) -> dict:
    """Class and message only. HTTP error bodies are never kept: some APIs echo
    the caller's token in them."""
    out = {"module": type(error).__module__, "name": type(error).__qualname__}
    if isinstance(error, urllib.error.HTTPError):
        out.update(code=error.code, url=str(error.url).split("?")[0], message=str(error.msg))
    elif isinstance(error, urllib.error.URLError):
        out["message"] = str(error.reason)
    elif isinstance(error, json.JSONDecodeError):
        out.update(message=error.msg, pos=error.pos)  # not .doc: that is the body
    else:
        out["message"] = str(error)
    return out


def decode_error(data: dict) -> BaseException:
    module, name, message = data["module"], data["name"], data["message"]
    if module.split(".")[0] in _EXCEPTION_MODULES:
        cls = getattr(builtins if module == "builtins" else importlib.import_module(module),
                      name, None)
        if isinstance(cls, type) and issubclass(cls, BaseException):
            if issubclass(cls, urllib.error.HTTPError):
                return cls(data["url"], data["code"], message, {}, io.BytesIO(b""))
            if issubclass(cls, urllib.error.URLError):
                return cls(message)
            if issubclass(cls, json.JSONDecodeError):
                return cls(message, "", 0)
            error = cls.__new__(cls)
            BaseException.__init__(error, message)
            return error
    return RecordedError(f"{module}.{name}: {message}")
