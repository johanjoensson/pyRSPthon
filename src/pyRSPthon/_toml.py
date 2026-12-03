"""
Minimal TOML writing (Python's tomllib only reads): values and keys.
"""


def toml_value(value):
    """value as a TOML value (inline tables and arrays included)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{toml_key(k)} = {toml_value(v)}" for k, v in value.items()) + " }"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    if hasattr(value, "item"):  # numpy scalar
        return toml_value(value.item())
    raise TypeError(f"cannot write {value!r} as TOML")


def toml_key(key):
    """key as a TOML key, quoted when it is not a bare key."""
    key = str(key)
    if key and key.replace("_", "").replace("-", "").isalnum() and key.isascii():
        return key
    return toml_value(key)
