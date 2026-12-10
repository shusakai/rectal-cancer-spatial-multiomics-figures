"""Central path configuration.

Every input file read by the scripts of this repository is named in one place:
`paths.example.yml` (the documented list of keys with their default locations).  To run
the code, copy that file to `paths.yml` (git-ignored) or to any other location given by
the environment variable `RCSM_PATHS`, and edit the directories at the top; individual
files can be redirected by editing their own line.

    import config
    f = config.path("xenium_annotated_h5ad")            # absolute path, existence checked
    g = config.path("skny_tumor_grid_h5ad", sample="Pt-1_Resection")
    out = config.out_dir("fig4")                        # created on demand

Resolution order for a key (first hit wins):
    1. environment variable RCSM_<KEY IN UPPER CASE>
    2. the user's file ($RCSM_PATHS, else <repository>/paths.yml)
    3. paths.example.yml

Values may refer to other keys or to environment variables as ${name}; relative paths are
taken relative to the repository root.  The few entries that are identifiers rather than
paths (keys ending in `_serial`) are read with `config.raw(key)`.  The file format is a flat `key: value` list (a
subset of YAML), parsed here without third-party packages so that the same module works in
every environment used by the project (Python 3.8 - 3.12, Blender's Python).
"""
from __future__ import annotations

import os
import re

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_FILE = os.path.join(REPO_ROOT, "paths.example.yml")
ENV_PREFIX = "RCSM_"


def _parse(path: str) -> dict:
    out = {}
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if ":" not in line:
                raise ValueError(f"{path}:{n}: expected 'key: value'")
            key, value = line.split(":", 1)
            value = re.sub(r"\s+#.*$", "", value).strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            out[key.strip()] = value
    return out


def user_file() -> str | None:
    f = os.environ.get(ENV_PREFIX + "PATHS") or os.path.join(REPO_ROOT, "paths.yml")
    return f if os.path.exists(f) else None


def _load() -> dict:
    cfg = _parse(EXAMPLE_FILE)
    f = user_file()
    if f:
        cfg.update(_parse(f))
    for key in list(cfg):
        env = os.environ.get(ENV_PREFIX + key.upper())
        if env:
            cfg[key] = env
    return cfg


_CFG = _load()
_VAR = re.compile(r"\$\{([A-Za-z0-9_]+)\}")


def _expand(value: str, depth: int = 0) -> str:
    if depth > 20:
        raise ValueError(f"circular reference in path configuration: {value}")

    def sub(m):
        name = m.group(1)
        if name in _CFG:
            return _expand(_CFG[name], depth + 1)
        if name in os.environ:
            return os.environ[name]
        raise KeyError(f"'${{{name}}}' is neither a key of the path configuration nor an environment variable")

    return _VAR.sub(sub, value)


def keys() -> list:
    return sorted(_CFG)


def raw(key: str) -> str:
    """The configured value of a key, with ${...} references expanded (no existence check)."""
    if key not in _CFG:
        raise KeyError(f"unknown path key '{key}' - add it to paths.yml (see paths.example.yml)")
    value = os.path.expanduser(_expand(_CFG[key]))
    return value


def path(key: str, must_exist: bool = True, **fmt) -> str:
    """Absolute path of an input.  `fmt` fills {placeholders} of templated entries."""
    value = raw(key)
    if fmt:
        value = value.format(**fmt)
    if not os.path.isabs(value):
        value = os.path.join(REPO_ROOT, value)
    value = os.path.normpath(value)
    if must_exist and "{" not in value and not os.path.exists(value):
        raise FileNotFoundError(
            f"input '{key}' not found at {value}\n"
            f"  -> set it in {user_file() or 'paths.yml (copy paths.example.yml)'} "
            f"or through the environment variable {ENV_PREFIX}{key.upper()}; "
            "the README lists how each input is obtained.")
    return value


def exists(key: str, **fmt) -> bool:
    try:
        return os.path.exists(path(key, must_exist=False, **fmt))
    except KeyError:
        return False


def out_dir(*parts: str) -> str:
    """Output directory <out_dir>/<parts...>, created if necessary."""
    d = os.path.join(path("out_dir", must_exist=False), *parts)
    os.makedirs(d, exist_ok=True)
    return d


def describe() -> str:
    """Table of all keys, their resolved location and whether the file is present."""
    rows = []
    for k in keys():
        if k.endswith("_serial"):                     # identifier read with raw(), not a path
            rows.append((k, raw(k), "value"))
            continue
        try:
            p = path(k, must_exist=False)
        except Exception as e:  # unresolved reference
            rows.append((k, f"<{e}>", "?"))
            continue
        state = "template" if "{" in p else ("ok" if os.path.exists(p) else "MISSING")
        rows.append((k, p, state))
    w = max(len(r[0]) for r in rows)
    return "\n".join(f"{k:<{w}}  {s:<8}  {p}" for k, p, s in rows)


if __name__ == "__main__":
    print(f"path file: {user_file() or '(none - defaults of paths.example.yml)'}")
    print(describe())
