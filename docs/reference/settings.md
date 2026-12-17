# Settings

Every setting of linus, generated from the installed package's schema
(`linus.settings_schema()`), so this page always matches the version it documents. The same
schema is published as [`schemas/Settings.json`](../schemas/Settings.json).

The method and basis set go in a qcdata `ProgramInput`'s `model`, every other setting in its
`keywords` (nested groups as nested dicts: `{"scf": {"convergence": "tight"}}`). In a JSON
request or with `--set` on the command line, nested settings are dotted (`scf.convergence`).
A setting given must take effect: one that does not apply to the calculation is an input error.

**Tier**: *common* settings are the ones most calculations need; *expert* settings tune
algorithms and rarely need changing. **Applies to**: the calculation types (`calctype`) the
setting affects.

```python exec="on"
import json
import re

import linus

schema = linus.settings_schema()


def cell(v):
    # the schema's descriptions link the docs' pages relative to docs/; this page is in docs/reference/
    v = re.sub(r"\]\(([\w-]+\.md)", r"](../\1", str(v))
    return v.replace("|", "\\|").replace("\n", " ")


def default(p):
    if "default" not in p:
        return ""
    return "`" + json.dumps(p["default"]) + "`"


def applies(p):
    a = p.get("x-applies-to")
    return ", ".join(a) if isinstance(a, list) else (a or "")


def object_form(p):
    """The object form of a setting that also takes a shorthand (anyOf), if any."""
    if p.get("type") == "object" and "properties" in p:
        return p
    for alt in p.get("anyOf", []):
        if alt.get("type") == "object" and "properties" in alt:
            return alt
    return None


def leaf(p):
    for alt in p.get("anyOf", []):
        if "description" in alt and "properties" not in alt:
            return {**alt, **{k: v for k, v in p.items() if k != "anyOf"}}
    return p


rows_top, groups = [], []
for name, p in schema["properties"].items():
    obj = object_form(p)
    if obj is None:
        rows_top.append((name, leaf(p)))
    else:
        groups.append((name, p, obj))

print("## Top-level settings\n")
print("| Setting | Default | Tier | Applies to | Meaning |")
print("|---|---|---|---|---|")
for name, p in rows_top:
    print(f"| `{name}` | {default(p)} | {p.get('x-tier', '')} | {applies(p)} | {cell(p.get('description', ''))} |")

for name, p, obj in groups:
    print(f"\n## `{name}`\n")
    desc = obj.get("description") or p.get("description") or ""
    if desc:
        print(cell(desc) + "\n")
    for a in p.get("anyOf", []):
        if a is obj:
            continue
        form = a.get("x-type") or " | ".join(a.get("enum", [])) or a.get("type")
        form = " or ".join(form) if isinstance(form, list) else form
        print(f"In place of the group, a shorthand: `{name}: <{form}>`.\n")

    def walk(prefix, o):
        for k, v in o.get("properties", {}).items():
            sub = object_form(v)
            if sub is not None and v.get("type") == "object":
                yield from walk(f"{prefix}.{k}", sub)
            else:
                yield f"{prefix}.{k}", leaf(v)

    print("| Setting | Default | Tier | Applies to | Meaning |")
    print("|---|---|---|---|---|")
    for key, v in walk(name, obj):
        print(f"| `{key}` | {default(v)} | {v.get('x-tier', '')} | {applies(v)} | {cell(v.get('description', ''))} |")
```
