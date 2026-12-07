"""Validate the runtime registry and report the effect of a PR against its base."""

import argparse
from difflib import unified_diff
import json
from pathlib import Path

from .registry import OntologyRegistry


def as_json(value):
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)


def snapshot(registry):
    agents = sorted(set(registry.runtime["agent_defaults"]) |
                    {agent for m in registry.models.values() for agent in m["agent_contracts"]})
    result = {
        "enabled models": as_json(registry.model_ids),
        "routing and memory policy": as_json(registry.runtime),
        "writable bindings": as_json({b["path"]: b for _, b in registry.active_bindings()}),
    }
    for section, values in registry.index.items():
        result[f"ontology index/{section}"] = as_json(values)
    for mid, spec in registry.spec_models.items():
        result[f"ontology/{mid}/metadata"] = as_json({k: spec[k] for k in ("title", "version", "status", "source")})
        for field in ("nodes", "relations", "taxonomy_groups"):
            result[f"ontology/{mid}/{field}"] = as_json({term["id"]: term for term in spec[field]})
    for mid in registry.model_ids:
        result[f"memory/{mid}"] = registry.memory_verification_instructions([mid])
    for agent in agents:
        result[f"routing/{agent}"] = registry.catalog_for_agent(agent)
        for mid in registry.model_ids:
            result[f"prompt/{agent}/{mid}"] = registry.render_context(agent, [mid])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Ontology folder (defaults to the bundled registry)")
    parser.add_argument("--base", type=Path, help="Ontology folder from the PR base revision")
    args = parser.parse_args()
    registry = OntologyRegistry(args.root)
    print(f"Validated {len(registry.spec_models)} specifications, {len(registry.models)} enabled models"
          f" and {len(registry.active_bindings())} writable bindings.")
    if args.base:
        # The first split PR compares to the old combined model layout.
        root = args.base
        if not (root / "spec").exists() and (root / "models" / "manifest.json").is_file():
            root = root / "models"
        old, new = snapshot(OntologyRegistry(root)), snapshot(registry)
        changed = sorted(key for key in old.keys() | new.keys() if old.get(key) != new.get(key))
        print(f"{len(changed)} changed sections of ontology, policy and rendered context.")
        for key in changed:
            for line in unified_diff(old.get(key, "").splitlines(), new.get(key, "").splitlines(),
                                     fromfile=f"before/{key}", tofile=f"after/{key}", lineterm=""):
                print(line)


if __name__ == "__main__":
    main()
