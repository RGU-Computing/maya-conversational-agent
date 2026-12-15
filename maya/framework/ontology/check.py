"""Validate the runtime registry and report the effect of a PR against its base."""

import argparse
from difflib import unified_diff
import json
from pathlib import Path

from .registry import OntologyRegistry


def as_json(value):
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)


def memory_review(previous, registry):
    """Highlight changes near writable records without changing capture policy."""
    before = {b["path"]: b for _, b in previous.active_bindings()} if previous else {}
    current = registry.active_bindings()
    findings = []
    for path in sorted(before.keys() - {b["path"] for _, b in current}):
        findings.append(f"{path}: binding no longer writable")
    for mid, binding in current:
        path = binding["path"]
        if path not in before:
            findings.append(f"{path}: review new writable binding")
            continue
        if before[path] != binding:
            findings.append(f"{path}: review changed capture contract")

        old = previous.spec_models.get(mid, {})
        model = registry.models[mid]
        old_nodes = {n["id"]: n for n in old.get("nodes", [])}
        old_edges = {e["id"]: e for e in old.get("relations", [])}
        mapped = set(binding["capture"]["relation_mappings"].values())
        # Match the registry's direction check: a record can inherit a relation.
        domains = {binding["node"]}
        while True:
            parents = {g["parent"] for g in model["taxonomy_groups"]
                       if g["interpretation"] == "subclass" and domains.intersection(g["members"])}
            if parents <= domains:
                break
            domains.update(parents)

        # A new relation may reference an existing concept in either direction.
        anchors = {binding["node"]}
        linked = set()
        for edge in model["relations"]:
            if edge["from"] not in domains and edge["to"] != binding["node"]:
                continue
            if edge["id"] in mapped:
                anchors.update((edge["from"], edge["to"]))
            linked.update((edge["from"], edge["to"]))
            prior = old_edges.get(edge["id"])
            if prior is None or any(edge.get(k) != prior.get(k) for k in ("from", "to", "description", "label")):
                change = "new" if prior is None else "changed"
                status = "mapped" if edge["id"] in mapped else "unmapped"
                findings.append(f"{path}: {change} {status} relation "
                                f"{edge['from']} --{edge['id']}--> {edge['to']}")
        for group in model["taxonomy_groups"]:
            if group["parent"] in anchors:
                linked.update(group["members"])
            if anchors.intersection(group["members"]):
                linked.add(group["parent"])
        for node in model["nodes"]:
            key = node["id"]
            if key not in old_nodes and (key in anchors or key in linked):
                findings.append(f"{path}: new connected concept {key}")
            elif key in anchors and node.get("description") != old_nodes.get(key, {}).get("description"):
                findings.append(f"{path}: changed definition of {key}")
    return findings


def snapshot(registry):
    agents = sorted(set(registry.runtime["agent_defaults"]) |
                    {agent for m in registry.models.values() for agent in m["agent_contracts"]})
    result = {
        "enabled models": as_json(registry.model_ids),
        "routing and memory policy": as_json(registry.runtime),
        "writable bindings": as_json({b["path"]: b for _, b in registry.active_bindings()}),
        "memory binding selection": as_json(registry.binding_catalog(registry.active_bindings())),
    }
    for section, values in registry.index.items():
        result[f"ontology index/{section}"] = as_json(values)
    for mid, spec in registry.spec_models.items():
        metadata = ("title", "version", "status", "source", "description")
        result[f"ontology/{mid}/metadata"] = as_json({key: spec[key] for key in metadata if key in spec})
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
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--base", type=Path, help="Ontology folder from the PR base revision")
    comparison.add_argument("--initial", action="store_true", help="Base predates the model registry")
    args = parser.parse_args()
    registry = OntologyRegistry(args.root)
    print(f"Validated {len(registry.spec_models)} specifications, {len(registry.models)} enabled models"
          f" and {len(registry.active_bindings())} writable bindings.")
    if args.base or args.initial:
        previous = None
        # The first split PR compares to the old combined model layout.
        if args.base:
            root = args.base
            if not (root / "spec").exists() and (root / "models" / "manifest.json").is_file():
                root = root / "models"
            previous = OntologyRegistry(root)
        old = snapshot(previous) if previous else {}
        new = snapshot(registry)
        changed = sorted(key for key in old.keys() | new.keys() if old.get(key) != new.get(key))
        print(f"{len(changed)} changed sections of ontology, policy and rendered context.")
        print("\n## Memory mapping review\n")
        if args.initial:
            print("Base predates the registry. Review the full initial configuration.\n")
        findings = memory_review(previous, registry)
        if findings:
            print("Review whether these changes require a capture policy update. No fields are enabled automatically.\n")
            for finding in findings:
                print("    " + " ".join(finding.split()))
        else:
            print("No memory mapping review items detected.")
        print("\nSee the ontology-review artifact for the complete comparison.\n")
        for key in changed:
            for line in unified_diff(old.get(key, "").splitlines(), new.get(key, "").splitlines(),
                                     fromfile=f"before/{key}", tofile=f"after/{key}", lineterm=""):
                print(line)


if __name__ == "__main__":
    main()
