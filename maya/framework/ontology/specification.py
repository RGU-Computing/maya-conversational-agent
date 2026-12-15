"""Compose the local ontology release and MAYA-owned mappings at startup."""

import hashlib
import json
import re

from .loader import load_ontology

STRUCTURE = {"model_id", "title", "version", "status", "source", "nodes", "relations", "taxonomy_groups"}
# The partner exporter includes these neutral placeholders in ontology-only releases.
EXPORT_DEFAULTS = {
    "model_kinds": ["data_schema"], "agent_contracts": {}, "procedure_contracts": [],
    "memory_bindings": [], "aliases": [], "review_notes": [],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _ids(items, label):
    require(isinstance(items, list) and items, f"{label} must be a non-empty list")
    require(all(isinstance(i, str) and re.fullmatch(r"[a-z][a-z0-9_]*", i) for i in items),
            f"Invalid model ID in {label}")
    require(len(items) == len(set(items)), f"Duplicate model ID in {label}")
    return items


def _verify_export(folder, manifest, models):
    require(manifest["schema_version"] == "1.0.0" and manifest["status"] == "ontology_export",
            "Unsupported iCARE export format")
    expected = {"ontology-index.json", *(f"{mid}/model.json" for mid in models)}
    require(set(manifest["files"]) == expected, "Incomplete export file inventory")
    for name in sorted(expected):
        digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        require(digest == manifest["files"][name], f"Export checksum mismatch: {name}")
    index = load_ontology(folder / "ontology-index.json")
    payload = {
        "ontology": manifest["ontology"], "licensing": manifest["licensing"],
        "profile_sha256": manifest["profile"]["sha256"], "exporter_version": manifest["exporter"]["version"],
        "exporter_sha256": manifest["exporter"]["sha256"], "format_version": manifest["schema_version"],
        "models": models, "index": index,
    }
    encoded = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    require(hashlib.sha256(encoded).hexdigest()[:24] == manifest["bundle_id"], "Export bundle ID mismatch")
    for mid, model in models.items():
        require(model["source"]["ontology_sha256"] == manifest["ontology"]["sha256"], f"{mid}: wrong ontology fingerprint")
        for node in model["nodes"]:
            term = index["entities"].get(node["id"])
            require(term and term["definition"] == node.get("description"), f"{mid}: index disagrees with node {node['id']}")
        for edge in model["relations"]:
            term = index["object_properties"].get(edge["id"])
            require(term and (term["domain"], term["range"], term["definition"]) ==
                    (edge["from"], edge["to"], edge.get("description")), f"{mid}: index disagrees with relation {edge['id']}")
        for group in model["taxonomy_groups"]:
            field = {"subclass": "parents", "instance": "types"}.get(group["interpretation"])
            require(field and all(group["parent"] in index["entities"][n][field] for n in group["members"]),
                    f"{mid}: index disagrees with taxonomy {group['id']}")
    return index


def load_split_models(root):
    folder = root / "spec"
    manifest = load_ontology(folder / "manifest.json")
    policy = load_ontology(root / "mappings" / "manifest.json")
    require(set(policy) == {"models", "runtime"}, "Mapping manifest must define models and runtime")
    enabled = _ids(policy["models"], "enabled mappings")
    for directory in (folder, root / "mappings"):
        require(not directory.is_symlink() and not any(p.is_symlink() for p in directory.rglob("*")),
                f"Linked ontology files are not supported in {directory}")
    exported = manifest.get("kind") == "icareonto_agent_models"
    require(exported or manifest.get("kind") == "maya_screenshot_translation", "Unknown ontology spec format")
    require("runtime" not in manifest or (exported and manifest["runtime"] == {}), "Spec cannot supply MAYA runtime policy")
    entries = manifest["models"]
    ids = _ids([e["model_id"] for e in entries], "spec manifest")
    require(not (set(enabled) - set(ids)), f"Missing enabled spec models: {sorted(set(enabled) - set(ids))}")
    files = {p.relative_to(folder).as_posix() for p in folder.rglob("*" if exported else "*.json") if p.is_file()}
    expected = {"manifest.json", *(f"{mid}/model.json" for mid in ids)}
    if exported:
        expected.add("ontology-index.json")
    require(files == expected, f"Unexpected or missing spec files: {sorted(files ^ expected)}")
    mappings = root / "mappings"
    expected_mappings = {"manifest.json", *(f"{mid}.json" for mid in enabled)}
    actual_mappings = {p.relative_to(mappings).as_posix() for p in mappings.rglob("*.json")}
    require(actual_mappings == expected_mappings, f"Unexpected or missing mapping files: {sorted(actual_mappings ^ expected_mappings)}")
    models = {}
    by_id = {}
    for mid, entry in zip(ids, entries):
        require(entry["path"] == f"{mid}/model.json", f"{mid}: invalid spec path")
        model = load_ontology(folder / entry["path"])
        require(model.get("model_id") == mid, f"{mid}: spec model_id mismatch")
        require(STRUCTURE <= model.keys(), f"{mid}: missing spec fields {sorted(STRUCTURE - model.keys())}")
        for key in ("title", "version", "status"):
            require(isinstance(model[key], str) and model[key].strip(), f"{mid}: invalid {key}")
        require(isinstance(model["source"], dict), f"{mid}: invalid source")
        for key in ("nodes", "relations", "taxonomy_groups"):
            require(isinstance(model[key], list), f"{mid}: {key} must be a list")
            for term in model[key]:
                require(isinstance(term, dict) and isinstance(term.get("id"), str) and term["id"].strip(),
                        f"{mid}: invalid term ID in {key}")
        for group in model["taxonomy_groups"]:
            require(isinstance(group.get("members"), list) and isinstance(group.get("interpretation"), str),
                    f"{mid}: invalid taxonomy {group['id']}")
        descriptions = [model, *model["nodes"], *model["relations"]]
        for item in descriptions:
            if "description" in item:
                require(isinstance(item["description"], str), f"{mid}: invalid description on {item.get('id', mid)}")
        for key in model.keys() - STRUCTURE - {"description"}:
            require(exported and key in EXPORT_DEFAULTS and model[key] == EXPORT_DEFAULTS[key],
                    f"{mid}: unexpected spec field or agent setting {key}")
        models[mid] = model
        by_id[mid] = entry
    index = _verify_export(folder, manifest, models) if exported else {}
    combined = {}
    for mid in enabled:
        mapping = load_ontology(mappings / f"{mid}.json")
        require(mapping.get("model_id") == mid, f"{mid}: mapping model_id mismatch")
        targets = mapping.pop("expected_relation_targets", {})
        require(isinstance(targets, dict), f"{mid}: expected_relation_targets must be an object")
        used = {relation for binding in mapping.get("memory_bindings", []) if binding.get("status") == "active"
                for relation in binding["capture"].get("relation_mappings", {}).values()}
        require(set(targets) == used, f"{mid}: expected_relation_targets must cover all writable relation mappings")
        for edge in models[mid]["relations"]:
            if edge["id"] in targets:
                require(edge["to"] == targets[edge["id"]], f"{mid}: {edge['id']} target {edge['to']!r} differs from mapping expectation {targets[edge['id']]!r}")
        require(set(mapping) == {"model_id", *EXPORT_DEFAULTS}, f"{mid}: invalid or missing mapping fields")
        combined[mid] = {**{key: value for key, value in models[mid].items()
                            if key in STRUCTURE or key == "description"}, **mapping}
    effective = {key: value for key, value in manifest.items() if key != "kind"}
    effective.update(models=[by_id[mid] for mid in enabled], runtime=policy["runtime"])
    return effective, combined, models, index
