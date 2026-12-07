"""The partner release may change independently of MAYA's capture policy."""

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from maya.framework.ontology.check import snapshot
from maya.framework.ontology.registry import OntologyRegistry
from maya.framework.ontology.specification import STRUCTURE


class SplitOntologyTests(unittest.TestCase):
    def setUp(self):
        self.original = OntologyRegistry()
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        shutil.copytree(self.original.root / "mappings", self.root / "mappings")
        # Make editable fixtures even when the installed release is checksummed.
        spec = self.root / "spec"
        spec.mkdir()
        entries = []
        for mid, model in self.original.models.items():
            (spec / mid).mkdir()
            (spec / mid / "model.json").write_text(json.dumps({k: model[k] for k in STRUCTURE}))
            entries.append({"model_id": mid, "path": f"{mid}/model.json"})
        (spec / "manifest.json").write_text(json.dumps({"kind": "maya_screenshot_translation", "models": entries}))

    def edit(self, name, change):
        path = self.root / name
        data = json.loads(path.read_text())
        change(data)
        path.write_text(json.dumps(data))

    def test_spec_only_label_change_reaches_prompt_and_preserves_memory_contract(self):
        def rename(model):
            next(n for n in model["nodes"] if n["id"] == "medication_record")["label"] = "Medication entry"

        self.edit("spec/clinical_profile/model.json", rename)
        updated = OntologyRegistry(self.root)
        self.assertIn("Medication entry", updated.render_context("health_rag", ["clinical_profile"]))
        self.assertEqual(updated.active_bindings(), self.original.active_bindings())
        self.assertEqual(updated.memory_instructions(["clinical_profile"]), self.original.memory_instructions(["clinical_profile"]))
        self.assertNotEqual(snapshot(updated), snapshot(self.original))

    def test_new_partner_module_is_checked_but_not_routed_or_writable(self):
        folder = self.root / "spec" / "new_module"
        folder.mkdir()
        shutil.copy(self.root / "spec/exercise/model.json", folder / "model.json")
        self.edit("spec/new_module/model.json", lambda m: m.update(model_id="new_module"))
        self.edit("spec/manifest.json", lambda m: m["models"].append(
            {"model_id": "new_module", "path": "new_module/model.json"}))
        registry = OntologyRegistry(self.root)
        self.assertIn("new_module", registry.spec_models)
        self.assertEqual(registry.resolve_model_ids(["new_module"]), [])
        self.assertEqual(self.original.active_bindings(), registry.active_bindings())
        self.edit("spec/new_module/model.json", lambda m: m["nodes"].append(m["nodes"][0]))
        with self.assertRaisesRegex(ValueError, "new_module.*duplicate node"):
            OntologyRegistry(self.root)

    def test_mapped_relation_removal_or_reversal_names_affected_binding(self):
        path = "spec/clinical_profile/model.json"
        relation = "medication_record_prescribed_for"

        def reverse(model):
            edge = next(r for r in model["relations"] if r["id"] == relation)
            edge["from"], edge["to"] = edge["to"], edge["from"]

        self.edit(path, reverse)
        with self.assertRaisesRegex(ValueError, "medication_record_prescribed_for.*target"):
            OntologyRegistry(self.root)
        self.edit(path, lambda m: m.update(relations=[r for r in m["relations"] if r["id"] != relation]))
        with self.assertRaisesRegex(ValueError, "medication_records.*unknown relations.*prescribed_for"):
            OntologyRegistry(self.root)

    def test_each_side_rejects_fields_owned_by_the_other(self):
        self.edit("spec/exercise/model.json", lambda m: m.update(agent_contracts={"supervisor": {}}))
        with self.assertRaisesRegex(ValueError, "exercise.*agent_contracts"):
            OntologyRegistry(self.root)
        self.edit("spec/exercise/model.json", lambda m: m.pop("agent_contracts"))
        self.edit("mappings/exercise.json", lambda m: m.update(nodes=[]))
        with self.assertRaisesRegex(ValueError, "exercise.*mapping fields"):
            OntologyRegistry(self.root)

    def test_missing_enabled_model_blocks_startup(self):
        self.edit("spec/manifest.json", lambda m: m.update(models=[x for x in m["models"] if x["model_id"] != "exercise"]))
        with self.assertRaisesRegex(ValueError, "Missing enabled.*exercise"):
            OntologyRegistry(self.root)

    def test_multiple_missing_binding_nodes_are_reported_together(self):
        for mid in ("exercise", "knowledge_resource"):
            self.edit(f"mappings/{mid}.json", lambda m: m["memory_bindings"][0].update(node="missing"))
        with self.assertRaises(ValueError) as error:
            OntologyRegistry(self.root)
        for mid in ("exercise", "knowledge_resource"):
            self.assertIn(f"{mid}: binding", str(error.exception))

    def test_release_manifest_index_and_checksums(self):
        # A one-module release following the partner's canonical bundle format.
        folder = self.root / "spec"
        mapping = self.root / "mappings"
        shutil.rmtree(folder)
        folder.mkdir()
        mid = "example"
        (folder / mid).mkdir()
        for path in mapping.glob("*.json"):
            if path.name != "manifest.json":
                path.unlink()
        self.edit("mappings/manifest.json", lambda m: (
            m.update(models=[mid]), m["runtime"].update(agent_defaults={}, model_dependencies={})))
        neutral = dict(agent_contracts={}, procedure_contracts=[], memory_bindings=[], aliases=[],
                       review_notes=[], model_kinds=["data_schema"])
        (mapping / "example.json").write_text(json.dumps(dict(neutral, model_id=mid)))
        model = dict(neutral, model_id=mid, title="Example", version="1.0", status="ontology_export",
                     source={"ontology_sha256": "example"}, nodes=[{"id": "person", "description": "Person"}],
                     relations=[], taxonomy_groups=[])
        index = {"entities": {"person": {"definition": "Person"}}, "object_properties": {}, "data_properties": {}}
        manifest = dict(kind="icareonto_agent_models", schema_version="1.0.0", status="ontology_export",
                        models=[{"model_id": mid, "path": "example/model.json"}], ontology={"sha256": "example"},
                        licensing={}, exporter={"version": "1", "sha256": "export"}, profile={"sha256": "profile"})
        payload = dict(ontology=manifest["ontology"], licensing={}, profile_sha256="profile", exporter_version="1",
                       exporter_sha256="export", format_version="1.0.0", models={mid: model}, index=index)
        encoded = (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode()
        manifest["bundle_id"] = hashlib.sha256(encoded).hexdigest()[:24]
        manifest["files"] = {}
        for name, content in (("example/model.json", model), ("ontology-index.json", index)):
            encoded = json.dumps(content).encode()
            (folder / name).write_bytes(encoded)
            manifest["files"][name] = hashlib.sha256(encoded).hexdigest()
        (folder / "manifest.json").write_text(json.dumps(manifest))
        self.assertEqual(OntologyRegistry(self.root).index, index)
        self.edit("spec/ontology-index.json", lambda i: i["entities"].clear())
        with self.assertRaisesRegex(ValueError, "checksum mismatch.*ontology-index"):
            OntologyRegistry(self.root)
        self.edit("spec/manifest.json", lambda m: m["files"].update({
            "ontology-index.json": hashlib.sha256((folder / "ontology-index.json").read_bytes()).hexdigest()}))
        with self.assertRaisesRegex(ValueError, "bundle ID mismatch"):
            OntologyRegistry(self.root)
