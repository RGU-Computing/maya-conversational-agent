"""The partner release may change independently of MAYA's capture policy."""

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from maya.framework.ontology.check import memory_review, snapshot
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

    def test_spec_only_definitions_reach_selected_prompts_after_reload(self):
        path = "spec/clinical_profile/model.json"
        def evolve(model):
            model["description"] = "Scope supplied by the ontology owner."
            model["nodes"].append({"id": "partner_example", "label": "Partner example",
                                   "description": "A newly released concept."})
            model["relations"].append({"id": "partner_edge", "label": "points to",
                                       "from": "medication_record", "to": "partner_example",
                                       "description": "A newly released relationship."})
            node = next(n for n in model["nodes"] if n["id"] == "medication_record")
            node["description"] = "A revised medication record definition."

        self.edit(path, evolve)
        registry = OntologyRegistry(self.root)
        catalog = registry.catalog_for_agent("supervisor")
        self.assertIn("Scope supplied by the ontology owner.", catalog)
        self.assertNotIn("A newly released concept.", catalog)
        for agent in ("supervisor", "health_rag", "phyxio_exercise_agent"):
            context = registry.render_context(agent, ["clinical_profile"])
            for description in ("Scope supplied by the ontology owner.", "A newly released concept.",
                                "A newly released relationship.", "A revised medication record definition."):
                self.assertIn(description, context)
        self.assertNotIn("A newly released concept.", registry.render_context("health_rag", ["knowledge_resource"]))
        self.assertEqual(registry.active_bindings(), self.original.active_bindings())
        paths = {"clinical_profile.medication_records"}
        selected = [(mid, b) for mid, b in registry.active_bindings() if b["path"] in paths]
        choices = registry.binding_catalog(selected)
        self.assertEqual(set(choices), paths)
        self.assertIn("A revised medication record definition.", choices["clinical_profile.medication_records"])
        for build in (registry.memory_instructions, registry.memory_verification_instructions):
            prompt = build(["clinical_profile"], binding_paths=paths)
            self.assertNotIn("A revised medication record definition.", prompt)
            self.assertNotIn("A newly released relationship.", prompt)
            self.assertNotIn("A newly released concept.", prompt)
            self.assertNotIn("clinical_profile.condition_records", prompt)
            self.assertNotIn("A revised medication record definition.", build([]))
        self.edit(path, lambda m: m["nodes"][-1].update(description="Updated definition after restart."))
        reloaded = OntologyRegistry(self.root).render_context("health_rag", ["clinical_profile"])
        self.assertIn("Updated definition after restart.", reloaded)
        self.assertNotIn("A newly released concept.", reloaded)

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

    def test_memory_review_finds_connected_changes_without_enabling_new_fields(self):
        def evolve(model):
            model["nodes"].extend({"id": key} for key in ("new_detail", "new_kind", "unrelated"))
            model["relations"].extend([
                {"id": "incoming", "from": "new_detail", "to": "medication_record"},
                {"id": "outgoing", "from": "medication_record", "to": "new_detail"},
                {"id": "other", "from": "new_detail", "to": "unrelated"},
            ])
            model["taxonomy_groups"].append({"id": "kinds", "interpretation": "subclass",
                                             "parent": "medication", "members": ["new_kind"]})
            next(n for n in model["nodes"] if n["id"] == "medication")["description"] = "Revised meaning"
            edge = next(e for e in model["relations"] if e["id"] == "medication_record_prescribed_for")
            edge["description"] = "Revised purpose"

        self.edit("spec/clinical_profile/model.json", evolve)
        updated = OntologyRegistry(self.root)
        report = "\n".join(memory_review(self.original, updated))
        for item in ("--incoming-->", "--outgoing-->", "new connected concept new_detail",
                     "new connected concept new_kind", "changed definition of medication",
                     "changed mapped relation medication_record --medication_record_prescribed_for-->"):
            self.assertIn(item, report)
        self.assertNotIn("unrelated", report)
        self.assertNotIn("condition_records", report)
        self.assertEqual(updated.active_bindings(), self.original.active_bindings())
        self.assertEqual(memory_review(updated, updated), [])

    def test_new_inherited_relation_is_reviewed_for_each_affected_binding(self):
        def extend_parent(model):
            model["relations"].append({"id": "new_link", "from": "clinical_record", "to": "medication"})

        self.edit("spec/clinical_profile/model.json", extend_parent)
        findings = memory_review(self.original, OntologyRegistry(self.root))
        self.assertCountEqual([line.split(":")[0] for line in findings if "--new_link-->" in line],
                              ["clinical_profile.medication_records", "clinical_profile.condition_records"])

    def test_initial_memory_review_lists_only_writable_bindings(self):
        findings = memory_review(None, self.original)
        self.assertCountEqual(findings, [f"{b['path']}: review new writable binding"
                                         for _, b in self.original.active_bindings()])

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
        extra = folder / "notes.txt"
        extra.write_text("Outside the partner bundle")
        with self.assertRaisesRegex(ValueError, "Unexpected or missing spec files.*notes"):
            OntologyRegistry(self.root)
        extra.unlink()
        self.edit("spec/ontology-index.json", lambda i: i["entities"].clear())
        with self.assertRaisesRegex(ValueError, "checksum mismatch.*ontology-index"):
            OntologyRegistry(self.root)
        self.edit("spec/manifest.json", lambda m: m["files"].update({
            "ontology-index.json": hashlib.sha256((folder / "ontology-index.json").read_bytes()).hexdigest()}))
        with self.assertRaisesRegex(ValueError, "bundle ID mismatch"):
            OntologyRegistry(self.root)
