# Main ontology and auxiliary clarification policy

These are separate sources with different responsibilities. The main ontology is
the partner ontology used across MAYA. The disambiguation ontology is MAYA's
application-level clarification policy; it is not another model in the partner
ontology.

| Source | Location | Used by |
| --- | --- | --- |
| Main partner ontology | `maya/framework/ontology/spec/` and `maya/framework/ontology/mappings/` | Supervisor model selection, HealthRAG, exercise decisions and ontology memory |
| Auxiliary disambiguation policy | `maya/framework/conversation/disambiguation_ontology.json` | HealthRAG clarification assessment and the supervisor's specialist-route guard |
| Legacy RDF/JSON exports | `maya/data/legacy_ontologies/` | Reference only; not loaded by the application |

## Updating the shared ontology

The ontology maintainer owns `maya/framework/ontology/spec/`. The checked-in baseline is the ten screenshot translations. For a formal iCARE release replace the **contents** of `spec/` with the partner's `ontology-models/` bundle (manifest, module JSON and ontology index). Include the applicable licence and notices when distributing the export. The registry verifies the released file hashes, bundle ID, and consistency between the terms and index. Use the complete export, including modules MAYA has not enabled.

The MAYA team owns `mappings/manifest.json` (ordered enabled IDs, agent defaults, dependencies and memory policy) and `mappings/<model_id>.json` (contracts, procedures, memory bindings, expected target classes for writable relations, aliases and review notes). The registry joins the two inputs by ID in memory on startup. A new spec module needs an explicit mapping and manifest entry before MAYA can use it. A new term in an existing module can affect rendered prompts. Changing a memory schema or identity field needs a separate record-compatibility review.

Open a PR against the branch used for deployment. Run `python -m maya.framework.ontology.check` locally. The **Ontology compatibility** workflow uses the same startup validation, runs offline runtime tests, and attaches a diff of the ontology, datatypes, policies, rendered prompts and writable bindings against the PR base. The hosted test report lists skips that require UCLM’s separately supplied libfhir wheel. Run the full offline acceptance suite with that wheel installed to cover those checks. Review the diff for changes in meaning even when the checks pass. To enforce the checks, a repository administrator can require **Validate ontology and agent mappings** and **Test ontology conversations and memory** in the target branch's rules. After merge, deploy the reviewed commit and restart MAYA.

The first 1.0.0 handoff still needs decisions on the draft bindings `exercise.plans` and `knowledge.recommendation_reviews`. Resolve those in the adoption PR with the ontology owner. The split itself preserves the baseline and the three active capture contracts.

## Auxiliary clarification policy

`framework/conversation/clarification.py` owns the single loader and renderer for
`disambiguation_ontology.json`. Both HealthRAG and the supervisor's route guard use
that loader. HealthRAG receives all rules; the route guard retains its existing
compact view. The JSON, rule IDs, numbering and rendered prompt text are unchanged.

HealthRAG combines these clarification rules with relevant main-ontology context,
participant memory, dialogue and available observations. The policy does not
define partner model IDs or memory bindings and is never registered as a main
ontology model. Keep it in the application delivery because those flows depend on
it, while identifying it separately from the partner ontology deliverable.

This is a structural change. It does not promote procedure contracts from prompt
guidance into deterministic graph gates or change which memory bindings are active.

## Legacy reference material

`Users.rdf`, `UsersData.rdf`, `Users.llm.json` and `UsersData.llm.json` are preserved
unchanged under `maya/data/legacy_ontologies/`. They are not part of the active
model registry. The unused `extractOnto.py` converter, which pointed at an obsolete
personal filesystem path, has been retired.

## Imports and verification

Shared code now imports `get_ontology_registry` or `OntologyRegistry` from
`maya.framework.ontology`. Clarification helpers are imported from
`maya.framework.conversation.clarification`. The previous
`maya.framework.ontologies` package has been removed.

Run offline regression tests from the repository root:

```bash
.venv/bin/python -m unittest discover -s maya/tests -p 'test_*.py' -q
```

Explicit end-to-end checks use real models and retrieval with isolated RAM memory
and synthetic tool responses:

```bash
.venv/bin/python -m maya.tests.live_health_config_scenarios
.venv/bin/python -m maya.tests.live_memory_conversation_scenarios
.venv/bin/python -m maya.tests.live_phyxio_session_scenarios
```

These cover clarification and query rewriting, ontology memory across conversations,
participant isolation, exercise routing and provider failures. They do not exercise
live mirror hardware. Generated reports are written to ignored `output/`.

## Memory-aware retrieval

For a personal HealthRAG question, the read selector sees the question and brief
descriptions of binding types available for that participant. Pending writes can
also nominate a type. Only verified records from selected bindings reach the
agent. Module definitions still follow the supervisor’s routing decision.
The full agent prompt and its record-only portion use the same records. HealthRAG rewrites the retrieval
query whenever those records are present, independently of the clarification
model's PICOT source labels. Clarification replies, conversation context and
observations also retain their existing rewrite paths. Definitions alone do not
trigger an extra model call.

If rewriting fails or returns an empty query, the fallback search includes the
question and supplied context, including record provenance, without adding the
ontology definitions to the search. Existing record filtering, projection and
limits are shared by both renderings. Non-self questions receive no participant
records; urgent responses still bypass retrieval. Cache fingerprints include the
record context supplied to retrieval, excluding older summaries that omitted it.

The `treatment_memory` live scenario deliberately removes `ontology_profile`
source labels to exercise the original failure. `memory_rewrite_failures` injects
a timeout and an empty rewrite through full supervisor conversations. Both use
real models and literature outside those fault injections.

An eligible clarification reply has its own source ID. A selector uses the reply
to choose the applicable writable bindings. Extraction and verification receive
only those contracts. The verifier checks the proposed fields and reviews each
remaining schema field against the assertion. A proposed addition needs a quote
from that assertion, schema validation and a second semantic verification before
it can be saved.
