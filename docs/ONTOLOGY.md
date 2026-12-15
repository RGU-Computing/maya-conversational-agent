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

The ontology maintainer owns `maya/framework/ontology/spec/`. It contains the iCARE Onto 1.0.0 partner export. To update, replace its JSON files with the complete regenerated `ontology-models/` bundle (manifest, module JSON and ontology index), including modules MAYA has not enabled. Keep the applicable licence and notices alongside the bundle in `icareonto-notices/`. The partner verifier requires an exact inventory under `spec/`. The registry verifies the released file hashes, bundle ID, and consistency between the terms and index.

The MAYA team owns `mappings/manifest.json` (ordered enabled IDs, agent defaults, dependencies and memory policy) and `mappings/<model_id>.json` (contracts, procedures, memory bindings, expected target classes for writable relations, aliases and review notes). The registry joins the two inputs by ID in memory on startup. A new spec module needs an explicit mapping and manifest entry before MAYA can use it. A new term in an existing module can affect rendered prompts. Changing a memory schema or identity field needs a separate record-compatibility review.

Open a PR against the branch used for deployment. Run `python -m maya.framework.ontology.check` locally. The **Ontology compatibility** workflow uses the same startup validation, runs offline runtime tests, and attaches a diff of the ontology, datatypes, policies, rendered prompts and writable bindings against the PR base. The hosted test report lists skips that require UCLM’s separately supplied libfhir wheel. Run the full offline acceptance suite with that wheel installed to cover those checks. Review the diff for changes in meaning even when the checks pass. To enforce the checks, a repository administrator can require **Validate ontology and agent mappings** and **Test ontology conversations and memory** in the target branch's rules. After merge, deploy the reviewed commit and restart MAYA.

Agents receive the class and relationship definitions supplied in their selected modules, including configured defaults and dependencies. Routing uses titles, agent usage guidance and an optional module description when supplied by the exporter. The 1.0.0 export supplies term descriptions only. The memory selector reads the bound class definition to identify the relevant record type. Extraction and verification use the selected capture contracts and the participant’s statement. A revised definition takes effect after updating the bundle and restarting.

The former draft bindings `exercise.plans` and `knowledge.recommendation_reviews` are documented in the respective mapping review notes until the ontology owner identifies suitable targets. The three active capture contracts retain their existing storage fields and identity rules.

## Auxiliary clarification policy

`framework/conversation/clarification.py` owns the single loader and renderer for
`disambiguation_ontology.json`. Both HealthRAG and the supervisor's route guard use
that loader. HealthRAG receives all rules; the route guard retains its existing
compact view. The JSON, rule IDs, numbering and rendered prompt text are unchanged.

HealthRAG combines these clarification rules with the selected procedures and agent guidance,
verified participant records, dialogue and available observations. The answer model receives
the selected term definitions. The search rewriter receives the records, dialogue and
observations so an example mentioned in a definition cannot enter its prompt as patient history. The policy does not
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
