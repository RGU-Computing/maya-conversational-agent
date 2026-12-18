# Mirror configuration examples

These files provide non-secret configuration examples with anonymous FHIR identity
lookup. They contain no real participant identifiers, credentials or observations.
Copy them to a private deployment directory and configure them for the authenticated
participant before starting MAYA.

- `session.json` contains a placeholder identity, supportive personality, Azure
  voice and automatic ASR language selection. Replace `REPLACE-WITH-PARTICIPANT-ID`
  in the private copy with the participant ID supplied by UCLM.
- `biomarkers.json` selects the read-only FHIR provider and
  `fhir.patient_id_source: "phyxio"`. The connected user's anonymous `fhirId` from
  `get_user_info()` supplies the required FHIR subject. The old username mapping
  is obsolete. `client-rgu.json` is resolved beside this configuration, so the
  profile is portable. No anonymous patient ID is stored in this profile.
- `exercise.json` preserves the Phyxio history provider, accepted statuses,
  pagination and metric settings.
- `runtime.env.example` preserves the selected runtime settings with configurable
  file paths. It contains shell expansions; do not pass it directly to systemd's
  `EnvironmentFile`. An installed unit needs explicit absolute paths.

The private session must match the authenticated participant logged into Phyxio.
When switching participants, replace the private session configuration and restart
MAYA. Fictional scenarios belong in the isolated test harnesses, never participant
records. Do not run the example's placeholder identity against real records.

To configure a mirror, copy the three JSON files to a private directory owned
by the service account (directory mode `700`, files `600`). Supply the authorized
`client-rgu.json` separately in that directory, keeping its token outside Git.
For a `token_file` credential, supply that file separately too; relative token
paths resolve against the credential JSON's directory. Preserve HTTPS and
certificate verification. Model, speech and database credentials remain in the
local `.env` or the service's private environment. The exact supplied libfhir
26.10.16 wheel, libphyxio-connect 26.10.26 and its matching ICE interface are also required; see
[the mirror handover](../../docs/MIRROR_HANDOVER.md).

From the repository root, with an absolute `MAYA_CONFIG_DIR` pointing to the
private copy and `MAYA_PYTHON` pointing to the tested environment's Python:

```bash
set -a
. deployment/mirror/runtime.env.example
set +a
"$MAYA_PYTHON" -m maya.cli.check_tools --session-config "$MAYA_SESSION_CONFIG"
"$MAYA_PYTHON" -m maya.framework.supervisor.run_with_vad --session-config "$MAYA_SESSION_CONFIG"
```

Only run one native runner at a time. These settings use normal participant
memory. For synthetic supervisor/main-runner tests, use the documented harnesses
that substitute service responses and isolate memory.

Configuration checks do not establish live identity or record access. Run the
live biomarker check with the participant logged in and the normal runner stopped;
it opens the Phyxio connection, resolves `fhirId`, and performs scoped FHIR reads.
The handover describes SDK data limitations and the required deployment checks.
