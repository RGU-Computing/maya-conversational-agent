"""Anonymous FHIR identity via Phyxio 26.10.26; synthetic transport only."""

import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from maya.framework.conversation.personalization import SessionConfig
from maya.tests.test_biomarkers import request
from maya.tests.test_phyxio_sessions import history_connection


def identity_connection():
    service = history_connection(SessionConfig(user_id="participant-001"), Mock())
    service._phyxio.get_user_info = Mock(return_value=json.dumps({"fhirId": "anonymous-a"}))
    return service


class PhyxioIdentityTests(unittest.TestCase):
    def setUp(self):
        self.connection = identity_connection()

    def resolve(self, user_id="participant-001"):
        return self.connection.fhir_patient_id(user_id)

    def test_documented_json_is_read_fresh_and_extra_fields_are_not_exposed(self):
        self.connection._phyxio.get_user_info.return_value = json.dumps(
            {"fhirId": "anonymous-a", "other": "private-data"})
        self.assertEqual(self.resolve(), "anonymous-a")
        self.assertEqual(self.resolve(), "anonymous-a")
        self.assertEqual(self.connection._phyxio.get_user_info.call_count, 2)

    def test_missing_or_invalid_id_does_not_use_username_or_previous_id(self):
        self.resolve()
        for value in (None, "", "not-json", "null", "[]", "{}", '{"error":"private-data"}',
                      *[json.dumps({"fhirId": value}) for value in
                        (None, 12, True, [], {}, "", " ", "anonymous-a ", "Patient/anonymous-a", "a" * 65)],
                      {"fhirId": "anonymous-a"}):
            with self.subTest(value=value):
                self.connection._phyxio.get_user_info.return_value = value
                with self.assertRaises((ValueError, OSError)) as caught:
                    self.resolve()
                self.assertNotIn("private-data", str(caught.exception))

    def test_old_connector_and_transport_errors_fail_without_raw_details(self):
        self.connection._phyxio.get_user_info.side_effect = RuntimeError("private-data")
        with self.assertRaises(OSError) as caught:
            self.resolve()
        self.assertNotIn("private-data", str(caught.exception))
        del self.connection._phyxio.get_user_info
        with self.assertRaises(OSError):
            self.resolve()

    def test_wrong_session_and_zero_or_multiple_clients_never_query_identity(self):
        with self.assertRaises(ValueError):
            self.resolve("other-participant")
        clients = self.connection._phyxio._admin_servant._clients
        original = clients.pop("one")
        with self.assertRaises(OSError):
            self.resolve()
        clients.update(one=original, two=SimpleNamespace(proxy=Mock()))
        with self.assertRaises(OSError):
            self.resolve()
        self.connection._phyxio.get_user_info.assert_not_called()

    def test_reconnection_during_lookup_is_rejected(self):
        def reconnect():
            self.connection._phyxio._admin_servant._clients["one"] = SimpleNamespace(proxy=Mock())
            return json.dumps({"fhirId": "anonymous-a"})
        self.connection._phyxio.get_user_info.side_effect = reconnect
        with self.assertRaises(OSError):
            self.resolve()

    def test_account_change_requires_restart_even_if_original_account_returns(self):
        self.resolve()
        for patient in ("anonymous-b", "anonymous-a"):
            self.connection._phyxio.get_user_info.return_value = json.dumps({"fhirId": patient})
            with self.assertRaises(ValueError):
                self.resolve()


@unittest.skipUnless(importlib.util.find_spec("libfhir"), "Requires UCLM libfhir.")
class PhyxioFHIRIntegrationTests(unittest.TestCase):
    def setUp(self):
        from maya.tests.test_fhir_biomarkers import CLIENT, configured_service, observation, records
        from maya.framework.integrations.biomarkers import load_biomarker_service

        folder = Path(self.enterContext(TemporaryDirectory()))
        configured_service(folder)
        # Load the old deployment shape unchanged: new default ignores its stale map.
        path = folder / "biomarkers.json"
        settings = json.loads(path.read_text())
        settings["fhir"].pop("patient_id_source")
        settings["patient_map"] = {"participant-001": "old-login-name"}
        path.write_text(json.dumps(settings))
        with patch.dict(os.environ, {"MAYA_BIOMARKER_CONFIG": str(path)}), patch(CLIENT) as client:
            client.return_value = Mock(spec=["get"])
            self.service = load_biomarker_service()
        self.assertTrue(self.service.uses_phyxio_identity)
        self.connection = identity_connection()
        self.enterContext(patch("maya.framework.integrations.phyxio.bridge.get_phyxio_service",
                                return_value=self.connection))
        self.record = observation(subject={"reference": "Patient/anonymous-a"})
        self.service.provider.client.get.return_value = records(self.record)

    def fetch(self):
        return self.service.fetch("participant-001", request("blood_pressure"), [])[0]

    def test_anonymous_id_reaches_real_sdk_subject_and_validation(self):
        from libfhir.client import FHIRProxyClient
        from maya.tests.test_fhir_biomarkers import response

        self.service.provider.client = FHIRProxyClient(url="https://fhir.invalid", token="synthetic-secret")
        self.assertIsNone(self.service.known_patient_id("participant-001"))
        with patch("requests.Session.get", return_value=response([self.record])) as transport:
            result = self.fetch()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(transport.call_args.kwargs["json"]["value"], {"subject": "anonymous-a"})
        self.assertEqual(self.connection._phyxio.get_user_info.call_count, 2)
        self.assertEqual(self.service.known_patient_id("participant-001"), "anonymous-a")
        self.assertEqual(self.service.config.patient_map["participant-001"], "old-login-name")
        self.assertNotIn("anonymous-a", json.dumps(self.service.model_results([result])))

    def test_unavailable_identity_never_falls_back_or_searches_unfiltered(self):
        for value in (None, "{}", '{"fhirId": ""}'):
            self.connection._phyxio.get_user_info.return_value = value
            self.assertEqual(self.fetch()["status"], "unavailable")
        self.service.provider.client.get.assert_not_called()

    def test_account_change_during_fhir_read_discards_result_and_blocks_next_read(self):
        self.connection._phyxio.get_user_info.side_effect = [
            '{"fhirId": "anonymous-a"}', '{"fhirId": "anonymous-b"}']
        self.assertEqual(self.fetch()["observations"], [])
        self.service.provider.client.get.reset_mock()
        self.assertEqual(self.fetch()["status"], "unavailable")
        self.service.provider.client.get.assert_not_called()

    def test_other_patient_response_still_fails_validation(self):
        from maya.tests.test_fhir_biomarkers import observation, records

        self.service.provider.client.get.return_value = records(observation())
        self.assertEqual(self.fetch()["status"], "unavailable")
        self.service.provider.client.get.assert_called_once_with("blood-pressure", subject="anonymous-a")

    def test_other_subject_or_session_cannot_read_records(self):
        self.assertEqual(self.service.fetch("participant-001", request("blood_pressure", subject="other"), []), [])
        self.connection._phyxio.get_user_info.assert_not_called()
        result = self.service.fetch("other-participant", request("blood_pressure"), [])
        self.assertEqual(result[0]["status"], "unavailable")
        self.service.provider.client.get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
