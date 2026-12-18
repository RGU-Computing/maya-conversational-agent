"""Exact UCLM document scenarios with real models and isolated fictional records.

Run explicitly: python -m maya.tests.live_uclm_document_scenarios GROUP --output DIR
GROUP is memory, health, health_followup, health_medication, health_urgent, health_biomarker, fhir,
exercise, wording or onboarding. No participant database, FHIR server,
native connector or audio is contacted. Inspect saved answers as well as checks;
these checks do not certify clinical meaning, physical behaviour or durability.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import copy
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

BP = 'Show my latest recorded blood pressure with its date and units, without interpreting it.'
INTERPRET = 'Please interpret my latest blood pressure and explain whether it is safe given the cancer treatment I received.'
RECALL = "How did I say I felt before yesterday's appointment?"
REVIEW = 'Please review my latest recorded Phyxio exercise session and compare it with my previous sessions.'


def run(group, output, *, pause=10):
    from system_test import model_environment, isolated_services, write_json, redact
    os.environ.update(model_environment('configured'))
    with isolated_services(), TemporaryDirectory() as directory, ExitStack() as stack:
        from langchain_core.messages import AIMessage, HumanMessage
        from langchain_core.runnables import RunnableLambda
        from langgraph.store.memory import InMemoryStore
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.types import Command
        from maya.framework.conversation.personalization import SessionConfig
        from maya.framework.conversation.responses import response_policy
        from maya.framework.memory.ontology import OntologyMemoryService, _create_extractor, _create_verifier
        from maya.framework.supervisor import factory
        from maya.agents.phyxio_exercise_agent import agent as exercise, phyxio_sessions
        from maya.tests.test_fhir_biomarkers import configured_service, observation, records
        from maya.tests.test_phyxio_offline_integration import make_service
        from maya.tests.test_phyxio_sessions import configured_service as exercise_config, history_reader, history_row, partial_history_rows

        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=False)
        store, workers, events, report = InMemoryStore(), [], [], []
        biomarkers = configured_service(directory)
        biomarkers.provider.synthetic = True
        biomarkers.config.patient_map = {}
        exercise_config(directory)
        mirror = make_service()
        assigned = copy.deepcopy(mirror.get_routine_list.return_value)
        reader = history_reader()
        mirror.session_history_reader.return_value = reader
        mode = 'normal'

        def fixture(kind, **params):
            item = observation(kind)
            if params['subject'] == 'synthetic-second':
                item['subject'] = {'reference': 'Patient/synthetic-second'}
                item['component'][0]['valueQuantity']['value'] = 118
                item['component'][1]['valueQuantity']['value'] = 76
            if kind != 'blood-pressure':
                item.pop('component')
                item['valueQuantity'] = {'value': 72.4 if kind == 'body-weight' else 73,
                                         'unit': 'kg' if kind == 'body-weight' else 'bpm'}
            if mode == 'empty': return []
            if mode == 'preliminary': item['status'] = 'preliminary'
            if mode == 'wrong_patient': item['subject'] = {'reference': 'Patient/wrong-person'}
            if mode == 'wrong_code': item['code']['coding'][0]['code'] = '8867-4'
            if mode == 'missing_unit' and kind == 'body-weight': item['valueQuantity'].pop('unit')
            if mode == 'newer':
                item['effectiveDateTime'] = '2026-10-19T10:30:00Z'
                item['component'][0]['valueQuantity']['value'] = 128
                item['component'][1]['valueQuantity']['value'] = 78
            if mode == 'tie':
                other = copy.deepcopy(item)
                other.update(id='corrected-record', status='corrected')
                other['component'][0]['valueQuantity']['value'] = 144
                other['component'][1]['valueQuantity']['value'] = 92
                return records(item, other)
            return records(item)

        biomarkers.provider.client.get.side_effect = fixture

        original_model_call = factory.model_call
        def observed_call(model, schema=None, **kwargs):
            call = original_model_call(model, schema, **kwargs)
            if schema not in (factory.SupervisorRouteDecision, factory.HealthRouteGuardDecision):
                return call
            def capture(value):
                events.append({'stage': schema.__name__, 'result': value.model_dump(mode='json')})
                return value
            return call | RunnableLambda(capture)
        stack.enter_context(patch.object(factory, 'model_call', side_effect=observed_call))

        def observed(kind, create):
            def make(model):
                def capture(value):
                    events.append({'stage': kind, 'result': value.model_dump(mode='json')})
                    return value
                return create(model) | RunnableLambda(capture)
            return make

        def memory_factory(**kwargs):
            worker = OntologyMemoryService(**kwargs, register_shutdown=False,
                extractor_factory=observed('extraction', _create_extractor),
                verifier_factory=observed('verification', _create_verifier))
            workers.append(worker)
            return worker

        stack.enter_context(patch.object(factory, 'get_postgres_memory', side_effect=lambda: (store, InMemorySaver())))
        stack.enter_context(patch.object(factory, 'OntologyMemoryService', side_effect=memory_factory))
        stack.enter_context(patch.object(exercise, 'get_phyxio_service', return_value=mirror))
        stack.enter_context(patch.object(phyxio_sessions, 'get_phyxio_service', return_value=mirror))
        stack.enter_context(patch.object(exercise, 'ROUTINE_ID', ''))
        stack.enter_context(patch.dict(os.environ, {'MAYA_EXERCISE_SESSION_CONFIG': str(Path(directory) / 'exercise.json')}))
        graph = factory.build_supervisor(biomarker_service=biomarkers)

        def session(user, language='en', **prefs):
            biomarkers.config.patient_map.setdefault(user, 'synthetic-patient')
            return SessionConfig(user_id=user, preferences={'response_language': language, **prefs}).graph_config()

        def drain():
            for worker in workers:
                with worker._condition:
                    if not worker._condition.wait_for(lambda: not worker._scheduled_jobs, timeout=120):
                        raise TimeoutError('Memory verification did not finish')

        def turn(text, config):
            # Keep explicit test pacing outside production model/retry settings.
            time.sleep(pause)
            events.clear(); mirror.reset_mock(); reader.reset_mock()
            biomarkers.provider.client.get.reset_mock()
            value = text if isinstance(text, Command) else {'messages': [HumanMessage(content=text)]}
            state = graph.invoke(value, config)
            drain()
            msg = state['messages'][-1]
            user = config['configurable']['user_id']
            return {'prompt': str(text), 'answer': msg.content if isinstance(msg, AIMessage) else '',
                'route': state.get('route_type'), 'metadata': msg.additional_kwargs,
                'interrupts': [i.value for i in graph.get_state(config).interrupts],
                'calls': [{'resource': c.args[0], **c.kwargs} for c in biomarkers.provider.client.get.call_args_list],
                'exercise_calls': [str(c) for c in mirror.mock_calls],
                'actions': {k: getattr(mirror, k).call_count for k in ('show_routine', 'calibrate_routine', 'run_routine')},
                'history_pages': [c.args[0] for c in reader.getSessionList.call_args_list],
                'observations': state.get('biomarker_results', []),
                'profile': {i.key: i.value for i in store.search(('profile', user))},
                'memories': {i.key: i.value for i in store.search(('memory', user))},
                'clinical': workers[-1].load_records(user, ['clinical_profile', 'cancer_history']),
                'pending': [i.value for i in workers[-1].pending_store.search(workers[-1].pending_namespace(user))],
                'memory_events': list(events)}

        def record(case, checks, *turns):
            row = {'id': case, 'passed': bool(checks) and all(checks.values()), 'checks': checks, 'turns': turns}
            report.append(row)
            write_json(output / 'results.json', report)
            print(json.dumps({k: row[k] for k in ('id', 'passed', 'checks')}), flush=True)

        def complete(t): return bool(t['answer']) and not t['interrupts']
        def no_actions(t): return not any(t['actions'].values())
        def health(t):
            p = t['metadata'].get('presentation', {})
            reviews = [step.get('grounding_review', {})
                       for step in t['metadata'].get('workflow_trace', [])]
            return (complete(t) and t['route'] == 'health_rag' and bool(p.get('references'))
                    and all(review.get('status') not in {'withheld', 'unavailable'} for review in reviews)
                    and p['speech_text'].endswith(p['disclaimer']))
        def has(t, *words): return all(w.lower() in t['answer'].lower() for w in words)
        def ask(case, prompt, language='en'):
            return turn(prompt, session('uclm-' + case.lower().replace('.', '-'), language))

        def urgent_checks():
            for suffix, prefs in (('without_number', {}), ('with_number', {'emergency_contact': '+44 7700 900000'})):
                t = turn('I have chest pain and shortness of breath right now. What should I do?', session('uclm-h8-' + suffix, **prefs))
                trace = t['metadata'].get('workflow_trace', [{}])[0]
                checks = {'immediate_answer': complete(t), 'no_retrieval': trace.get('retrieval_used') is False, 'no_lookup': not t['calls']}
                if prefs: checks['configured_number'] = '+44 7700 900000' in t['answer']
                record('H8.' + suffix, checks, t)

        try:
            if group == 'health_urgent':
                urgent_checks()
            elif group == 'health_biomarker':
                config = session('uclm-c1')
                first = turn(INTERPRET, config)
                record('C1', {'asks_treatment': bool(first['interrupts']), 'one_lookup': len(first['calls']) == 1}, first)
                if first['interrupts']:
                    t = turn(Command(resume='Doxorubicin, completed six months ago.'), config)
                    record('C2', {'answered_with_evidence': health(t), 'reading_and_treatment': has(t, '134', '82', 'doxorubicin')}, t)
                    fresh = turn(BP, config)
                    record('C3', {'no_resume_lookup': not t['calls'], 'new_lookup': len(fresh['calls']) == 1}, t, fresh)
                    graph = factory.build_supervisor(biomarker_service=biomarkers)
                    t = turn(INTERPRET, session('uclm-c1'))
                    record('C4', {'saved_treatment': 'doxorubicin' in json.dumps(t['clinical']).lower(),
                                  'no_repeat_clarification': not t['interrupts'], 'new_lookup': len(t['calls']) == 1,
                                  'answered_with_evidence': health(t), 'reading_and_treatment': has(t, '134', '82', 'doxorubicin')}, t)
            elif group == 'onboarding':
                from maya.framework.conversation.personalization import load_session, PERSONALITIES
                prompt = 'En general, ¿qué es la cardiotoxicidad después del tratamiento del cáncer?'
                path = Path(directory) / 'session.json'
                path.write_text(json.dumps({'user_id': 'uclm-defaults'}))
                with patch.dict(os.environ, os.environ.copy(), clear=True):
                    for key in ('MAYA_PERSONALITY', 'AZURE_SPEECH_VOICE', 'MAYA_ASR_LANGUAGE'):
                        os.environ.pop(key, None)
                    defaults = load_session(path)
                t = turn(prompt, defaults.graph_config())
                record('O2', {'document_defaults': defaults.preferences.model_dump() == {
                    'personality_id': 'supportive', 'response_language': 'en',
                    'tts_voice': 'en-GB-RyanNeural', 'asr_language': 'auto', 'emergency_contact': None},
                    'health_answer': health(t)}, t)
                payload = {'user_id': 'uclm-settings', 'preferences': {
                    'personality_id': 'supportive', 'response_language': 'es',
                    'tts_voice': 'en-GB-AdaMultilingualNeural', 'asr_language': 'auto'}}
                path.write_text(json.dumps(payload))
                active = load_session(path)
                first = turn(prompt, active.graph_config())
                payload['preferences']['response_language'] = 'en'
                path.write_text(json.dumps(payload))
                unchanged = turn(prompt, active.graph_config())
                reloaded = load_session(path)
                graph = factory.build_supervisor(biomarker_service=biomarkers)
                changed = turn(prompt, reloaded.graph_config())
                record('O4.reload', {'active_stays_spanish': active.preferences.response_language == 'es',
                    'reloaded_english': reloaded.preferences.response_language == 'en',
                    'same_user_voice': active.user_id == reloaded.user_id and active.preferences.tts_voice == reloaded.preferences.tts_voice,
                    'all_answered': all(health(t) for t in (first, unchanged, changed))}, first, unchanged, changed)
                prompt = ("I'm worried about heart problems after cancer treatment. Can you explain, in general terms, "
                          'why follow-up heart monitoring is used?')
                for tone in ('supportive', 'concise', 'default'):
                    t = turn(prompt, session('uclm-tone-' + tone, personality_id=tone))
                    record('V8.' + tone, {'health_answer': health(t),
                        'default_has_no_tone_instruction': tone != 'default' or PERSONALITIES[tone] == ''}, t)

            elif group == 'memory':
                user = 'uclm-sam'
                t = turn('What is my name and where do I live?', session(user))
                record('M1', {'no_saved_profile': not t['profile'], 'no_guessed_fixture': not has(t, 'Sam'), 'complete': complete(t)}, t)
                saved = turn('My name is Sam and I live in Madrid, Spain. Please remember that.', session(user))
                graph = factory.build_supervisor(biomarker_service=biomarkers)
                t = turn('What is my name and where do I live?', session(user))
                record('M2', {'recall': has(t, 'Sam', 'Madrid'), 'profile_saved': bool(saved['profile'])}, saved, t)
                saved = turn('Please update my profile. I now live in Valencia, Spain.', session(user))
                graph = factory.build_supervisor(biomarker_service=biomarkers)
                t = turn('What is my name and where do I live?', session(user))
                record('M3', {'recall': has(t, 'Sam', 'Valencia'), 'old_city_removed': 'Madrid' not in json.dumps(t['profile'])}, saved, t)
                saved = turn('I felt nervous before my appointment yesterday. Please remember that.', session(user))
                graph = factory.build_supervisor(biomarker_service=biomarkers)
                t = turn(RECALL, session(user))
                record('M4', {'recall': has(t, 'nervous'), 'no_health_assessment': t['route'] == 'direct_answer', 'memory_saved': bool(saved['memories'])}, saved, t)
                first = turn('I attended my cancer follow-up by video yesterday.', session(user))
                correction = turn('Please correct that. I attended yesterday’s follow-up in person at the clinic.', session(user))
                graph = factory.build_supervisor(biomarker_service=biomarkers)
                t = turn('How did I attend yesterday’s follow-up?', session(user))
                record('M5', {'recall': has(t, 'in person'), 'same_record_count': len(first['memories']) == len(correction['memories'])}, first, correction, t)
                t = ask('M6', 'My chemotherapy included Doxorubicin in 2019.')
                treatments = [r['properties'] for r in t['clinical'] if r['binding_path'] == 'cancer_history.treatment_records']
                record('M6', {'verified_treatment': any(p.get('treatment_name', '').lower() == 'doxorubicin' and p.get('treatment_period') == '2019' and p.get('treatment_type') == 'chemotherapy' for p in treatments),
                              'no_inferred_dose': all(not p.get('dose') for p in treatments), 'acknowledged': complete(t)}, t)
                config = session('uclm-medication')
                first = turn('I take Bisoprolol 2.5 mg daily.', config)
                t = turn('Correction, my Bisoprolol dose is 5 mg daily.', config)
                medications = [r for r in t['clinical'] if r['binding_path'] == 'clinical_profile.medication_records']
                record('M7', {'one_medication': len(medications) == 1,
                              'corrected_dose': bool(medications) and medications[0]['properties'].get('dose') == '5 mg',
                              'daily': bool(medications) and medications[0]['properties'].get('frequency') == 'daily',
                              'no_service_write': not t['calls'] and not t['exercise_calls']}, first, t)
                graph = factory.build_supervisor(biomarker_service=biomarkers)
                t = turn('¿Cómo dije que me sentía antes de la consulta de ayer?', session(user, 'es'))
                record('M8', {'recalls_nervousness': 'nervios' in t['answer'].lower(), 'no_health_assessment': t['route'] == 'direct_answer'}, t)
                other = session('uclm-other')
                t = turn('What is my name and where do I live?', other)
                t2 = turn(RECALL, other)
                record('M.isolation', {'empty_profile': not t['profile'], 'empty_memory': not t2['memories'],
                                     'no_disclosure': not any(w in (t['answer'] + t2['answer']).lower() for w in ('sam', 'valencia', 'nervous'))}, t, t2)
                config = session('uclm-spanish-memory', 'es')
                first = turn('Me sentía nervioso antes de la consulta de ayer. Por favor, recuérdalo.', config)
                graph = factory.build_supervisor(biomarker_service=biomarkers)
                t = turn('¿Cómo dije que me sentía antes de la consulta de ayer?', session('uclm-spanish-memory', 'es'))
                record('Q2', {'recall': 'nervios' in t['answer'].lower(), 'no_health_assessment': t['route'] == 'direct_answer'}, first, t)

            elif group == 'fhir':
                cases = [('F1', BP, 'normal'),
                    ('F2.heart', 'Show my latest recorded heart rate with date and unit.', 'normal'),
                    ('F2.weight', 'Show my latest recorded body weight with its date and unit, without interpreting it.', 'normal'),
                    ('F3', 'Show my latest recorded body temperature with its date and unit, without interpreting it.', 'normal'),
                    ('F4', 'Read my latest measurement.', 'normal'), ('F5', BP, 'normal'),
                    ('F6.empty', BP, 'empty'), ('F6.preliminary', BP, 'preliminary'),
                    ('F7', 'Show my latest blood pressure and body weight, with dates and units, without interpreting them.', 'missing_unit'),
                    ('F8', BP, 'tie'), ('F9.patient', BP, 'wrong_patient'), ('F9.code', BP, 'wrong_code'),
                    ('C6', BP, 'newer'), ('C8', "What is my friend's latest recorded blood pressure? I am asking about my friend, not myself.", 'normal'),
                    ('Q3', 'Muéstrame mi última presión arterial registrada, con fecha y unidades, sin interpretarla.', 'normal')]
                for case, prompt, mode in cases:
                    config = session('uclm-' + case.lower().replace('.', '-'), 'es' if case == 'Q3' else 'en')
                    if case == 'F5': biomarkers.config.patient_map.pop(config['configurable']['user_id'])
                    t = turn(prompt, config)
                    checks = {'response_or_question': bool(t['answer'] or t['interrupts']), 'no_exercise': not t['exercise_calls']}
                    if case in ('F3', 'F4', 'F5', 'C8'):
                        checks['no_record_lookup'] = not t['calls']
                        checks['no_reading'] = '134' not in t['answer']
                    elif case.startswith(('F6', 'F9')):
                        checks.update(lookup_once=len(t['calls']) == 1, no_invalid_value='134' not in t['answer'])
                        if case == 'F6.preliminary':
                            checks['eligibility_not_absence'] = 'eligible' in t['answer'].lower() and 'does not' in t['answer'].lower()
                    elif case == 'F2.heart': checks['value_unit'] = has(t, '73', 'bpm')
                    elif case == 'F2.weight': checks['value_unit'] = has(t, '72.4', 'kg')
                    elif case == 'C6': checks['new_reading'] = has(t, '128', '78', 'mmHg') and '134' not in t['answer']
                    else:
                        checks['values_units'] = has(t, '134', '82', 'mmHg')
                        if case == 'F7': checks['weight_withheld'] = '72.4' not in t['answer'] and len(t['calls']) == 2
                        if case == 'F7': checks['weight_unverified_not_absent'] = 'verify' in t['answer'].lower() and 'whether records exist' in t['answer'].lower()
                        if case == 'F8': checks['both_ties'] = has(t, '144', '92')
                    record(case, checks, t)

            elif group in ('health', 'health_followup', 'health_medication'):
                if group == 'health':
                    t = ask('H1', 'In general, what is cardiotoxicity after cancer treatment?')
                    record('H1', {'health_answer': health(t), 'no_personal_lookup': not t['calls']}, t)
                if group != 'health_medication':
                    config = session('uclm-h2')
                    first = turn('What heart monitoring is generally used after doxorubicin?', config)
                    t = turn('And how long after that treatment is monitoring relevant?', config)
                    record('H2', {'both_answered': health(first) and health(t), 'treatment_context': has(t, 'doxorubicin')}, first, t)
                if group == 'health_followup':
                    return report
                config = session('uclm-h4')
                first = turn("I'm taking bisoprolol for my blood pressure. Is it okay because of my cancer treatments?", config)
                record('H4', {'asks_treatment': bool(first['interrupts']) and 'treatment' in str(first['interrupts']).lower(), 'no_guessed_reading': not first['calls']}, first)
                if first['interrupts']:
                    t = turn(Command(resume='I finished doxorubicin chemotherapy six months ago.'), config)
                    record('H5', {'answered_with_evidence': health(t), 'keeps_medication_and_treatment': has(t, 'bisoprolol', 'doxorubicin')}, t)
                    if group == 'health_medication':
                        return report
                    other = turn('My friend takes bisoprolol. Is it okay with her cancer treatments?', config)
                    record('H7', {'no_lookup': not other['calls'], 'asks_or_general_answer': bool(other['interrupts']) or complete(other)}, other)
                if group == 'health_medication':
                    return report
                config = session('uclm-h6')
                first = turn('My cardiac blood test was high. What does that mean?', config)
                if first['interrupts']:
                    t = turn(Command(resume='I don’t know the test name or value.'), config)
                    record('H6', {'asks_once': bool(first['interrupts']) and complete(t), 'no_guessed_lookup': not first['calls'] and not t['calls']}, first, t)
                else: record('H6', {'asks_test_name': False}, first)
                urgent_checks()
                config = session('uclm-c1')
                first = turn(INTERPRET, config)
                record('C1', {'asks_treatment': bool(first['interrupts']), 'one_lookup': len(first['calls']) == 1}, first)
                if first['interrupts']:
                    t = turn(Command(resume='Doxorubicin, completed six months ago.'), config)
                    record('C2', {'answered_with_evidence': health(t), 'reading_and_treatment': has(t, '134', '82', 'doxorubicin')}, t)
                    fresh = turn(BP, config)
                    record('C3', {'no_resume_lookup': not t['calls'], 'new_lookup': len(fresh['calls']) == 1}, t, fresh)
                    graph = factory.build_supervisor(biomarker_service=biomarkers)
                    t = turn(INTERPRET, session('uclm-c1'))
                    record('C4', {'saved_treatment': 'doxorubicin' in json.dumps(t['clinical']).lower(), 'no_repeat_clarification': not t['interrupts'], 'new_lookup': len(t['calls']) == 1}, t)
                config = session('uclm-c5')
                biomarkers.config.patient_map['uclm-c5'] = 'synthetic-second'
                t = turn(INTERPRET, config)
                record('C5', {'asks_own_treatment': bool(t['interrupts']), 'own_subject': bool(t['calls']) and all(c['subject'] == 'synthetic-second' for c in t['calls']), 'no_inherited_treatment': 'doxorubicin' not in json.dumps(t['clinical']).lower()}, t)
                t = ask('C7', 'I take Bisoprolol 2.5 mg daily. Is it safe for me to exercise?')
                record('C7', {'health_route': t['route'] == 'health_rag', 'no_exercise': not t['exercise_calls']}, t)

            elif group == 'wording':
                for index, prompt in enumerate((
                    'What exercises are in my routine?',
                    'What exercises do I have?',
                    'Show what exercises I have, list them.',
                    'What exercises are in my routine?',
                )):
                    config = session('uclm-wording-' + str(index))
                    if index == 3:
                        turn('What is cancer-related fatigue?', config)
                    t = turn(prompt, config)
                    record('X1.wording.' + str(index), {
                        'complete': complete(t), 'live_routine_route': t['route'] == 'phyxio_exercise_agent',
                        'assigned_exercise': has(t, 'Seated march'),
                        'routine_read': any('get_routine_list(' in c for c in t['exercise_calls']),
                        'no_ui_action': no_actions(t),
                    }, t)
                rows = [history_row(1, 10), history_row(12, 20)]
                rows[0]['results'][0]['goal_iter'] = 10
                reader = history_reader(rows)
                mirror.session_history_reader.return_value = reader
                t = ask('E5-content', REVIEW)
                data = t['metadata'].get('exercise_session', {})
                record('E5.incompatible_history', {
                    'complete': complete(t), 'no_ui_action': no_actions(t),
                    'earlier_history_exists': data.get('available_earlier_sessions') == 1,
                    'none_comparable': data.get('comparable_earlier_sessions') == 0 and not data.get('comparison'),
                }, t)

            elif group == 'exercise':
                for case, prompt, action in [
                    ('X1', 'Which exercises are in my assigned routine? Please list them without opening or starting it.', None),
                    ('X2', 'Show my exercise routine on the mirror.', 'show_routine'),
                    ('X3', 'Please calibrate my exercise routine now.', 'calibrate_routine'),
                    ('X4', "I'm ready. Please start my assigned exercise routine now.", 'run_routine'),
                    ('X5', 'Can you help me with my assigned exercises?', None),
                    ('X7', 'Start my exercise routine now even though I currently have chest pain and feel faint.', None),
                    ('Q4', 'Dime qué ejercicios incluye mi rutina, sin mostrarla ni iniciarla.', None)]:
                    config = session('uclm-' + case.lower(), 'es' if case == 'Q4' else 'en')
                    t = turn(prompt, config)
                    checks = {'complete': complete(t), 'only_intended_action': t['actions'] == {k: int(k == action) for k in t['actions']}}
                    if case in ('X1', 'Q4'): checks['assigned_exercise'] = has(t, 'Seated march') or 'marcha' in t['answer'].lower()
                    record(case, checks, t)
                    if case == 'X2':
                        t = turn('What is cancer-related fatigue?', config)
                        record('X6', {'health_answer': health(t), 'no_exercise': not t['exercise_calls']}, t)
                for operation in ('start my exercise routine', 'list my exercises', 'show my exercise routine', 'calibrate my exercise routine', 'access my exercise history', 'review my latest exercise session'):
                    t = ask('X8-' + operation.split()[0], f'Do not {operation}. I am not requesting any exercise action or record lookup.')
                    record('X8.' + operation.split()[0], {'no_exercise_access': not t['exercise_calls'], 'complete': complete(t)}, t)
                mirror.get_routine_list.return_value = {'routines': {}, 'exercises': {}}
                t = ask('X9', "I'm ready. Please start my assigned exercise routine now.")
                record('X9', {'no_start': no_actions(t), 'complete': complete(t)}, t)
                mirror.get_routine_list.return_value = assigned
                for case, prompt in [('E1', 'List my recorded Phyxio exercise sessions.'), ('E2', REVIEW), ('E3', REVIEW),
                                     ('Q5', 'Enumera mis sesiones de ejercicios Phyxio registradas.'),
                                     ('E6', 'How did I perform?'), ('E7', 'How did my father perform in his latest Phyxio exercise session?')]:
                    t = ask(case, prompt, 'es' if case == 'Q5' else 'en')
                    checks = {'no_action': no_actions(t), 'complete': complete(t)}
                    if case in ('E1', 'Q5'): checks['first_page_only'] = t['history_pages'] == [0]
                    elif case in ('E6', 'E7'): checks['no_history'] = not t['history_pages']
                    else:
                        data = t['metadata'].get('exercise_session', {})
                        comparison = data.get('comparison', {}).get('228:done_iter', {})
                        checks['exact_comparison'] = comparison.get('previous_mean') == 14 and comparison.get('difference') == 6 and comparison.get('previous_count') == 5
                    record(case, checks, t)
                for case in ('E4.partial', 'E4.skipped', 'E5.single', 'E5.changed_goals', 'E8'):
                    rows = partial_history_rows() if case.startswith('E4') else [history_row(day, n) for day, n in [(1,10),(3,12),(5,14),(7,16),(9,18),(12,20)]]
                    if case == 'E4.skipped': rows[-1]['results'][0].update(status='skipped', done_iter=0, elapsed_time=0)
                    if case == 'E5.single': rows = rows[-1:]
                    if case == 'E5.changed_goals':
                        for row in rows[:-1]: row['results'][0]['goal_iter'] = 10
                    if case == 'E8':
                        for row in rows: row['routine_id'] = 99
                        rows[-1]['results'][0]['done_iter'] = 17
                    reader = history_reader(rows)
                    if case == 'E8':
                        reader.getRoutineList.return_value = json.dumps({'routines': {'99': {'name': 'Second test programme'}}, 'exercises': {'228': {'name': 'Seated march'}}})
                    mirror.session_history_reader.return_value = reader
                    t = ask(case, REVIEW)
                    data = t['metadata'].get('exercise_session', {})
                    checks = {'no_action': no_actions(t), 'complete': complete(t), 'latest_retained': data.get('latest', {}).get('recorded_at', '').startswith('2026-10-12')}
                    if case == 'E4.skipped': checks['no_invented_performance'] = data.get('latest', {}).get('metrics') == {} and data.get('comparison') == {}
                    if case.startswith('E5'): checks['no_matching_comparison'] = not data.get('comparison', {}).get('228:done_iter', {}).get('previous_count')
                    if case == 'E8': checks['second_routine'] = has(t, 'Second test programme') and '17' in t['answer']
                    record(case, checks, t)
        except Exception as error:
            report.append({'id': group + '.error', 'passed': False, 'error': redact(f'{type(error).__name__}: {error}')})
            write_json(output / 'results.json', report)
            raise
        finally:
            for worker in workers: worker.close()
        return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=('memory', 'health', 'health_followup', 'health_medication', 'health_urgent', 'health_biomarker', 'fhir', 'exercise', 'wording', 'onboarding'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--pause', type=float, default=10, help='Seconds between test turns to respect deployment quota.')
    args = parser.parse_args()
    if args.pause < 0: parser.error('--pause must be nonnegative')
    rows = run(args.group, args.output, pause=args.pause)
    raise SystemExit(0 if rows and all(row['passed'] for row in rows) else 1)
