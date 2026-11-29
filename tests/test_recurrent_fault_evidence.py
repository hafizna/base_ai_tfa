import numpy as np

from core.analog_trace import trace_payload
from core.event_analysis import build_event_window
from core.status_signals import is_protection_operate
from webapp.api.ml_predict import extract_ml_features
from tests.test_single_record_context import full_reclose_refault_payload


def test_deep_voltage_collapse_with_current_is_not_an_open_pole():
    payload = full_reclose_refault_payload()
    for channel in payload['analog_channels']:
        if channel['name'] == 'VB':
            time = np.array(payload['time'])
            samples = np.array(channel['samples'])
            samples[(time >= .5) & (time < .57)] *= .1
            channel['samples'] = samples.tolist()
    trace = trace_payload(payload)
    assert trace.summary['disturbances'][0]['kind'] == 'fault'
    assert 'B' in trace.summary['disturbances'][0]['sagged_phases']


def test_recurrence_before_reclose_is_kept_as_a_separate_episode():
    payload = full_reclose_refault_payload()
    time = np.array(payload['time'])
    second = (time >= 1.2) & (time < 1.27)
    # B remains in dead time, while another energized phase develops a fault.
    for channel in payload['analog_channels']:
        values = np.array(channel['samples'])
        if channel['name'] == 'IC':
            values[second] *= 40
        elif channel['name'] == 'VC':
            values[second] *= .25
        channel['samples'] = values.tolist()
    payload['status_channels'].append({'name': 'Trip Output C',
        'samples': ((time >= 1.21) & (time < 1.28)).astype(int).tolist()})
    window = build_event_window(payload)
    assert len(window.fault_episodes) == 3
    assert window.fault_episodes[1]['after_reclose'] is False
    assert window.fault_episodes[1]['trip_correlated'] is True
    assert window.fault_episodes[2]['after_reclose'] is True
    assert window.sequence['restoration_outcome'] == 'failed'


def test_normal_voltage_recovery_does_not_require_immediate_load_current():
    payload = full_reclose_refault_payload()
    payload["ar_reclaim_time_ms"] = 500
    time = np.array(payload['time'])
    for channel in payload['analog_channels']:
        phase = channel['phase']
        angle = {'A': 0, 'B': -2*np.pi/3, 'C': 2*np.pi/3}[phase]
        values = np.array(channel['samples'])
        after = time >= 1.6
        if channel['measurement'] == 'voltage':
            values[after] = 120000*np.sin(2*np.pi*50*time[after]+angle)
        else:
            values[after] = 0
            live = time >= 2.5
            values[live] = 200*np.sin(2*np.pi*50*time[live]+angle)
        channel['samples'] = values.tolist()
    for channel in payload['status_channels']:
        values = np.array(channel['samples'])
        if channel['name'] == 'CB Aux B (52-A)':
            values[time >= 1.6] = 1
        elif channel['name'] in {'Any Trip', 'Any Pole Dead', 'SOTF/TOR Trip'}:
            values[time >= 1.6] = 0
        channel['samples'] = values.tolist()
    window = build_event_window(payload)
    assert window.sequence['restoration_outcome'] == 'successful'
    recovery = window.sequence['electrical_recovery']
    assert 1590 < recovery['voltage_recovered_ms']['B'] < 1650
    assert 2470 < recovery['load_current_return_ms']['B'] < 2530
    assert recovery['current_absence_is_breaker_open'] is False
    features = extract_ml_features(payload, event_window=window)
    assert features['reclose_successful'] is True


def test_enabling_a_trip_function_is_not_protection_operation():
    assert not is_protection_operate('SOTF Trip Enable')
    assert not is_protection_operate('1P Trip Init')
    assert is_protection_operate('SOTF/TOR Trip')
    assert is_protection_operate('CB1.TrpC')


def test_sotf_inside_measured_episode_does_not_create_an_extra_episode():
    from core.record_sequence import record_sequence
    payload = full_reclose_refault_payload()
    window = build_event_window(payload)
    assert len(window.fault_episodes) == 2
    window.fault_episodes[-1]['after_reclose'] = False
    window.fault_episodes[-1]['inception_time_ms'] = 1550
    sequence = record_sequence(payload, window)
    assert sequence['sotf_after_reclose'] is True
    assert sequence['episode_count'] == 2
    assert sequence['restoration_outcome'] == 'failed'


def test_later_fault_and_final_trip_do_not_change_first_episode_channel():
    payload = full_reclose_refault_payload()
    first = extract_ml_features(payload)
    time = np.array(payload['time'])
    for channel in payload['analog_channels']:
        if channel['name'] == 'IC':
            samples = np.array(channel['samples'])
            samples[time >= 2] = 1e8*np.sin(2*np.pi*50*time[time >= 2])
            channel['samples'] = samples.tolist()
    for phase in 'AC':
        payload['status_channels'].append({'name': 'Trip Output ' + phase,
            'samples': ((time >= 1.61) & (time < 1.69)).astype(int).tolist()})
    after = extract_ml_features(payload)
    assert first['primary_current_phase'] == after['primary_current_phase'] == 'B'
    assert after['peak_fault_current_a'] == first['peak_fault_current_a']
    assert after['trip_type'] == first['trip_type'] == 'single_pole'
    assert after['digital_trip_phases'] == ['B']


def test_new_fault_before_close_survives_a_partial_dead_time_capture():
    from models.context_capture_comparison import partition
    payload = full_reclose_refault_payload()
    time = np.array(payload['time'])
    second = (time >= 1.2) & (time < 1.27)
    for channel in payload['analog_channels']:
        values = np.array(channel['samples'])
        if channel['name'] == 'IC':
            values[second] *= 40
        elif channel['name'] == 'VC':
            values[second] *= .25
        channel['samples'] = values.tolist()
    payload['status_channels'].append({'name': 'Trip Output C',
        'samples': ((time >= 1.21) & (time < 1.28)).astype(int).tolist()})
    # Includes a healthy reference on C and its new fault, despite B starting open.
    piece = partition(payload, [.9, 1.64])[1]
    window = build_event_window(piece)
    assert window.method == 'dead_time_recording'
    assert window.fault_episodes
    assert window.fault_episodes[0]['partial_dead_time_capture']
    assert window.fault_episodes[0]['inception_time_ms'] > 200


def test_record_analysis_reuses_trace_without_serializing_private_cache(monkeypatch):
    from core import analog_trace
    from webapp.api import record_analysis
    original = analog_trace.trace_payload
    calls = []
    def tracked(payload):
        calls.append(1)
        return original(payload)
    monkeypatch.setattr(analog_trace, 'trace_payload', tracked)
    monkeypatch.setattr(record_analysis, 'trace_payload', tracked)
    analysis = record_analysis.build_record_analysis('cache', full_reclose_refault_payload())
    assert len(calls) == 1
    assert '_analog_trace' not in analysis.event_window.to_dict()
