"""Synthetic snapshots plus the service rows from the aborted prepared G1 trial."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from cpu_trial_quiescence import GROUPS, classify, replay_services


GPU0 = 'GPU-00000000-0000-0000-0000-000000000001'
GPU1 = 'GPU-00000000-0000-0000-0000-000000000002'
HISTORICAL = (
    'basalt-adaptive-live-solo-20261124.service',
    'basalt-dq6-cache-check-20261124.service',
    'basalt-dq6-dispatch-retry-20261124.service',
    'basalt-dq6-final-qualification-20261124.service',
    'basalt-origin-solo-controller-20261124.service',
    'basalt-origin-solo-retry-controller-20261124.service',
)
MOUNTS = (
    r'srv-nvidiallm\x2dsource\x2dnfs-basalt\x2dcold\x2dstage\x2d20261124\x2d0ULMKg.mount',
    r'srv-nvidiallm\x2dsource\x2dnfs-basalt\x2dsolo\x2dpcie\x2dISPUSofJ.mount',
)
MAIN = 'basalt-experiment.service'
SERVING = (MAIN, 'strata.service')
ADMIN = 'tcp:127.0.0.1:22'


def old_unit(active, sub):
    return dict(LoadState='loaded', ActiveState=active, SubState=sub, MainPID='0', ControlPID='0')


def old_receipt():
    # Exact service/job facts from the aborted receipt; omitted unrelated data.
    # Empty compute_apps and reported framebuffer do not cover graphics, queues,
    # per-device activity, or process and listener completeness.
    return {'services': {
        'units': {
            **{key: old_unit('inactive', 'dead') for key in SERVING},
            **{key: old_unit('failed', 'failed') for key in HISTORICAL},
            **{key: {k: v for k, v in old_unit('active', 'mounted').items() if k != 'MainPID'}
               for key in MOUNTS},
        },
        'jobs': [], 'listeners': {}, 'model_users': [], 'serving_sockets': [],
        'compute_apps': '', 'gpu_index_util_mem_MiB': [['0', '0', '10'], ['1', '0', '2']],
    }}


def identity(exe, *words):
    argv = b'\0'.join(word.encode() for word in words) + b'\0'
    return dict(exe=exe, argv0=words[0], argv_sha256=hashlib.sha256(argv).hexdigest())


def policy():
    return {
        'schema': 1, 'host': 'nvidia-playground', 'max_window_ms': 2000,
        'units': {**dict.fromkeys(SERVING, 'serving'), **dict.fromkeys(HISTORICAL, 'historical'),
                  **dict.fromkeys(MOUNTS, 'passive_mount')},
        'processes': {'init': identity('/usr/lib/systemd/systemd', '/sbin/init'),
                      'ssh': identity('/usr/sbin/sshd', '/usr/sbin/sshd', '-D')},
        'listeners': {ADMIN: 'ssh'}, 'queues': ['basalt-ingress', 'durable-dispatch'],
        'gpu_uuids': [GPU0, GPU1],
    }


def new_unit(load, active, sub):
    return dict(load_state=load, active_state=active, sub_state=sub, main_pid=0, control_pid=0)


def snapshot(p):
    # Positive fixture, NOT a conversion or extension of an actual trial receipt.
    context = dict(host=p['host'], boot_id='b' * 8 + '-bbbb-bbbb-bbbb-' + 'b' * 12,
                   pid_ns='pid:[12]', net_ns='net:[13]', sample_id='a' * 32)

    def probe(data):
        return dict(context=dict(context), start_ms=120, end_ms=330, complete=True, errors=[], data=data)

    def process(pid, start_ticks, label):
        return dict(pid=pid, start_ticks=start_ticks, **p['processes'][label],
                    model_access=False, competing_workload=False)

    def gpu(uuid, mb):
        return dict(uuid=uuid, activity_percent=dict(gpu=0, memory=0, encoder=0, decoder=0),
                    compute_pids=[], graphics_pids=[], framebuffer_mib=mb)

    units = {**{key: new_unit('loaded', 'inactive', 'dead') for key in SERVING},
             **{key: new_unit('loaded', 'failed', 'failed') for key in HISTORICAL},
             **{key: new_unit('loaded', 'active', 'mounted') for key in MOUNTS}}
    return dict(schema=1, context=context, start_ms=100, end_ms=400,
                services=probe(dict(units=units, jobs=[])),
                processes=probe([process(1, 13, 'init'), process(2, 42, 'ssh')]),
                listeners=probe([dict(endpoint=ADMIN, owners=[dict(pid=2, start_ticks=42)])]),
                queues=probe({key: dict(queued=0, inflight=0) for key in p['queues']}),
                gpu=probe([gpu(GPU0, 10), gpu(GPU1, 2)]))


class QuiescenceTests(unittest.TestCase):
    def setUp(self):
        self.p = policy()
        self.s = snapshot(self.p)

    def blocked(self, domain, kind=None, detail=None, snap=None):
        result = classify(self.s if snap is None else snap, self.p)
        self.assertEqual(result['status'], 'blocked', result)
        self.assertIs(result['authorizes_trial'], False)
        self.assertTrue(any(f['domain'] == domain and (kind is None or f['kind'] == kind)
                            and (detail is None or detail in f['detail']) for f in result['findings']), result)

    def test_historical_service_replay_is_not_full_verdict(self):
        receipt = old_receipt()
        r = replay_services(receipt, self.p)
        self.assertEqual(r['status'], 'service_replay_only')
        self.assertEqual(r['observed_service_rows'], 'consistent_with_no_serving')
        self.assertFalse(r['full_snapshot_evaluated'])
        self.assertFalse(r['authorizes_trial'])
        self.blocked('input', 'unknown', snap=receipt)
        receipt['services']['units'][MAIN].update(old_unit('failed', 'failed'))
        r = replay_services(receipt, self.p)
        self.assertEqual(r['observed_service_rows'], 'blocked_or_unknown')
        self.assertEqual(r['findings'][0]['kind'], 'unknown')

    def test_complete_snapshot_with_driver_framebuffer_is_quiescent(self):
        # Numeric framebuffers are diagnostic only; no numeric idle cutoff.
        for reserved in (10, 1024, 12_288, None):
            with self.subTest(reserved=reserved):
                gpu = self.s['gpu']['data'][0]
                if reserved is None:
                    del gpu['framebuffer_mib']
                else:
                    gpu['framebuffer_mib'] = reserved
                self.assertEqual(classify(self.s, self.p), dict(status='quiescent_snapshot',
                                                               authorizes_trial=False, findings=[]))

    def test_active_service_no_pid_still_blocks(self):
        self.s['services']['data']['units'][MAIN] = new_unit('loaded', 'active', 'exited')
        self.blocked('services', 'activity', MAIN)

    def test_main_failed_or_unloaded_is_unknown(self):
        for load, active, sub in (('loaded', 'failed', 'failed'), ('not-found', 'inactive', 'dead')):
            with self.subTest(load=load, active=active):
                self.s['services']['data']['units'][MAIN] = new_unit(load, active, sub)
                self.blocked('services', 'unknown', MAIN)
        self.p['units'][MAIN] = 'historical'
        self.blocked('input', 'unknown', 'cannot reclassify serving unit')

    def test_missing_known_serving_unit_from_both_policy_and_inventory_blocks(self):
        del self.p['units']['strata.service']
        del self.s['services']['data']['units']['strata.service']
        self.blocked('input', 'unknown', 'missing required serving unit')

    def test_historical_live_pid_or_pending_job_blocks(self):
        d = self.s['services']['data']
        name = HISTORICAL[0]
        for pid_field in ('main_pid', 'control_pid'):
            with self.subTest(pid_field=pid_field):
                d['units'][name][pid_field] = 938
                self.blocked('services', 'activity', name)
                d['units'][name][pid_field] = 0
        d['jobs'].append(name)
        self.blocked('services', 'activity', 'pending unit job')

    def test_unreviewed_and_activating_units_fail_closed(self):
        units = self.s['services']['data']['units']
        for name in ('extra.service', 'extra.socket', 'extra.timer', 'other.mount'):
            with self.subTest(name=name):
                units[name] = new_unit('loaded', 'inactive', 'dead')
                self.blocked('services', 'unknown', name)
                del units[name]
        self.p['units']['extra.timer'] = 'trigger'
        units['extra.timer'] = new_unit('loaded', 'activating', 'start')
        self.blocked('services', 'activity', 'extra.timer')
        units['extra.timer'] = new_unit('loaded', 'active', 'waiting')
        self.blocked('services', 'activity', 'extra.timer')
        units['extra.timer'] = new_unit('loaded', 'inactive', 'dead')
        self.assertEqual(classify(self.s, self.p)['status'], 'quiescent_snapshot')
        units[MOUNTS[0]] = new_unit('loaded', 'activating', 'mounting')
        self.blocked('services', 'activity', MOUNTS[0])

    def test_service_coverage_missing_pid_is_unknown(self):
        units = self.s['services']['data']['units']
        del units[MAIN]['main_pid']
        self.blocked('services', 'unknown', MAIN)
        del units[MAIN]
        self.blocked('services', 'unknown', 'missing unit')

    def test_process_identity_is_exact_not_basename_or_shell_substring(self):
        proc = self.s['processes']['data'][1]
        proc['exe'] = '/local/private-path'
        self.blocked('processes', 'unknown', 'PID 2')
        proc['exe'] = '/usr/sbin/sshd'
        proc.update(identity('/usr/sbin/sshd', '/usr/sbin/sshd', '-D', 'basalt'))
        self.blocked('processes', 'unknown', 'PID 2')
        self.p['processes']['ssh'] = identity('/usr/sbin/sshd', '/usr/sbin/sshd', '-D', '/scratch/basalt-not-a-server')
        proc.update(self.p['processes']['ssh'])
        self.assertEqual(classify(self.s, self.p)['status'], 'quiescent_snapshot')

    def test_traced_activity_from_even_a_known_process_blocks(self):
        for activity in ('model_access', 'competing_workload'):
            proc = self.s['processes']['data'][1]
            with self.subTest(activity=activity):
                proc[activity] = True
                self.blocked('processes', 'activity', activity)
                proc[activity] = False

    def test_unknown_pid_missing_command_and_empty_inventory(self):
        data = self.s['processes']['data']
        extra = dict(data[1], pid=200, **{'start_ticks': 2000})
        extra.update(identity('/opt/worker', '/opt/worker'))
        data.append(extra)
        self.blocked('processes', 'unknown', 'PID 200')
        del data[-1]
        for key in ('exe', 'argv0', 'argv_sha256'):
            with self.subTest(key=key):
                bad = copy.deepcopy(self.s)
                del bad['processes']['data'][1][key]
                self.blocked('processes', 'unknown', snap=bad)
        data[1]['argv0'] = ''
        self.blocked('processes', 'unknown', 'argv0')
        self.s['processes']['data'] = []
        self.blocked('processes', 'unknown', 'PID 1 missing')

    def test_listener_including_8100_and_unix(self):
        for addr in ('tcp:127.0.0.1:8100', 'tcp:[::]:8100', 'unix:@unknown', 'udp:0.0.0.0:533'):
            with self.subTest(addr=addr):
                self.s['listeners']['data'][0]['endpoint'] = addr
                self.blocked('listeners', 'activity', addr)
        self.p['listeners']['tcp:[::]:8100'] = 'ssh'
        self.blocked('input', 'unknown', 'cannot allow port 8100')

    def test_listener_owner_unknown_reused_or_different(self):
        item = self.s['listeners']['data'][0]
        for owners in ([], [dict(pid=999, start_ticks=42)], [dict(pid=2, start_ticks=43)]):
            with self.subTest(owners=owners):
                item['owners'] = owners
                self.blocked('listeners', 'unknown')
        item['owners'] = [dict(pid=1, start_ticks=13)]
        self.blocked('listeners', 'activity', 'unexpected owner')

    def test_queue_activity_and_missing_durable_queue(self):
        data = self.s['queues']['data']
        for key in ('queued', 'inflight'):
            with self.subTest(key=key):
                data['durable-dispatch'][key] = 1
                self.blocked('queues', 'activity', key)
                data['durable-dispatch'][key] = 0
        del data['durable-dispatch']
        self.blocked('queues', 'unknown', 'queue coverage')

    def test_gpu_partial_duplicate_or_wrong_inventory(self):
        for change in ('absent', 'duplicate', 'unexpected', 'missing graphics', 'missing compute', 'missing encoder'):
            with self.subTest(change=change):
                s = copy.deepcopy(self.s)
                gpus = s['gpu']['data']
                if change == 'absent':
                    gpus.pop()
                elif change == 'duplicate':
                    gpus[1]['uuid'] = GPU0
                elif change == 'unexpected':
                    gpus[1]['uuid'] = GPU1[:-1] + '0'
                elif change == 'missing encoder':
                    del gpus[0]['activity_percent']['encoder']
                else:
                    del gpus[0]['graphics_pids' if change == 'missing graphics' else 'compute_pids']
                self.blocked('gpu', 'unknown', snap=s)

    def test_gpu_nonfinite_malformed_or_driver_error(self):
        for value in (None, float('nan'), float('inf'), float('-inf'), True, '0', 'N/A', -1, 101):
            with self.subTest(value=value):
                s = copy.deepcopy(self.s)
                s['gpu']['data'][0]['activity_percent']['gpu'] = value
                self.blocked('gpu', 'unknown', 'invalid gpu utilization', snap=s)
        for value in ('', None, [0], ['108'], [True]):
            with self.subTest(value=value):
                self.s['gpu']['data'][0]['compute_pids'] = value
                self.blocked('gpu', 'unknown')
        self.s['gpu']['data'][0]['compute_pids'] = []
        self.s['gpu']['errors'] = ['NVML permission failure']
        self.blocked('gpu', 'unknown', 'driver error')

    def test_gpu_activity_compute_and_graphics_even_at_zero_utilization(self):
        gpu = self.s['gpu']['data'][0]
        gpu['compute_pids'] = [170_012]  # Not guest-visible; still observed driver context.
        self.blocked('gpu', 'activity', 'compute_pids=[170012]')
        gpu['compute_pids'] = []
        gpu['graphics_pids'] = [2]  # Known PID does not make an observed graphics context idle.
        self.blocked('gpu', 'activity', 'graphics_pids=[2]')
        gpu['graphics_pids'] = []
        for engine in gpu['activity_percent']:
            with self.subTest(engine=engine):
                gpu['activity_percent'][engine] = 0.01
                self.blocked('gpu', 'activity', engine + ' utilization')
                gpu['activity_percent'][engine] = 0

    def test_every_probe_requires_matching_identity_and_success(self):
        for domain in GROUPS:
            for change in ('absent', 'incomplete', 'errors', 'boot', 'net', 'window'):
                with self.subTest(domain=domain, change=change):
                    s = copy.deepcopy(self.s)
                    if change == 'absent':
                        del s[domain]
                    elif change == 'incomplete':
                        s[domain]['complete'] = 1
                    elif change == 'errors':
                        s[domain]['errors'] = ['truncated']
                    elif change == 'boot':
                        s[domain]['context']['boot_id'] = '11223344-aabb-ccdd-aabb-aabbccddee99'
                    elif change == 'net':
                        s[domain]['context']['net_ns'] = 'net:[14]'
                    else:
                        s[domain]['end_ms'] = 520
                    self.blocked(domain, 'unknown', snap=s)
        self.s['end_ms'] = 30_000
        self.blocked('input', 'unknown', 'window exceeds policy')

    def test_cli_distinguishes_exit_codes_and_rejects_duplicate_and_nonfinite_json(self):
        with tempfile.TemporaryDirectory() as root:
            policy_path, evidence = Path(root) / 'policy.json', Path(root) / 'evidence.json'
            policy_path.write_text(json.dumps(self.p), encoding='utf-8')

            def invoke(mode, data, rc, status):
                evidence.write_text(data, encoding='utf-8')
                cmd = [sys.executable, '-B', str(Path(__file__).with_name('cpu_trial_quiescence.py')),
                       mode, str(policy_path), str(evidence)]
                r = subprocess.run(cmd, text=True, capture_output=True, timeout=5)
                self.assertEqual(r.returncode, rc, r.stderr)
                self.assertEqual(r.stderr, '')
                out = json.loads(r.stdout)
                self.assertEqual(out['status'], status)
                self.assertIs(out['authorizes_trial'], False)

            invoke('check', json.dumps(self.s), 0, 'quiescent_snapshot')
            invoke('replay-services', json.dumps(old_receipt()), 2, 'service_replay_only')
            invoke('check', json.dumps(old_receipt()), 1, 'blocked')
            invoke('check', '{"schema": 1, "schema": 1}', 1, 'blocked')
            self.s['gpu']['data'][0]['activity_percent']['gpu'] = float('nan')
            raw = json.dumps(self.s)
            invoke('check', raw, 1, 'blocked')
            invoke('check', raw.replace('NaN', '1e999'), 1, 'blocked')
            invoke('check', raw.replace('NaN', '1e-999'), 1, 'blocked')
            invoke('check', raw.replace('NaN', '0.0'), 0, 'quiescent_snapshot')


if __name__ == '__main__':
    unittest.main()
