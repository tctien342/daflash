#!/usr/bin/env python3
"""Classify CPU trial quiescence evidence offline (DEV-02, BEN-01/02/03).

    python3 -B tools/cpu_trial_quiescence.py check policy.json snapshot.json
    python3 -B tools/cpu_trial_quiescence.py replay-services policy.json pre-nonmemory.json
    python3 -B -m unittest discover -s tools -p test_cpu_trial_quiescence.py -v

No probing, authorization, reservation, retries or fallback. Exit 0 means a
complete snapshot was quiescent, 1 means blocked (including unknown evidence),
and 2 means historical service replay only. All modes emit JSON and explicitly
set authorizes_trial=false. The test module has a complete synthetic example.

Before requesting any new lease, prepare an independent owner-reviewed policy
and a read-only collector capable of producing ALL fields below. Pin the policy,
collector, classifier and scope in a new manifest; never derive a policy from
whatever the collector just found. Keep raw probe results and their exit status.
Only the owner may allow a future attempt. Verify freshness on the origin and
repeat the live checks in the same foreground lease before sensitive actions.
This tool cannot prove provenance, trust the collector for you, or decide RAM,
cgroup, model/mount, exclusivity, or eval admission. Those gates are unchanged.

JSON v1 policy: schema=1, host, max_window_ms (1..30000), units (exact
unit-name -> serving | historical | passive_mount | trigger), processes
(exact reviewed identity label -> {exe, argv0, argv_sha256}), listeners
(exact allowed non-serving endpoint -> process identity label), queues
(list of expected authoritative counter names), gpu_uuids (exact physical
GPU UUID set). TCP/UDP endpoint syntax is e.g. tcp:127.0.0.1:22 or tcp:[::]:22;
Unix sockets use unix:/path or unix:@name. No TCP/UDP listener on 8100 may
be allowed. Do not allow inference executables or wrappers as infrastructure.

JSON v1 snapshot: schema=1, context={host, boot_id, pid_ns, net_ns, sample_id},
start_ms/end_ms (monotonic on origin), and five probe objects. Each probe has
context (same fields/values, verified by the collector at collection),
start_ms/end_ms (inside the snapshot interval), complete=true, errors=[],
and data. Truncation, permission errors, unavailable sensors, changed identity
or unresolved enumeration races must not be recorded as empty success.
Collect the following BEFORE a future lease is proposed; inside the lease gather
it again, not by replaying the pre-lease snapshot:

* services.data={units, jobs}. Cross-check installed, loaded/transient and
  activation-related units in the trial scope; retain unknown related units and
  pending jobs, including timers, sockets and other activation paths. Each unit
  row is {load_state, active_state, sub_state, main_pid, control_pid} with actual
  numeric PIDs (kernel/systemd zero for none, not unknown). Mount rows use zero
  main_pid because they have no service MainPID property. jobs lists scoped
  unit names with pending/running jobs. No inference from missing unit rows.
* processes.data is a complete userspace PID inventory in the target namespace,
  including PID 1. Rows: {pid, start_ticks, exe, argv0, argv_sha256, model_access,
  competing_workload}. Resolve /proc/PID/exe, read a nonempty command and hash
  its raw NUL-delimited bytes without persisting arguments. Do not substitute
  comm or a basename. Check PID/start/identity around the reads and examine
  mapped/open model objects and independent signs of competing jobs. Collector
  and lease wrappers need exact scoped identities, not name exceptions. If a
  GPU PID is not guest-visible, it is still activity, never an empty list.
* listeners.data lists {endpoint, owners:[{pid, start_ticks}, ...]} with
  complete TCP (v4/v6), UDP and Unix listening/bound coverage in the namespace;
  resolve owners, including reuse-port peers/socket activation. Keep unknown
  listeners in the evidence; never substitute a filter on executable names.
* queues.data maps all expected names to {queued, inflight} nonnegative integer
  counter pairs from authoritative read-only observations, including external
  or durable schedulers. No request may be enqueued to measure these. A stopped
  daemon or unreachable endpoint does not stand in for queue coverage.
* gpu.data contains one row per expected physical UUID, with {uuid,
  activity_percent:{gpu, memory, encoder, decoder}, compute_pids, graphics_pids}
  and optional framebuffer_mib. Use successful per-device driver activity
  queries and actual, complete compute AND graphics context enumeration (e.g.
  NVML with correct scope/permissions). Retain raw status; a compute-only query,
  unsupported engine readings, absent device or driver error is insufficient.
  Driver allocation alone does not affect the decision.

Historical replay only reads services.units and services.jobs in the older
receipt shape. It does not retroactively admit that trial or infer completeness
for process, listener, queue, GPU, service-discovery, or resource collection.
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import math
from pathlib import Path, PurePosixPath
import re


GROUPS = ('services', 'processes', 'listeners', 'queues', 'gpu')
CONTEXT = ('host', 'boot_id', 'pid_ns', 'net_ns', 'sample_id')
UUID = r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}'
UNIT = r'[^\s/]+\.[a-z]+'
ENGINES = ('gpu', 'memory', 'encoder', 'decoder')
KNOWN_SERVING = frozenset({'basalt-experiment.service', 'strata.service'})
EMPTY_COMMANDS = {hashlib.sha256(x).hexdigest() for x in (b'', b'\0')}


class EvidenceError(ValueError):
    """The policy or an observation is missing, invalid or inconsistent."""


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def fields(value, required, where, optional=()):
    required = set(required)
    require(isinstance(value, dict) and required <= value.keys() <= required | set(optional),
            f'{where}: missing or unexpected fields')
    return value


def rows(value, where):
    require(isinstance(value, list), f'{where}: expected list')
    return value


def mapping(value, where):
    require(isinstance(value, dict), f'{where}: expected object')
    return value


def text(value, where, pattern=None):
    require(isinstance(value, str) and bool(value.strip())
            and value == value.strip() and all(ord(c) >= 32 and ord(c) != 127 for c in value)
            and (pattern is None or re.fullmatch(pattern, value) is not None),
            f'{where}: invalid text')
    return value


def integer(value, where, minimum=0):
    require(type(value) is int and value >= minimum, f'{where}: invalid integer')
    return value


def unique_strings(value, where, pattern=None):
    entries = [text(v, where, pattern) for v in rows(value, where)]
    require(len(set(entries)) == len(entries), f'{where}: duplicate entry')
    return set(entries)


def endpoint(value):
    raw = text(value, 'listener endpoint')
    transport, sep, addr = raw.partition(':')
    require(sep and transport in ('tcp', 'udp', 'unix'), 'invalid listener transport')
    if transport == 'unix':
        require(len(addr) > 1 and addr.startswith(('/', '@')), 'invalid Unix endpoint')
        return raw, None
    host, sep, port_text = addr.rpartition(':')
    require(sep and re.fullmatch(r'[1-9][0-9]{0,4}', port_text) is not None,
            'invalid listener port')
    port = int(port_text)
    require(port <= 65535, 'invalid listener port')
    try:
        ip = ipaddress.ip_address(host[1:-1] if host.startswith('[') and host.endswith(']') else host)
    except ValueError as error:
        raise EvidenceError('invalid listener address') from error
    canonical = f'[{ip}]' if ip.version == 6 else str(ip)
    require(host == canonical, 'listener address is not canonical')
    return raw, port


def process_identity(row):
    exe = text(row['exe'], 'process executable')
    path = PurePosixPath(exe)
    require(path.is_absolute() and exe.startswith('/') and not exe.startswith('//')
            and str(path) == exe and '..' not in path.parts and len(path.parts) > 1
            and not exe.endswith(' (deleted)'), 'unresolved process executable')
    argv0 = text(row['argv0'], 'process argv0')
    digest = text(row['argv_sha256'], 'process argv digest', r'[0-9a-f]{64}')
    require(digest not in EMPTY_COMMANDS, 'empty process command')
    return exe, argv0, digest


def validate_policy(p):
    fields(p, ('schema', 'host', 'max_window_ms', 'units', 'processes', 'listeners', 'queues', 'gpu_uuids'), 'policy')
    require(integer(p['schema'], 'policy.schema') == 1, 'unsupported policy schema')
    text(p['host'], 'policy host')
    require(integer(p['max_window_ms'], 'sample window', 1) <= 30_000, 'sample window exceeds 30000 ms')
    units = mapping(p['units'], 'policy units')
    for name, role in units.items():
        suffix = text(name, 'policy unit', UNIT).rsplit('.', 1)[1]
        require(name not in KNOWN_SERVING or role == 'serving',
                f'policy cannot reclassify serving unit {name}')
        require((role in ('serving', 'historical') and suffix == 'service')
                or (role == 'passive_mount' and suffix == 'mount')
                or (role == 'trigger' and suffix in ('timer', 'socket', 'path', 'automount')),
                f'policy: incompatible unit role for {name}')
    require(KNOWN_SERVING <= units.keys(), 'policy: missing required serving unit')
    identities = {}
    for label, row in mapping(p['processes'], 'policy process identities').items():
        text(label, 'process identity label')
        ident = process_identity(fields(row, ('exe', 'argv0', 'argv_sha256'), 'policy process identity'))
        require(ident not in identities, 'policy: ambiguous duplicate process identity')
        identities[ident] = label
    for key, owner in mapping(p['listeners'], 'policy listeners').items():
        _, port = endpoint(key)
        require(port != 8100, 'policy cannot allow port 8100')
        require(text(owner, 'listener owner') in p['processes'], 'policy listener owner is not pinned')
    require(unique_strings(p['queues'], 'expected queues'), 'policy: no queue scope')
    require(unique_strings(p['gpu_uuids'], 'expected GPU UUIDs', 'GPU-' + UUID), 'policy: no expected GPUs')
    return identities


def check_services(data, policy, report):
    fields(data, ('units', 'jobs'), 'service observations')
    units = mapping(data['units'], 'observed units')
    for name in sorted(policy.keys() - units.keys()):
        report('unknown', f'missing unit {name}')
    for name in rows(data['jobs'], 'service jobs'):
        report('activity', f'pending unit job: {text(name, "job unit", UNIT)}')
    for name, item in sorted(units.items()):
        text(name, 'observed unit', UNIT)
        role = policy.get(name)
        if role is None:
            report('unknown', f'unreviewed unit {name}')
            continue
        fields(item, ('load_state', 'active_state', 'sub_state', 'main_pid', 'control_pid'), f'unit {name}')
        load, active, sub = (text(item[k], f'unit {name} {k}') for k in ('load_state', 'active_state', 'sub_state'))
        main, control = (integer(item[k], f'unit {name} {k}') for k in ('main_pid', 'control_pid'))
        if main or control:
            report('activity', f'{name} has MainPID={main}, ControlPID={control}')
        elif load != 'loaded':
            report('unknown', f'unit {name} load state {load}')
        elif (active, sub) == ('inactive', 'dead'):
            continue
        elif role == 'historical' and (active, sub) == ('failed', 'failed'):
            continue  # Exactly named historical unit, no PIDs; jobs are checked above.
        elif role == 'passive_mount' and (active, sub) == ('active', 'mounted'):
            continue
        else:
            kind = 'activity' if active in ('active', 'activating', 'deactivating', 'reloading') else 'unknown'
            report(kind, f'{role} unit {name} in {active}/{sub}')


def check_processes(data, allowed, report):
    observed = {}
    for row in rows(data, 'process inventory'):
        fields(row, ('pid', 'start_ticks', 'exe', 'argv0', 'argv_sha256', 'model_access', 'competing_workload'),
               'process record')
        pid = integer(row['pid'], 'process pid', 1)
        generation = integer(row['start_ticks'], f'PID {pid} start ticks', 1)
        require(pid not in observed, f'duplicate PID {pid}')
        label = allowed.get(process_identity(row))
        observed[pid] = (generation, label)
        for key in ('model_access', 'competing_workload'):
            require(type(row[key]) is bool, f'PID {pid}: unverified {key}')
            if row[key]:
                report('activity', f'PID {pid}: {key}')
        if label is None:
            report('unknown', f'PID {pid}: executable/command identity not reviewed')
    require(1 in observed, 'incomplete process inventory: PID 1 missing')
    return observed


def check_listeners(data, allowed, observed, report):
    for row in rows(data, 'listeners'):
        fields(row, ('endpoint', 'owners'), 'listener record')
        addr, port = endpoint(row['endpoint'])
        expected = allowed.get(addr)
        if port == 8100 or expected is None:
            report('activity', f'non-allowlisted listener {addr}')
        owners = rows(row['owners'], 'listener owners')
        require(owners, f'listener {addr}: unresolved owner')
        for owner in owners:
            fields(owner, ('pid', 'start_ticks'), 'listener owner')
            pid = integer(owner['pid'], 'listener PID', 1)
            start = integer(owner['start_ticks'], 'listener owner start ticks', 1)
            require(pid in observed and observed[pid][0] == start and observed[pid][1] is not None,
                    f'listener {addr}: unresolved PID {pid} or generation mismatch')
            if expected is not None and observed[pid][1] != expected:
                report('activity', f'listener {addr}: unexpected owner PID {pid}')


def check_queues(data, expected, report):
    queues = mapping(data, 'queue observations')
    require(queues.keys() == set(expected), 'queue coverage differs from policy')
    for name, row in sorted(queues.items()):
        fields(row, ('queued', 'inflight'), f'queue {name}')
        for key in ('queued', 'inflight'):
            count = integer(row[key], f'queue {name} {key}')
            if count:
                report('activity', f'queue {name}: {key}={count}')


def check_gpu(data, expected, report):
    seen = set()
    for row in rows(data, 'GPU inventory'):
        fields(row, ('uuid', 'activity_percent', 'compute_pids', 'graphics_pids'), 'GPU record', ('framebuffer_mib',))
        uuid = text(row['uuid'], 'GPU UUID', 'GPU-' + UUID)
        require(uuid not in seen, f'duplicate GPU {uuid}')
        seen.add(uuid)
        levels = fields(row['activity_percent'], ENGINES, f'{uuid} activity')
        for engine, level in sorted(levels.items()):
            require(type(level) in (float, int) and 0 <= level <= 100,
                    f'{uuid} invalid {engine} utilization')
            if level:
                report('activity', f'{uuid} {engine} utilization={level}%')
        for key in ('compute_pids', 'graphics_pids'):
            pids = [integer(p, f'{uuid} {key} PID', 1) for p in rows(row[key], f'{uuid} {key}')]
            require(len(set(pids)) == len(pids), f'{uuid} duplicate PIDs in {key}')
            if pids:
                report('activity', f'{uuid} {key}={pids}')
        if 'framebuffer_mib' in row:
            integer(row['framebuffer_mib'], f'{uuid} framebuffer MiB')  # Never an idle threshold.
    require(seen == set(expected), 'GPU UUID coverage differs from policy')


def context(value):
    fields(value, CONTEXT, 'sample context')
    text(value['host'], 'sample host')
    text(value['boot_id'], 'sample boot ID', UUID)
    text(value['pid_ns'], 'sample PID namespace', r'pid:\[[1-9][0-9]*\]')
    text(value['net_ns'], 'sample net namespace', r'net:\[[1-9][0-9]*\]')
    text(value['sample_id'], 'collector sample ID', r'[0-9a-f]{32}')
    return value


def window(value):
    start, end = (integer(value[k], k) for k in ('start_ms', 'end_ms'))
    require(start <= end, 'reversed collection interval')
    return start, end


def probe(snapshot, group, outer, begin, end):
    s = fields(snapshot.get(group), ('context', 'start_ms', 'end_ms', 'complete', 'errors', 'data'), group)
    require(context(s['context']) == outer, 'collection identity differs from snapshot')
    start, finish = window(s)
    require(begin <= start <= finish <= end, 'probe outside snapshot interval')
    require(s['complete'] is True and s['errors'] == [], 'probe incomplete or collector/driver error')
    return s['data']


def result(status, findings, **extra):
    return {'status': status, 'authorizes_trial': False, 'findings': findings, **extra}


def classify(snapshot, policy):
    """Return quiescent_snapshot or blocked for one independently scoped snapshot."""
    findings = []

    def report(domain, kind, detail):
        findings.append({'domain': domain, 'kind': kind, 'detail': detail})

    try:
        allowed = validate_policy(policy)
        fields(snapshot, ('schema', 'context', 'start_ms', 'end_ms'), 'snapshot', GROUPS)
        require(integer(snapshot['schema'], 'snapshot schema') == 1, 'unsupported snapshot schema')
        outer = context(snapshot['context'])
        require(outer['host'] == policy['host'], 'sample host differs from policy')
        begin, end = window(snapshot)
        require(end - begin <= policy['max_window_ms'], 'snapshot window exceeds policy')
    except EvidenceError as error:
        report('input', 'unknown', str(error))
        return result('blocked', findings)

    observed = {}
    for group in GROUPS:
        def note(kind, detail):
            report(group, kind, detail)

        try:
            data = probe(snapshot, group, outer, begin, end)
            if group == 'services':
                check_services(data, policy['units'], note)
            elif group == 'processes':
                observed = check_processes(data, allowed, note)
            elif group == 'listeners':
                check_listeners(data, policy['listeners'], observed, note)
            elif group == 'queues':
                check_queues(data, policy['queues'], note)
            elif group == 'gpu':
                check_gpu(data, policy['gpu_uuids'], note)
        except EvidenceError as error:
            note('unknown', str(error))
    return result('blocked' if findings else 'quiescent_snapshot', findings)


def replay_services(receipt, policy):
    """Describe the old service rows, without producing a snapshot verdict."""
    findings = []

    def note(kind, detail):
        findings.append({'domain': 'services', 'kind': kind, 'detail': detail})

    try:
        validate_policy(policy)
        raw = mapping(mapping(receipt, 'receipt').get('services'), 'receipt services')
        converted = {}
        for name, row in mapping(raw.get('units'), 'historical units').items():
            row = mapping(row, 'historical unit row')
            mount = policy['units'].get(name) == 'passive_mount'
            converted[name] = {
                'load_state': row.get('LoadState'), 'active_state': row.get('ActiveState'),
                'sub_state': row.get('SubState'),
                'main_pid': int(text(row.get('MainPID', '0' if mount else None), 'old MainPID', r'[0-9]{1,10}')),
                'control_pid': int(text(row.get('ControlPID'), 'old ControlPID', r'[0-9]{1,10}')),
            }
        # Historical jobs were rendered as strings by systemctl; any row blocks.
        jobs = rows(raw.get('jobs'), 'historical jobs')
        if jobs:
            note('activity', 'historical receipt lists pending jobs')
        check_services({'units': converted, 'jobs': []}, policy['units'], note)
    except EvidenceError as error:
        note('unknown', str(error))
    return result('service_replay_only', findings,
                  observed_service_rows='blocked_or_unknown' if findings else 'consistent_with_no_serving',
                  full_snapshot_evaluated=False)


def read_json(path):
    def unique(pairs):
        out = {}
        for key, value in pairs:
            require(key not in out, 'duplicate JSON key')
            out[key] = value
        return out

    def invalid_constant(_):
        raise EvidenceError('nonfinite JSON constant')

    def finite_float(token):
        value = float(token)
        significand = re.split('[eE]', token, maxsplit=1)[0]
        require(math.isfinite(value) and (value != 0 or not re.search('[1-9]', significand)),
                'JSON float outside representable range')
        return value

    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique,
                      parse_constant=invalid_constant, parse_float=finite_float)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=('check', 'replay-services'))
    parser.add_argument('policy', type=Path)
    parser.add_argument('evidence', type=Path)
    args = parser.parse_args(argv)
    try:
        policy, evidence = read_json(args.policy), read_json(args.evidence)
        report = (classify if args.mode == 'check' else replay_services)(evidence, policy)
    except (OSError, ValueError, RecursionError) as error:
        report = result('blocked', [{'domain': 'input', 'kind': 'unknown', 'detail': str(error)}])
    print(json.dumps(report, allow_nan=False, indent=2))
    return {'quiescent_snapshot': 0, 'blocked': 1, 'service_replay_only': 2}[report['status']]


if __name__ == '__main__':
    raise SystemExit(main())
