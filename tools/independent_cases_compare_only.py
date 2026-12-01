"""Independent review probes for the compare_only entry point; synthetic only.

Every fixture is fabricated: no execution, model, service, hardware, ledger or
benchmark evidence. Each case is run twice, with and without a qualification
artifact, so the label path is visible separately from the comparison path.
Run from the directory that holds the checker under test.
"""

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import compare_only as c

ROOT = Path(__file__).resolve().parent
CASES = ROOT / 'cases'
QUALIFIED = ("target_g1", "overlap_g2", "policy_invariants", "independent_oracle")
SELECTION_KEYS = {"decision", "select", "selected", "winner", "default", "recommendation", "best",
                  "preferred", "profile", "ranking"}
CANON = dict(sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from keys(item)


def offer(ident, at_ns):
    return {'at_ns': at_ns, 'input_sha256': c.digest(['fake input', ident]), 'class': 'long',
            'prompt_tokens': 128, 'tokens': 4, 'output_sha256': c.digest(['fake output', ident]),
            'finish': 'length'}


def build(axis='W', profiles=None, branch='control', waited=None, boundary=0, horizon=100, deadline=600,
          tq=6):
    """Two-arm fixture. arm 0 is slow (three window tokens), arm 1 fast (four).

    waited maps an offer index to (ingress, enqueue, claim) for the positive-Q arm.
    branch selects an extra mutation: rehash, inverted order, declared peak, deleted row.
    """
    profiles = profiles or [dict(W=1, S=2, Q=0), dict(W=2, S=2, Q=0)]
    claims = {0: 3, 1: 8} if (waited or axis == 'Q') else {0: 3, 1: 3}
    p = dict(protocol=c.PROTOCOL, kind='hardware-measurement', axis=axis, capacity=2, profiles=profiles,
             H_ns=horizon, D_ns=deadline, Bcpu=1000, Bq=20, Tq_ns=tq, offered_concurrency=1, saturated=False,
             min_gain_bps=500, min_gain_tokens=1, boundary_ns=boundary,
             jitter_ns=dict.fromkeys(c.LATENCIES, 0), slo_ns=dict.fromkeys(c.LATENCIES, 300),
             qualification_sha256=c.digest(['fake qualification receipt']),
             identity={g: dict.fromkeys(names.split(), 'FABRICATED') for g, names in c.FIELDS.items()},
             blocks=[])
    p['identity']['engine']['binary'] = c.digest('not a real binary')
    p['identity']['policy']['tuner'] = {'witness': 'not verified'}
    p['identity']['workload'].update(slots=2, output_limit=4)
    for i in range(12):
        cohort = {f'{i:02d}-{j}': offer(f'{i:02d}-{j}', j) for j in range(9)}
        p['blocks'].append(dict(seed=1000 + i, order=[0, 1] if i % 2 == 0 else [1, 0], offered=cohort))
    bundle = dict(plan_sha256=c.digest(p), kind=p['kind'], blocks=[])
    for i, block in enumerate(p['blocks']):
        runs = []
        for arm in block['order']:
            rows = {}
            for ident, spec in block['offered'].items():
                at = spec['at_ns']
                times = [at + x for x in ([10, 50, 90, 110] if arm == 0 else [10, 20, 30, 40])]
                phases = dict(accepted=at + 1, ready=at + 2, admitted=at + claims[arm])
                index = int(ident.split('-')[1])
                if arm == 1 and waited and index in waited:
                    ingress, enqueue, claim = waited[index]
                    phases = dict(accepted=at + 1, ready=ingress, queued=enqueue, admitted=claim)
                terminal = times[-1] + 1
                rows[ident] = dict(offer_sha256=c.digest(spec), outcome='completed', reason='length',
                                   commits_ns=times, terminal_ns=terminal,
                                   output_sha256=spec['output_sha256'], usage_prompt=128,
                                   usage_completion=4, accepted_ns=phases.get('accepted'),
                                   ready_ns=phases.get('ready'), queued_ns=phases.get('queued'),
                                   admitted_ns=phases.get('admitted'), content_ns=None, returned_tokens=4)
            peak = {**dict.fromkeys({**profiles[arm], 'Bcpu': 1000, 'Bq': 20}, 0),
                    'W': profiles[arm]['W'], 'S': 2}
            if waited and arm == 1:
                peak.update(Q=1, Bq=10)
            run = dict(manifest=c.manifest(p, i, arm), key=None, attempt=1,
                       raw_sha256=c.digest(['no raw receipt exists', i, arm]),
                       checks=dict.fromkeys(c.VALIDITY, True), invariants=dict.fromkeys(c.INVARIANTS, True),
                       peak=peak, end=dict.fromkeys(peak, 0),
                       settled_ns=max(row['terminal_ns'] for row in rows.values()) + 1, rows=rows)
            run['key'] = c.digest(run['manifest'])
            runs.append(run)
        bundle['blocks'].append(dict(order=block['order'], runs=runs))
    if branch == 'rehash':
        for block in bundle['blocks']:
            for arm, run in zip(block['order'], block['runs']):
                if arm == 0:
                    for row in run['rows'].values():
                        row['commits_ns'] = [t + 40 for t in row['commits_ns']]
                        row['terminal_ns'] = row['commits_ns'][-1] + 1
                    run['settled_ns'] = max(row['terminal_ns'] for row in run['rows'].values()) + 1
    if branch == 'inverted':
        run = bundle['blocks'][0]['runs'][1]
        first, second = '00-0', '00-1'
        run['rows'][first].update(ready_ns=2, queued_ns=4, admitted_ns=10)
        run['rows'][second].update(ready_ns=3, queued_ns=5, admitted_ns=9)
        run['peak'].update(Q=2, Bq=20)
        run['settled_ns'] = 51
    if branch == 'declared-peak':
        bundle['blocks'][0]['runs'][1]['peak'].update(Q=1, Bq=10)
    if branch == 'barged-expired':
        run = bundle['blocks'][0]['runs'][1]
        run['rows']['00-0'].update(outcome='expired', reason='admission_timeout', commits_ns=[],
                                   ready_ns=2, queued_ns=4, terminal_ns=32, admitted_ns=None, content_ns=None,
                                   output_sha256=None, usage_prompt=None, usage_completion=None,
                                   returned_tokens=0)
        run['rows']['00-1'].update(ready_ns=3, queued_ns=5, admitted_ns=9,
                                   commits_ns=[19, 29, 39, 49], terminal_ns=50)
        run['peak'].update(Q=2, Bq=20)
        run['settled_ns'] = 51
    if branch == 'deleted':
        del bundle['blocks'][0]['runs'][1]['rows']['00-8']
    return p, bundle


def qualification(p):
    return dict(protocol=c.PROTOCOL, kind='hardware-measurement',
                scope_sha256=c.digest({k: v for k, v in p.items() if k != 'qualification_sha256'}),
                checks=dict.fromkeys(QUALIFIED, True),
                evidence_sha256={k: c.digest(['no corresponding evidence file', k]) for k in QUALIFIED})


def run(tag, mode, plan, bundle, qual):
    if qual is not None:
        # A producer who pins their own signed-looking artifact into the plan.
        plan = {**plan, 'qualification_sha256': c.digest(qual)}
        bundle = {**bundle, 'plan_sha256': c.digest(plan)}
    CASES.mkdir(exist_ok=True)
    files = {}
    for name, value in (('plan', plan), ('bundle', bundle)):
        files[name] = CASES / f'{tag}-{mode}-{name}.json'
        files[name].write_text(json.dumps(value, **CANON), encoding='utf-8')
    args = [sys.executable, '-B', str(Path(c.__file__).resolve()), str(files['plan']), str(files['bundle']),
            '--plan-sha256', c.digest(plan), '--bundle-sha256', c.digest(bundle)]
    if qual is not None:
        files['qualification'] = CASES / f'{tag}-{mode}-qualification.json'
        files['qualification'].write_text(json.dumps(qual, **CANON), encoding='utf-8')
        args += ['--qualification', str(files['qualification'])]
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    report = json.loads(result.stdout) if result.stdout.strip() else {}
    return result.returncode, report, result.stderr, result.stdout


def check(problems, tag, mode, code, report, exits=None, verdict=None, contains=(), absent=()):
    label = f'{tag}[{mode}]'
    if exits is not None and code not in exits:
        problems.append(f'{label}: exit {code}, expected {exits}')
    if verdict is not None and report.get('verdict') != verdict:
        problems.append(f'{label}: verdict {report.get("verdict")!r}, expected {verdict!r}')
    text = json.dumps(report, **CANON)
    for fragment in contains:
        if fragment not in text:
            problems.append(f'{label}: missing {fragment!r}')
    for fragment in absent:
        if fragment in text:
            problems.append(f'{label}: unexpected {fragment!r}')
    found = SELECTION_KEYS.intersection(set(keys(report)))
    if found:
        problems.append(f'{label}: machine-readable selection keys {sorted(found)}')
    summary = {k: report[k] for k in ('verdict', 'reason') if k in report}
    if report.get('blocks'):
        first = report['blocks'][0]
        summary['window_tokens'] = [first[str(a)]['window_tokens'] for a in (0, 1)]
        summary['candidate_failures'] = first['1']['failures']
        summary['declared_peak_q'] = first['1']['peak']['Q']
        summary['queue_witness'] = first['1'].get('witness', {}).get('queue')
        for key in ('peak', 'failures', 'by_class', 'window_tokens'):
            summary[key] = first['1'][key]
    print(f'{label:44s} exit={code} {json.dumps(summary, sort_keys=True)[:220]}')


def main():
    problems = []
    positive_q = [dict(W=2, S=2, Q=0), dict(W=2, S=2, Q=2)]
    control = build()

    # A conditional control: comparable data, useful differences, no default.
    for mode, qual in (('without-label', None), ('with-label', qualification(control[0]))):
        code, report, _, _ = run('qualification-absent', mode, *control, qual)
        if mode == 'with-label':
            check(problems, 'qualification-absent', mode, code, report, exits={2},
                  contains=['separate external evidence'])
        else:
            check(problems, 'qualification-absent', mode, code, report, exits={0}, verdict='conditional',
                  contains=['b_materially_higher', 'not loaded, verified or required'])

    # Self-asserted qualification with an unexercised queue: v1 selected here.
    case = build(axis='Q', profiles=positive_q)
    for mode, qual in (('without-label', None), ('with-label', qualification(case[0]))):
        code, report, _, _ = run('self-asserted-qualification', mode, *case, qual)
        if mode == 'with-label':
            check(problems, 'self-asserted-qualification', mode, code, report, exits={2},
                  contains=['separate external evidence'])
        else:
            check(problems, 'self-asserted-qualification', mode, code, report, exits={1}, verdict='inconclusive',
                  contains=['positive Q not exercised'])

    # Pinned boundary: ingress 2, enqueue 4, Tq 6 => 7 accepted; 8 and 9 rejected.
    for tag, claim, exits in (('claim-Tq-minus-1', 7, {0}), ('claim-exactly-at-Tq', 8, {1}),
                              ('claim-Tq-plus-1', 9, {1})):
        case = build(axis='Q', profiles=positive_q, waited={0: (2, 4, claim)})
        for mode, qual in (('without-label', None), ('with-label', qualification(case[0]))):
            code, report, _, _ = run(tag, mode, *case, qual)
            if mode == 'with-label':
                check(problems, tag, mode, code, report, exits={2}, contains=['separate external evidence'])
            elif claim == 7:
                check(problems, tag, mode, code, report, exits={0}, verdict='conditional',
                      contains=['witnessed'])
            else:
                check(problems, tag, mode, code, report, exits={1}, verdict='inconclusive',
                      contains=['claim at or after the admission deadline'])

    # Structural failures and the queue witness.
    case = build(axis='Q', profiles=positive_q, waited={0: (2, 4, 7)})
    case[1]['blocks'][0]['runs'][1]['rows']['00-0']['ready_ns'] = None
    code, report, _, _ = run('missing-ingress', 'without-label', *case, None)
    check(problems, 'missing-ingress', 'without-label', code, report, exits={2}, contains=['invalid admission phases'])

    case = build(axis='Q', profiles=positive_q, branch='inverted')
    code, report, _, _ = run('inverted-claim-order', 'without-label', *case, None)
    check(problems, 'inverted-claim-order', 'without-label', code, report, exits={1},
          contains=['admission order inverted'])

    case = build(axis='Q', profiles=positive_q, branch='barged-expired', tq=30)
    code, report, _, _ = run('barged-expired-waiter', 'without-label', *case, None)
    check(problems, 'barged-expired-waiter', 'without-label', code, report, exits={1},
          contains=['older still pending'])

    case = build(axis='Q', profiles=positive_q, branch='declared-peak')
    code, report, _, _ = run('declared-peak-without-waiter', 'without-label', *case, None)
    check(problems, 'declared-peak-without-waiter', 'without-label', code, report, exits={1},
          contains=['disagrees with observed occupancy'])

    case = build(axis='Q', profiles=positive_q, branch='deleted')
    code, report, _, _ = run('slow-request-deleted', 'without-label', *case, None)
    check(problems, 'slow-request-deleted', 'without-label', code, report, exits={2},
          contains=['offered request IDs'])

    case = build(axis='Q', profiles=positive_q, waited={0: (2, 4, 7)})
    case[1]['blocks'][0]['runs'][1]['rows']['00-8'].update(
        outcome='refused', reason='slot_full', commits_ns=[], terminal_ns=50, admitted_ns=None,
        output_sha256=None, usage_prompt=None, usage_completion=None, returned_tokens=0)
    code, report, _, _ = run('slow-request-refused', 'without-label', *case, None)
    check(problems, 'slow-request-refused', 'without-label', code, report, exits={1}, verdict='inconclusive',
          contains=['refused/slot_full'])
    if report.get('blocks') and report['blocks'][0]['1']['by_class']['long'].get('refused') != 1:
        problems.append('slow-request-refused: refused row not visible by class')

    case = build()
    tampered = deepcopy(case[1]['blocks'][0]['runs'][1]['manifest'])
    tampered['environment']['power_load'] = 'DIFFERENT'
    case[1]['blocks'][0]['runs'][1]['manifest'] = tampered
    code, report, _, _ = run('mismatched-power-load', 'without-label', *case, None)
    check(problems, 'mismatched-power-load', 'without-label', code, report, exits={2},
          contains=['unmatched manifest or key'])

    # Rehashed, self-consistent target claim: still no default.
    case = build(branch='rehash')
    for mode, qual in (('without-label', None), ('with-label', qualification(case[0]))):
        code, report, _, _ = run('rehashed-constructed', mode, *case, qual)
        if mode == 'with-label':
            check(problems, 'rehashed-constructed', mode, code, report, exits={2},
                  contains=['separate external evidence'])
        else:
            check(problems, 'rehashed-constructed', mode, code, report, exits={0}, verdict='conditional')

    # Byte-exact window boundary: a token committed exactly at H is outside it.
    case = build(horizon=100)
    for arm, run_ in zip(case[1]['blocks'][0]['order'], case[1]['blocks'][0]['runs']):
        if arm == 0:
            for row in run_['rows'].values():
                row['commits_ns'] = [row['admitted_ns'] + 10, row['admitted_ns'] + 40,
                                     row['admitted_ns'] + 70, 100]
                row['terminal_ns'] = 101
            run_['settled_ns'] = 102
    code, report, _, _ = run('byte-boundary-token', 'without-label', *case, None)
    check(problems, 'byte-boundary-token', 'without-label', code, report, exits={0}, verdict='conditional')
    if report.get('blocks'):
        tokens = [report['blocks'][0][str(a)]['window_tokens'] for a in (0, 1)]
        if tokens != [27, 36]:
            problems.append(f'byte-boundary-token: window tokens {tokens}, expected [27, 36]')

    # One block with a compensated tradeoff: not a one-way difference.
    case = build()
    row = case[1]['blocks'][0]['runs'][1]['rows']['00-0']
    row['commits_ns'] = [60, 70, 80, 95]
    row['terminal_ns'] = 96
    case[1]['blocks'][0]['runs'][1]['settled_ns'] = 97
    code, report, _, _ = run('inconsistent-block', 'without-label', *case, None)
    check(problems, 'inconsistent-block', 'without-label', code, report, exits={1}, verdict='inconclusive',
          contains=['tradeoff'])


    # Half-open occupancy: adjacent pending intervals peak at one.
    case = build(axis='Q', profiles=positive_q, waited={0: (2, 4, 7)})
    candidate = case[1]['blocks'][0]['runs'][1]
    candidate['rows']['00-1'].update(ready_ns=3, queued_ns=7, admitted_ns=8)
    candidate['peak'].update(Q=1)
    code, report, _, _ = run('half-open-adjacent-pending-intervals', 'without-label', *case, None)
    check(problems, 'half-open-adjacent-pending-intervals', 'without-label', code, report, exits={0},
          verdict='conditional')
    if report.get('blocks'):
        queue = report['blocks'][0]['1']['witness']['queue']
        if queue['max_pending_overlap'] != 1 or queue['contested']:
            problems.append(f'half-open-adjacent: occupancy {queue}')

    # Equal claim instants: no trusted sequence, so no order conclusion either way.
    case = build(axis='Q', profiles=positive_q, waited={0: (2, 4, 7)})
    candidate = case[1]['blocks'][0]['runs'][1]
    candidate['rows']['00-1'].update(ready_ns=3, queued_ns=5, admitted_ns=7)
    candidate['peak'].update(Q=2)
    code, report, _, _ = run('equal-claim-timestamps', 'without-label', *case, None)
    check(problems, 'equal-claim-timestamps', 'without-label', code, report, exits={0}, verdict='conditional')
    if report.get('blocks'):
        queue = report['blocks'][0]['1']['witness']['queue']
        if queue['admission_order'] != 'unknown' or not queue['contested']:
            problems.append(f'equal-claim-timestamps: order {queue}')

    # A younger direct claim (no enqueue) while an older request is definitely waiting.
    case = build(axis='Q', profiles=positive_q, waited={0: (2, 4, 7)})
    case[1]['blocks'][0]['runs'][1]['rows']['00-2'].update(ready_ns=5, admitted_ns=6)
    code, report, _, _ = run('direct-claim-barges', 'without-label', *case, None)
    check(problems, 'direct-claim-barges', 'without-label', code, report, exits={1}, verdict='inconclusive',
          contains=['older still pending'])

    # JSON row order must not change the report bytes.
    case = build(axis='Q', profiles=positive_q, branch='inverted')
    forward = run('row-order-forward', 'without-label', *case, None)
    reversed_bundle = deepcopy(case[1])
    for block in reversed_bundle['blocks']:
        for entry in block['runs']:
            entry['rows'] = dict(reversed(list(entry['rows'].items())))
    backward = run('row-order-reversed', 'without-label', case[0], reversed_bundle, None)
    if forward[0] != backward[0] or forward[3] != backward[3]:
        problems.append('row-order: report differs when rows are reversed')

    print(f'\n{len(problems)} expectation failures')
    for problem in problems:
        print('FAIL', problem)
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
