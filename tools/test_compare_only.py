"""SYNTHETIC dummy integers/digests; no execution, clock sampling or BEN evidence.

Runs against the compare_only entry point and, as a red baseline, against the
pinned v2 bytes renamed to the same module name. Only the public surface
(evaluate/summarize/pending_overlap/main) is used.
"""

from copy import deepcopy
import io
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import compare_only as c

SELECTION_KEYS = {"decision", "select", "selected", "winner", "default", "recommendation", "best",
                  "preferred", "profile", "ranking"}


def keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from keys(item)


def identity():
    return {group: dict.fromkeys(names.split(), 'synthetic') for group, names in c.FIELDS.items()}


def offer(ident, at_ns, tokens=4, cls='long'):
    return {'at_ns': at_ns, 'input_sha256': c.digest(['synthetic input', ident]), 'class': cls,
            'prompt_tokens': 42, 'tokens': tokens, 'output_sha256': c.digest(['synthetic output', ident]),
            'finish': 'length'}


def run_of(p, i, arm, rows, peak=None, settled=None):
    manifest = c.manifest(p, i, arm)
    profile = p['profiles'][arm]
    limits = {**profile, 'Bcpu': p['Bcpu'], 'Bq': p['Bq'] if profile['Q'] else 0}
    peak = {**dict.fromkeys(limits, 0), **(peak or {})}
    return dict(manifest=manifest, key=c.digest(manifest), attempt=1,
                raw_sha256=c.digest(['synthetic raw', i, arm, sorted(rows)]),
                checks=dict.fromkeys(c.VALIDITY, True), invariants=dict.fromkeys(c.INVARIANTS, True),
                peak=peak, end=dict.fromkeys(limits, 0),
                settled_ns=settled if settled is not None else max(r['terminal_ns'] for r in rows.values()) + 1,
                rows=rows)


def row_of(spec, commits, phases, terminal=None, outcome='completed', reason='length', **extra):
    end = terminal if terminal is not None else (max(commits) if commits else 1) + 1
    row = dict(offer_sha256=c.digest(spec), outcome=outcome, reason=reason, commits_ns=commits,
               terminal_ns=end, output_sha256=spec['output_sha256'] if outcome == 'completed' else None,
               usage_prompt=spec['prompt_tokens'] if outcome == 'completed' else None,
               usage_completion=len(commits) if outcome == 'completed' else None,
               accepted_ns=phases.get('accepted'), ready_ns=phases.get('ready'),
               queued_ns=phases.get('queued'), admitted_ns=phases.get('admitted'),
               content_ns=phases.get('content'), returned_tokens=len(commits))
    row.update(extra)
    return row


def synthetic():
    p = dict(protocol=c.PROTOCOL, kind='synthetic', axis='W', capacity=2,
             profiles=[dict(W=w, S=2, Q=0) for w in (1, 2)], H_ns=100, D_ns=200, Bcpu=500, Bq=20,
             Tq_ns=30, offered_concurrency=1, saturated=False, min_gain_bps=500, min_gain_tokens=1,
             boundary_ns=2, jitter_ns=dict.fromkeys(c.LATENCIES, 0), slo_ns=dict.fromkeys(c.LATENCIES, 150),
             qualification_sha256=None, identity=identity(),
             blocks=[dict(seed=i, order=[0, 1] if i % 2 == 0 else [1, 0],
                          offered={'r': offer('r', 0)}) for i in range(12)])
    p['identity']['engine']['binary'] = c.digest('synthetic binary')
    p['identity']['policy']['tuner'] = {}
    p['identity']['workload'].update(output_limit=4, slots=2)
    bundle = dict(kind=p['kind'], plan_sha256=c.digest(p), blocks=[])
    for i, block in enumerate(p['blocks']):
        runs = []
        for arm in block['order']:
            times = [10, 50, 90, 130] if arm == 0 else [10, 20, 30, 40]
            row = row_of(block['offered']['r'], times,
                         dict(accepted=1, ready=2, admitted=3, content=times[0] + 1))
            runs.append(run_of(p, i, arm, {'r': row}, peak=dict(W=1, S=1, Bcpu=250),
                               settled=times[-1] + 2))
        bundle['blocks'].append(dict(order=block['order'], runs=runs))
    return p, bundle


def comparison(axis='W', profiles=None, kind='hardware-measurement', overrides=None, boundary=0, timings=None,
               min_gain_bps=500, min_gain_tokens=1, claim_offsets=None):
    """Two-arm W sweep: by default arm 0 commits three tokens in the window, arm 1 four."""
    profiles = profiles or [dict(W=1, S=2, Q=0), dict(W=2, S=2, Q=0)]
    timings = timings or {0: ([10, 50, 90, 110], 111), 1: ([10, 20, 30, 40], 41)}
    claim_offsets = claim_offsets or {0: 3, 1: 3}
    p = dict(protocol=c.PROTOCOL, kind=kind, axis=axis, capacity=2, profiles=profiles,
             H_ns=100, D_ns=200, Bcpu=1000, Bq=20, Tq_ns=20, offered_concurrency=1, saturated=False,
             min_gain_bps=min_gain_bps, min_gain_tokens=min_gain_tokens, boundary_ns=boundary,
             jitter_ns=dict.fromkeys(c.LATENCIES, 0), slo_ns=dict.fromkeys(c.LATENCIES, 150),
             qualification_sha256=None if kind == 'synthetic' else c.digest('declared qualification reference'),
             identity=identity(), blocks=[])
    p['identity']['engine']['binary'] = c.digest('synthetic binary')
    p['identity']['policy']['tuner'] = {}
    p['identity']['workload'].update(output_limit=4, slots=2)
    for i in range(12):
        cohort = {f'{i:02d}-{j}': offer(f'{i:02d}-{j}', j) for j in range(9)}
        p['blocks'].append(dict(seed=1000 + i, order=[0, 1] if i % 2 == 0 else [1, 0], offered=cohort))
    bundle = dict(kind=p['kind'], plan_sha256=c.digest(p), blocks=[])
    for i, block in enumerate(p['blocks']):
        runs = []
        for arm in block['order']:
            rows = {}
            for ident, spec in block['offered'].items():
                at = spec['at_ns']
                offsets, last = timings[arm]
                times = [at + x for x in offsets]
                phases = dict(accepted=at + 1, ready=at + 2, admitted=at + claim_offsets[arm])
                terminal = at + last
                spec_row = dict(times=times, phases=phases, terminal=terminal)
                spec_row.update((overrides or {}).get((i, arm, ident), {}))
                times, phases, terminal = spec_row['times'], spec_row['phases'], spec_row['terminal']
                rows[ident] = row_of(spec, times, phases, terminal=terminal)
            settled = max(r['terminal_ns'] for r in rows.values()) + 1
            runs.append(run_of(p, i, arm, rows, peak=dict(W=profiles[arm]['W'], S=2), settled=settled))
        bundle['blocks'].append(dict(order=block['order'], runs=runs))
    return p, bundle


def evaluate(p, bundle):
    return c.evaluate(p, c.digest(p), bundle)


def queue_plan(boundary=0, horizon=500, deadline=1000):
    p = dict(protocol=c.PROTOCOL, kind='synthetic', axis='Q', capacity=2,
             profiles=[dict(W=1, S=2, Q=0), dict(W=1, S=2, Q=2)], H_ns=horizon, D_ns=deadline,
             Bcpu=500, Bq=20, Tq_ns=6, offered_concurrency=1, saturated=False,
             min_gain_bps=500, min_gain_tokens=1, boundary_ns=boundary,
             jitter_ns=dict.fromkeys(c.LATENCIES, 0), slo_ns=dict.fromkeys(c.LATENCIES, 300),
             qualification_sha256=None, identity=identity(),
             blocks=[dict(seed=7, order=[0, 1], offered={'a': offer('a', 0)})])
    p['identity']['engine']['binary'] = c.digest('synthetic binary')
    p['identity']['policy']['tuner'] = {}
    p['identity']['workload'].update(output_limit=4, slots=2)
    return p


def queue_run(p, claim=7, ingress=2, enqueue=4, outcome='completed', peak=None, terminal=None,
              commits=None):
    spec = p['blocks'][0]['offered']['a']
    times = commits if commits is not None else [claim + 10, claim + 20, claim + 30, claim + 40]
    phases = dict(accepted=1, ready=ingress, queued=enqueue, admitted=claim if outcome == 'completed' else None)
    end = terminal if terminal is not None else (times[-1] + 1 if outcome == 'completed' else claim)
    row = row_of(spec, times if outcome == 'completed' else [], phases, terminal=end, outcome=outcome,
                 reason='length' if outcome == 'completed' else 'admission_timeout')
    return c.summarize(p, 0, 1, run_of(p, 0, 1, {'a': row}, peak=peak or dict(Q=1, Bq=10),
                                        settled=end + 1))


class SyntheticTest(unittest.TestCase):
    def setUp(self):
        self.p, self.b = synthetic()
        self.run0, self.run1 = self.b['blocks'][0]['runs']
        self.row = self.run1['rows']['r']

    def assertNoSelection(self, report):
        found = SELECTION_KEYS.intersection(set(keys(report)))
        self.assertEqual(found, set(), f"machine-readable selection keys: {sorted(found)}")

    def test_strict_dominance_logic_never_promotes_synthetic(self):
        verdict = evaluate(self.p, self.b)
        self.assertNoSelection(verdict)
        self.assertEqual(verdict['verdict'], 'inconclusive')
        self.assertIn('synthetic label', verdict['reason'])
        self.assertIsNone(verdict['qualification_sha256'])
        self.assertEqual(verdict['blocks'][0][0]['window_tokens'], 3)
        self.assertEqual(verdict['pooled_by_arm_completed_oracle_match_only'][1]['long']['first_ns'],
                         dict(n=12, p50=10, p95=10, p99=10, p100=10))
        self.assertEqual([d['relation'] for d in verdict['conditional_differences']],
                         ['b_materially_higher'])

    def test_tie_one_bad_block_and_guard_band(self):
        p, b = comparison(timings={0: ([10, 50, 90, 130], 131), 1: ([10, 50, 90, 130], 131)})
        verdict = evaluate(p, b)
        self.assertEqual(verdict['conditional_differences'][0]['relation'], 'equivalent_within_bounds')
        self.assertIn('no material difference', verdict['reason'])
        # A per-block gain of nine tokens below a ten-token floor is not a throughput difference.
        p, b = comparison(min_gain_tokens=10)
        self.assertEqual(evaluate(p, b)['conditional_differences'][0]['relation'], 'a_materially_lower')
        # One block where the higher-throughput arm also commits later is a tradeoff.
        p, b = comparison(overrides={(0, 1, '00-0'): dict(times=[60, 70, 80, 95], terminal=96)})
        verdict = evaluate(p, b)
        self.assertEqual(verdict['conditional_differences'][0]['relation'], 'inconsistent')
        self.assertIn('tradeoff', verdict['reason'])

    def test_one_long_prompt_tradeoff_vetoes(self):
        self.row.update(commits_ns=[11, 20, 30, 40], content_ns=12)
        verdict = evaluate(self.p, self.b)
        self.assertEqual(verdict['verdict'], 'inconclusive')

    def test_loss_is_visible_and_disqualifies(self):
        for outcome in ('refused', 'expired', 'cancelled', 'failed', 'unfinished'):
            with self.subTest(outcome=outcome):
                self.row.update(outcome=outcome, reason='synthetic loss', commits_ns=[], content_ns=None,
                                admitted_ns=None, returned_tokens=0)
                result = evaluate(self.p, self.b)
                row = result['blocks'][0][1]
                self.assertEqual(row['counts'][outcome], 1)
                self.assertEqual(row['by_class']['long'][outcome], 1)
                self.assertEqual(result['verdict'], 'inconclusive')
                self.assertIn('gate failed', result['reason'])
                self.assertTrue(row['failures'])

    def test_quota_drain_correctness_and_slo_veto(self):
        for target, key, value in ((self.run1['peak'], 'Bcpu', 501), (self.run1['end'], 'S', 1),
                                   (self.row, 'output_sha256', c.digest('wrong')),
                                   (self.row, 'usage_completion', 3), (self.p['slo_ns'], 'done_ns', 40)):
            with self.subTest(key=key), patch.dict(target, {key: value}):
                if target is self.p['slo_ns']:
                    for i, block in enumerate(self.b['blocks']):
                        for arm, run in zip(block['order'], block['runs']):
                            run['manifest'] = deepcopy(c.manifest(self.p, i, arm))
                            run['key'] = c.digest(run['manifest'])
                    self.b['plan_sha256'] = c.digest(self.p)
                result = evaluate(self.p, self.b)
                self.assertEqual(result['verdict'], 'inconclusive')
                self.assertTrue(result['failures'])

    def test_missing_unmatched_or_duplicate_receipts(self):
        cases = ((self.row, 'offer_sha256', c.digest('wrong')), (self.run0, 'raw_sha256', self.run1['raw_sha256']),
                 (self.run1, 'key', c.digest('wrong')), (self.run1, 'rows', {}),
                 (self.b['blocks'][0], 'order', [1, 0]), (self.b, 'blocks', self.b['blocks'][:-1]),
                 (self.run1['checks'], 'clock_and_load', False))
        for target, key, value in cases:
            with self.subTest(key=key), patch.dict(target, {key: value}), self.assertRaises(ValueError):
                evaluate(self.p, self.b)

    def test_wrong_axis_sweep_and_qualification_is_not_accepted(self):
        with patch.dict(self.p['profiles'][1], {'Q': 1}), self.assertRaisesRegex(ValueError, 'one variable'):
            evaluate(self.p, self.b)
        # A hardware label no longer needs, loads or trusts a qualification artifact.
        p, b = comparison()
        report = evaluate(p, b)
        self.assertEqual(report['verdict'], 'conditional')
        self.assertIn('not loaded, verified or required', report['qualification_state'])
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as temp:
            plan, bundle, qual = (Path(temp) / name for name in ('PLAN.json', 'BUNDLE.json', 'QUAL.json'))
            canon = lambda value: json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
            plan.write_text(canon(p), encoding='utf-8')
            bundle.write_text(canon(b), encoding='utf-8')
            qual.write_text(canon({'kind': 'hardware-measurement'}), encoding='utf-8')
            args = ['compare_only.py', str(plan), str(bundle), '--plan-sha256', c.digest(p),
                    '--bundle-sha256', c.digest(b), '--qualification', str(qual)]
            with patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(c.main(), 2)
                self.assertIn('separate external evidence', out.getvalue())

    def test_positive_queue_counts_toward_first_commit_wait(self):
        self.p['axis'] = 'Q'
        self.p['profiles'] = [dict(W=1, S=2, Q=q) for q in (0, 2)]
        self.row['queued_ns'] = 2
        self.run1['peak'].update(Q=1, Bq=10)
        self.run1['manifest'] = c.manifest(self.p, 0, 1)
        self.run1['key'] = c.digest(self.run1['manifest'])
        check = c.summarize(self.p, 0, 1, self.run1)
        self.assertEqual(check['values']['r']['metrics']['first_ns'], 10)
        self.assertEqual(check['values']['r']['admission_wait_ns'], 3)
        self.assertEqual(check['failures'], [])

    def test_cli_checks_file_digests_and_never_selects(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as temp:
            plan, bundle = Path(temp) / 'SYNTHETIC-plan.json', Path(temp) / 'SYNTHETIC-bundle.json'
            canon = lambda value: json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
            plan.write_text(canon(self.p), encoding='utf-8')
            bundle.write_text(canon(self.b), encoding='utf-8')
            args = ['compare_only.py', str(plan), str(bundle), '--plan-sha256', c.digest(self.p),
                    '--bundle-sha256', c.digest(self.b)]
            with patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(c.main(), 1)
                report = json.loads(out.getvalue())
                self.assertEqual(report['verdict'], 'inconclusive')
                self.assertNoSelection(report)
            # Same canonical content, different bytes: the caller pin is file bytes.
            bundle.write_text(json.dumps(self.b, indent=1), encoding='utf-8')
            with patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(c.main(), 2)
                self.assertIn('digest mismatch', out.getvalue())
            bundle.write_text('{}', encoding='utf-8')
            with patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(c.main(), 2)
                self.assertIn('digest mismatch', out.getvalue())

    def test_admission_deadline_is_strict_from_ingress(self):
        # Pinned case: ingress 2, enqueue 4, Tq 6 -> 7 is valid; 8 and 9 are expired
        # even though both are less than Tq after the enqueue.
        p = queue_plan()
        self.assertEqual(queue_run(p, claim=7)['failures'], [])
        for claim in (8, 9):
            with self.subTest(claim=claim):
                check = queue_run(p, claim=claim)
                self.assertIn('claim at or after the admission deadline', ' '.join(check['failures']))
                self.assertLess(claim - 4, p['Tq_ns'])  # legacy enqueue delta would accept it
        # A timed-out row must reach its deadline before reporting expiry.
        expired = queue_run(p, claim=8, outcome='expired', terminal=8)['failures']
        self.assertNotIn('expired before its admission deadline', ' '.join(expired))
        self.assertIn('expired before its admission deadline',
                      ' '.join(queue_run(p, claim=8, outcome='expired', terminal=7)['failures']))
        # Immediate admission records no enqueue and is not a deadline case.
        spec = p['blocks'][0]['offered']['a']
        immediate = row_of(spec, [13, 23, 33, 43], dict(accepted=1, ready=2, admitted=3))
        self.assertEqual(c.summarize(p, 0, 1, run_of(p, 0, 1, {'a': immediate}, peak=dict(Q=0, Bq=0)))['failures'], [])

    def test_missing_inverted_or_summary_timestamps_fail(self):
        p = queue_plan()
        spec = p['blocks'][0]['offered']['a']
        cases = (
            dict(accepted=1, ready=None, queued=4, admitted=7),            # no validated ingress
            dict(accepted=1, ready=2, queued=9, admitted=7),              # claim before enqueue
            dict(accepted=1, ready=6, queued=4, admitted=7),              # enqueue before ingress
            dict(accepted=1, ready=2, queued=4, admitted=3),              # claim before enqueue
        )
        for phases in cases:
            with self.subTest(phases=phases), self.assertRaises(ValueError):
                row = row_of(spec, [13, 23, 33, 43], phases)
                c.summarize(p, 0, 1, run_of(p, 0, 1, {'a': row}, peak=dict(Q=1, Bq=10)))
        # A wait duration recorded where a timestamp belongs is not an ingress.
        p = queue_plan()
        p['blocks'][0]['offered']['a']['at_ns'] = 200
        spec = p['blocks'][0]['offered']['a']
        with self.assertRaises(ValueError):
            row = row_of(spec, [213, 223, 233, 243], dict(accepted=201, ready=202, queued=5, admitted=207))
            c.summarize(p, 0, 1, run_of(p, 0, 1, {'a': row}, peak=dict(Q=1, Bq=10)))

    def test_declared_occupancy_and_unit_consistency(self):
        p = queue_plan()
        self.assertIn('disagrees with observed occupancy',
                      ' '.join(queue_run(p, peak=dict(Q=0, Bq=10))['failures']))
        self.assertIn('disagrees with observed occupancy',
                      ' '.join(queue_run(p, peak=dict(Q=3, Bq=10))['failures']))
        # Mixed units: nanosecond ingress with microsecond-sized claim times.
        p = queue_plan(deadline=10000)
        check = queue_run(p, claim=7000, ingress=2000, enqueue=4000,
                          commits=[7010, 7020, 7030, 7040])
        self.assertIn('claim at or after the admission deadline', ' '.join(check['failures']))
        self.assertEqual(check['witness']['queue']['max_pending_overlap'], 1)

    def test_admission_order_requires_competing_claimants(self):
        p = queue_plan()
        p['Tq_ns'] = 30
        p['blocks'][0]['offered']['b'] = offer('b', 1)
        offers = p['blocks'][0]['offered']
        rows = {
            'a': row_of(offers['a'], [20, 30, 40, 50], dict(accepted=1, ready=2, queued=4, admitted=10)),
            'b': row_of(offers['b'], [19, 29, 39, 49], dict(accepted=2, ready=3, queued=5, admitted=9)),
        }
        run = run_of(p, 0, 1, rows, peak=dict(Q=2, Bq=20), settled=51)
        check = c.summarize(p, 0, 1, run)
        self.assertEqual(check['witness']['queue']['admission_order'], 'violated')
        self.assertEqual(check['witness']['queue']['pending_waiters'], 2)
        self.assertIn('admission order inverted', ' '.join(check['failures']))
        # Correct order across the same contested decision is reported as consistent.
        rows = {
            'a': row_of(offers['a'], [15, 25, 35, 45], dict(accepted=1, ready=2, queued=4, admitted=10)),
            'b': row_of(offers['b'], [19, 29, 39, 49], dict(accepted=2, ready=3, queued=5, admitted=12)),
        }
        check = c.summarize(p, 0, 1, run_of(p, 0, 1, rows, peak=dict(Q=2, Bq=20), settled=51))
        self.assertEqual(check['witness']['queue']['admission_order'], 'consistent')
        self.assertTrue(check['witness']['queue']['contested'])
        self.assertEqual(check['failures'], [])
        # One waiter gives no FIFO coverage and no claim about turn order.
        p = queue_plan()
        p['Tq_ns'] = 30
        a = p['blocks'][0]['offered']['a']
        run = run_of(p, 0, 1, {'a': row_of(a, [20, 30, 40, 50],
                                          dict(accepted=1, ready=2, queued=4, admitted=10))},
                     peak=dict(Q=1, Bq=10), settled=51)
        check = c.summarize(p, 0, 1, run)
        self.assertEqual(check['witness']['queue']['admission_order'], 'vacuous')
        self.assertEqual(check['failures'], [])

    def test_admission_order_counts_a_waiter_that_only_expires(self):
        p = queue_plan()
        p['Tq_ns'] = 30
        p['blocks'][0]['offered']['b'] = offer('b', 1)
        offers = p['blocks'][0]['offered']
        rows = {
            'a': row_of(offers['a'], [], dict(accepted=1, ready=2, queued=4), outcome='expired',
                        reason='admission_timeout', terminal=32),
            'b': row_of(offers['b'], [19, 29, 39, 49], dict(accepted=2, ready=3, queued=5, admitted=9)),
        }
        check = c.summarize(p, 0, 1, run_of(p, 0, 1, rows, peak=dict(Q=2, Bq=20), settled=51))
        self.assertEqual(check['witness']['queue']['max_pending_overlap'], 2)
        self.assertEqual(check['witness']['queue']['admission_order'], 'violated')
        self.assertIn('older still pending', ' '.join(check['failures']))

    def test_no_queue_benefit_from_zero_peak(self):
        p, b = comparison(axis='Q', profiles=[dict(W=2, S=2, Q=0), dict(W=2, S=2, Q=2)])
        report = evaluate(p, b)
        self.assertEqual(report['verdict'], 'inconclusive')
        self.assertIn('positive Q not exercised', report['reason'])
        self.assertEqual(report['conditional_differences'][0]['attribution']['queue'], 'not-exercised')
        self.assertEqual(report['conditional_differences'][0]['attribution']['turn'], 'not-available')
        # A witnessed waiter is attributable; declared peaks alone were not enough.
        p, b = comparison(axis='Q', profiles=[dict(W=2, S=2, Q=0), dict(W=2, S=2, Q=2)],
                          claim_offsets={0: 3, 1: 8},
                          overrides={(i, 1, f'{i:02d}-0'): dict(
                              phases=dict(accepted=1, ready=2, queued=4, admitted=7))
                              for i in range(12)})
        for i, block in enumerate(b['blocks']):
            for arm, run in zip(block['order'], block['runs']):
                if arm == 1:
                    run['peak'].update(Q=1, Bq=10)
        report = evaluate(p, b)
        self.assertEqual(report['verdict'], 'conditional')
        self.assertEqual(report['conditional_differences'][0]['attribution']['queue'], 'witnessed')

    def test_conditional_comparison_control_and_boundary_tokens(self):
        p, b = comparison()
        report = evaluate(p, b)
        self.assertEqual(report['verdict'], 'conditional')
        self.assertNoSelection(report)
        difference = report['conditional_differences'][0]
        self.assertEqual(difference['relation'], 'b_materially_higher')
        self.assertEqual(difference['window_tokens'], {'0': {'min': 27, 'max': 27, 'total': 324},
                                                       '1': {'min': 36, 'max': 36, 'total': 432}})
        self.assertEqual({entry for entry in report['scope']['does_not_provide']} >=
                         {'default', 'recommendation', 'winner', 'numerical_policy_value'}, True)
        # Boundary inclusion: t == H is outside the window, t == H-1 inside it.
        spec = offer('edge', 0)
        edge = row_of(spec, [95, 99, 100, 102], dict(accepted=1, ready=2, admitted=3))
        p['blocks'][0]['offered'] = {'edge': spec}
        check = c.summarize(p, 0, 0, run_of(p, 0, 0, {'edge': edge}, peak=dict(W=1, S=2), settled=200))
        self.assertEqual((check['window_tokens'], check['window_lower'], check['window_upper']), (2, 2, 2))
        p['boundary_ns'] = 4
        check = c.summarize(p, 0, 0, run_of(p, 0, 0, {'edge': edge}, peak=dict(W=1, S=2), settled=200))
        self.assertEqual((check['window_tokens'], check['window_lower'], check['window_upper']), (2, 1, 4))
        edge['commits_ns'] = [96, 97, 98, 99]
        check = c.summarize(p, 0, 0, run_of(p, 0, 0, {'edge': edge}, peak=dict(W=1, S=2), settled=200))
        self.assertEqual(check['window_lower'], 0)  # exactly H - boundary is excluded

    def test_metamorphic_outputs_never_carry_a_default(self):
        p, b = comparison()
        # A rehashed, self-consistent target claim: every digest is recomputed and
        # a plausible qualification pin is attached. It still yields no default.
        p['qualification_sha256'] = c.digest({'fabricated': 'qualification receipt'})
        b['plan_sha256'] = c.digest(p)
        report = evaluate(p, b)
        self.assertNoSelection(report)
        self.assertEqual(report['verdict'], 'conditional')
        self.assertEqual(report['qualification_sha256'], p['qualification_sha256'])
        self.assertTrue(report['kind_is_self_declared'])
        # Removing or refusing the slow row is not an opportunity to reroll.
        del b['blocks'][0]['runs'][0]['rows']['00-8']
        with self.assertRaises(ValueError):
            evaluate(p, b)
        p, b = comparison()
        for i in range(12):
            arm0 = 0 if b['blocks'][i]['order'][0] == 0 else 1
            b['blocks'][i]['runs'][arm0]['rows'][f'{i:02d}-8'].update(
                outcome='refused', reason='slot_full', commits_ns=[], terminal_ns=50,
                admitted_ns=None, output_sha256=None, usage_prompt=None, usage_completion=None,
                returned_tokens=0)
        report = evaluate(p, b)
        self.assertNoSelection(report)
        self.assertEqual(report['verdict'], 'inconclusive')
        self.assertTrue(any('refused' in failure for failure in report['failures']))


def reference_overlap(intervals):
    """Independent occupancy reference: count intervals covering each start instant."""
    starts = sorted({start for start, _ in intervals})
    return max((sum(start <= moment < end for start, end in intervals) for moment in starts), default=0)


class EventModelTest(unittest.TestCase):
    def test_reference_overlap_matches_event_model_in_any_row_order(self):
        cases = (
            (),
            ((4, 7), (7, 8)),                    # adjacent half-open intervals do not overlap
            ((4, 7), (5, 8)),                    # one instant of overlap
            ((4, 10), (5, 6), (6, 9)),           # nested
            ((4, 8), (4, 8)),                    # identical
            ((4, 4), (4, 5)),                    # zero-length interval ignored
            ((1, 2), (3, 4), (5, 6)),            # disjoint
        )
        for intervals in cases:
            with self.subTest(intervals=intervals):
                expected = reference_overlap(intervals)
                self.assertEqual(c.pending_overlap(list(intervals)), expected)
                self.assertEqual(c.pending_overlap(list(reversed(intervals))), expected)
        self.assertEqual(c.pending_overlap([(4, 7), (7, 8)]), 1)

    def test_row_order_does_not_change_the_report(self):
        p = queue_plan()
        p['Tq_ns'] = 30
        p['blocks'][0]['offered'].update({'b': offer('b', 1), 'c': offer('c', 5)})
        offers = p['blocks'][0]['offered']
        rows = {
            'a': row_of(offers['a'], [20, 30, 40, 50], dict(accepted=1, ready=2, queued=4, admitted=10)),
            'b': row_of(offers['b'], [19, 29, 39, 49], dict(accepted=2, ready=3, queued=5, admitted=9)),
            'c': row_of(offers['c'], [15, 25, 35, 45], dict(accepted=6, ready=7, admitted=8)),
        }
        forward = c.summarize(p, 0, 1, run_of(p, 0, 1, rows, peak=dict(Q=2, Bq=20), settled=60))
        reversed_rows = dict(reversed(list(rows.items())))
        backward = c.summarize(p, 0, 1, run_of(p, 0, 1, reversed_rows, peak=dict(Q=2, Bq=20), settled=60))
        self.assertEqual(forward['witness'], backward['witness'])
        self.assertEqual(forward['failures'], backward['failures'])
        self.assertEqual(forward['window_tokens'], backward['window_tokens'])
        # A younger direct claim overtakes older waiters: all claims are checked,
        # while the two queued rows also show genuine overlap.
        self.assertEqual(forward['witness']['queue']['admission_order'], 'violated')
        self.assertTrue(forward['witness']['queue']['contested'])

    def test_adjacent_pending_intervals_peak_at_one(self):
        p = queue_plan()
        offers = p['blocks'][0]['offered']
        offers['b'] = offer('b', 1)
        rows = {
            'a': row_of(offers['a'], [17, 27, 37, 47], dict(accepted=1, ready=2, queued=4, admitted=7)),
            'b': row_of(offers['b'], [18, 28, 38, 48], dict(accepted=2, ready=3, queued=7, admitted=8)),
        }
        check = c.summarize(p, 0, 1, run_of(p, 0, 1, rows, peak=dict(Q=1, Bq=20), settled=50))
        queue = check['witness']['queue']
        self.assertEqual(queue['max_pending_overlap'], 1)
        self.assertFalse(queue['contested'])
        self.assertEqual(queue['admission_order'], 'vacuous')
        self.assertEqual(check['failures'], [])

    def test_equal_claim_instants_report_unknown_order(self):
        p = queue_plan()
        offers = p['blocks'][0]['offered']
        offers['b'] = offer('b', 1)
        rows = {
            'a': row_of(offers['a'], [17, 27, 37, 47], dict(accepted=1, ready=2, queued=4, admitted=7)),
            'b': row_of(offers['b'], [18, 28, 38, 48], dict(accepted=2, ready=3, queued=5, admitted=7)),
        }
        check = c.summarize(p, 0, 1, run_of(p, 0, 1, rows, peak=dict(Q=2, Bq=20), settled=50))
        queue = check['witness']['queue']
        self.assertEqual(queue['max_pending_overlap'], 2)
        self.assertTrue(queue['contested'])
        self.assertEqual(queue['admission_order'], 'unknown')
        self.assertTrue(queue['admission_order_unknown'])
        self.assertEqual(check['failures'], [])

    def test_direct_claim_barges_an_older_waiter(self):
        p = queue_plan()
        offers = p['blocks'][0]['offered']
        offers['b'] = offer('b', 1)
        rows = {
            'a': row_of(offers['a'], [20, 30, 40, 50], dict(accepted=1, ready=2, queued=4, admitted=10)),
            'b': row_of(offers['b'], [16, 26, 36, 46], dict(accepted=3, ready=5, admitted=6)),
        }
        check = c.summarize(p, 0, 1, run_of(p, 0, 1, rows, peak=dict(Q=1, Bq=10), settled=51))
        queue = check['witness']['queue']
        self.assertEqual(queue['admission_order'], 'violated')
        self.assertFalse(queue['contested'])  # Overlap evidence is separate from order.
        self.assertIn('older still pending', ' '.join(check['failures']))


if __name__ == '__main__':
    unittest.main()
