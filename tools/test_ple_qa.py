"""Deterministic offline observations, not collected timings or storage metrics."""
import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

from ple_qa import evaluate, digest, run_key, drift, load


def fixture():
    pin = lambda label: digest(label)
    common = {k: pin(k) for k in (
        'binary', 'build', 'harness', 'weights', 'tokenizer_template', 'adapters',
        'context_rope', 'machine', 'runtime', 'topology', 'placement', 'power_load',
        'generation', 'backing', 'storage_path', 'ple_layout', 'quality', 'thinking',
        'speculation', 'tuner', 'sampling', 'correctness')}
    plan = dict(version=1, source='synthetic', identity=common,
                table=[64, 320], row_bytes=16, slots=2, ple_cap=128, io_bytes_cap=96,
                io_ops_cap=2, ttft_ns=100, gap_ns=100, row_p95_ns=60,
                min_latency_samples=2, gain_bps=500, drift_blocks=3,
                routes=['buffered', 'direct'], cells={})
    for cell, cache, workload in [('sparse', 'cold', 'sparse_decode'),
                                   ('batch', 'warm', 'batched_prefill')]:
        offers = [dict(id=i, at_ns=0, input=pin([cell, i]), prompt_n=4, output_n=2,
                       cancel_ns=None, tokens=[i+1, i+2]) for i in range(2)]
        plan['cells'][cell] = dict(cache=cache, workload=workload, cache_recipe=pin(cache),
                                   trace=pin(cell), offers=offers, seeds=[1, 2, 3, 4])
    cuts = []
    for cell, spec in sorted(plan['cells'].items()):
        for i, seed in enumerate(spec['seeds']):
            for route in plan['routes'][::1 if i % 2 == 0 else -1]:
                direct = route == 'direct'
                end = 110 if direct else 130
                first = 80 if direct else 90
                requests = [dict(id=o['id'], submitted_ns=10, first_event_ns=11,
                                 first_thinking_ns=None, fresh=4, matched=0, restored=0,
                                 terminal_ns=end, status='complete', reason=None, slot=o['id'], epoch=1,
                                 tokens=[[token, t-1, t] for token,t in zip(o['tokens'], [first, end-1])])
                            for o in spec['offers']]
                attempts = [dict(path='buffered', kind='data', off=64, issued=64, returned=64)]
                if direct:
                    attempts.insert(0, dict(path='direct', kind='data', off=64, issued=64, returned=8))
                flights = [dict(id=0, role='prefetch', span=[64, 112], start_ns=25,
                                end_ns=49, outcome='ok', actual='buffered',
                                fallback='short_direct' if direct else None, reads=attempts)]
                rows = [dict(id=i, req=i%2, span=[64 + 16*(i//2),80 + 16*(i//2)],
                             start_ns=start, end_ns=finish, lookup=lookup, flight=0, status='ok')
                        for i, (start,finish,lookup) in enumerate([(30,49,'join'),(32,49,'join'),
                                                                   (50,51,'hit'),(55,56,'hit')])]
                flights.append(dict(id=1, role='demand', span=[128,144], start_ns=57,
                                    end_ns=65, outcome='ok', actual=route, fallback=None,
                                    reads=[dict(path=route,kind='data',off=128,issued=16,returned=16)]))
                rows.append(dict(id=4, req=0, span=[128,144], start_ns=57, end_ns=65,
                                 lookup='miss', flight=1, status='ok'))
                cuts.append(dict(cell=cell, block=i, route=route, plan=digest(plan),
                                 identity=copy.deepcopy(common), cache_check=pin([cell,i,'cache',route]),
                                 ben_key=run_key(plan, cell, i, route), attempt=None, review=None,
                                 checks={k:True for k in ('row_parity','graph_parity','charge_trace_complete',
                                                          'sparse_restart','no_whole_table_or_shard',
                                                          'cache_state_observed','offered_trace_matches')},
                                 process_ns=0, listen_ns=10, ready_ns=25, end_ns=end,
                                 cpu_ns=end*2, evictions=1, requests=requests, flights=flights, rows=rows,
                                 charges=[[0,0,0,0,0,0,0,0,0,0,0],
                                          [25,16,16,16,32,8,8,0,0,64,1],
                                          [end,0,0,0,0,0,0,0,0,0,0]], device=None, residency=None,
                                 open_io=dict(before_first_commit=first-1,ple_index=15,ple_data=80+8*direct,
                                              ple_proof=0,non_ple_other=1200,non_ple_snapshot_peak=1024)))
    return plan, cuts


class OfflineQA(unittest.TestCase):
    def reject(self, pattern, edit):
        p, r = fixture()
        edit(p, r)
        with self.assertRaisesRegex(ValueError, pattern):
            evaluate(p, r)

    def test_synthetic_math_never_qualifies(self):
        plan, cuts = fixture()
        out = evaluate(plan, cuts)
        s = out['cells']['batch']
        self.assertEqual(s['arithmetic_candidate'], 'direct')
        self.assertIsNone(s['winner'])
        self.assertEqual(s['qualification'], 'unqualified')
        self.assertIsNone(s['verified_safe_fallback'])
        direct = s['runs'][1]
        self.assertEqual(direct['committed'], 4)
        self.assertEqual(direct['logical_requested_bytes'], 80)
        self.assertEqual(direct['read_returned_bytes'], 88)
        self.assertEqual(direct['prefetch_useful_bytes'], 32)
        self.assertEqual(direct['prefetch_wasted_read_bytes'], 40)
        self.assertEqual(direct['shared_hot_hits'], 2)
        self.assertEqual(direct['peak_ple_bytes'], 96)
        self.assertIsNone(direct['device_bytes'])
        self.assertIsNone(direct['linux_rss'])

    def test_reject_incompatible_or_incomplete(self):
        self.reject('identity', lambda p,r:r[1]['identity'].update(storage_path='other'))
        self.reject('plan', lambda p,r:r[1].update(plan='bad'))
        self.reject('BEN key', lambda p,r:r[1].update(ben_key='bad'))
        self.reject('pair', lambda p,r:r.reverse())
        self.reject('pair', lambda p,r:r.pop())
        self.reject('first output', lambda p,r:r[1]['requests'][0].update(first_event_ns=90))
        self.reject('oracle', lambda p,r:r[1]['requests'][0]['tokens'][0].__setitem__(0,17))
        self.reject('peak PLE', lambda p,r:r[1]['charges'][1].__setitem__(4,80))
        self.reject('peak I/O', lambda p,r:r[1]['charges'][1].__setitem__(9,97))
        self.reject('startup', lambda p,r:r[1].update(ready_ns=999))
        self.reject('first committed', lambda p,r:r[1]['open_io'].update(before_first_commit=0))
        self.reject('slot epoch', lambda p,r:r[1]['requests'][0].update(slot=1))
        self.reject('residency', lambda p,r:r[1].update(residency={'source':'mmap_length'}))
        self.reject('flight', lambda p,r:r[1]['flights'].append(copy.deepcopy(r[1]['flights'][0])))
        self.reject('device', lambda p,r:r[1].update(device={'source':'mmap_length','bytes':72}))
        self.reject('synthetic', lambda p,r:r[1].update(attempt=9))
        self.reject('fallback', lambda p,r:r[1]['flights'][0].update(fallback=None))
        self.reject('over-return', lambda p,r:r[1]['flights'][0]['reads'][0].update(returned=65))
        self.reject('same generation', lambda p,r:r[1]['flights'][0].update(span=[32,112]))
        self.reject('unissued', lambda p,r:r[1]['rows'][0].update(flight=900))

    def test_latency_overrules_and_noise_is_inconclusive(self):
        p,r = fixture()
        r[1]['requests'][0]['tokens'][0][2] = 29  # 80 ns content gap > test budget below
        r[1]['requests'][0]['tokens'][0][1] = 28
        r[1]['open_io']['before_first_commit'] = 28
        p['gap_ns'] = 60
        repin(p,r)
        self.assertEqual(evaluate(p,r)['cells']['batch']['arithmetic_candidate'], 'buffered')
        p,r = fixture()
        p['gain_bps'] = 5000
        repin(p,r)
        self.assertIsNone(evaluate(p,r)['cells']['sparse']['arithmetic_candidate'])

    def test_declared_direct_without_direct_delivery_is_not_comparison(self):
        p,r = fixture()
        for run in r:
            if run['route'] == 'direct':
                demand = run['flights'][1]
                demand.update(actual='buffered', fallback='unaligned_edge')
                demand['reads'][0]['path'] = 'buffered'
        self.assertIsNone(evaluate(p,r)['cells']['batch']['arithmetic_candidate'])

    def test_mmap_does_not_infer_device_read_or_waste(self):
        p,r = fixture()
        p['routes'][1] = 'mmap'
        for run in r:
            if run['route'] == 'direct':
                run['route'] = 'mmap'
                for flight in run['flights']:
                    flight.update(actual='mmap', fallback=None, reads=[])
        repin(p,r)
        mmap = evaluate(p,r)['cells']['batch']['runs'][1]
        self.assertIsNone(mmap['device_bytes'])
        self.assertIsNone(mmap['explicit_read_amplification'])
        self.assertIsNone(mmap['prefetch_wasted_read_bytes'])
        self.assertEqual(mmap['read_returned_bytes'], 0)  # only explicit returns

    def test_pins_and_duplicate_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'evidence.json'
            blob = b'{"run":0,"run":1}'
            path.write_bytes(blob)
            with self.assertRaisesRegex(ValueError, 'file digest'):
                load(path, '0'*64)
            with self.assertRaisesRegex(ValueError, 'duplicate JSON field'):
                load(path, hashlib.sha256(blob).hexdigest())

    def test_rows_swapped_between_requests_reject_even_when_aggregate_is_equal(self):
        def swap(p, runs):
            a, b = runs[1]['rows'][0], runs[1]['rows'][3]
            a['span'], b['span'] = b['span'], a['span']
        self.reject('per-request packed row demands', swap)

    def test_repeat_prefetch_run_coverage_is_distinct_but_waste_is_per_fill(self):
        p,r = fixture()
        for run in r:
            run['flights'].append(dict(id=2, role='prefetch', span=[64,96], start_ns=66,
                                       end_ns=68, outcome='ok', actual=run['route'], fallback=None,
                                       reads=[dict(path=run['route'],kind='data',off=64,issued=32,returned=32)]))
            run['rows'].append(dict(id=5,req=0,span=[64,80],start_ns=68,end_ns=69,
                                    lookup='hit',flight=2,status='ok'))
        direct = evaluate(p,r)['cells']['batch']['runs'][1]
        self.assertEqual(direct['prefetch_useful_bytes'],32)
        self.assertEqual(direct['prefetch_useful_bytes_per_fill_sum'],48)
        self.assertEqual(direct['prefetch_wasted_read_bytes'],56)

    def test_half_open_destinations_may_exchange_at_one_timestamp(self):
        from ple_qa_trace import check_fill_destination_floor
        a = dict(actual='buffered', span=[0, 64], start_ns=1, end_ns=2)
        b = dict(actual='direct', span=[0, 64], start_ns=2, end_ns=3)
        mapped = dict(actual='mmap', span=[0, 10000], start_ns=1, end_ns=3)
        charge = lambda t, n: [t, n] + [0]*9
        samples = [charge(0,0), charge(1,64), charge(2,0), charge(2,64), charge(3,0)]
        self.assertEqual(check_fill_destination_floor([a,b,mapped], samples), 64)
        b['start_ns'] = 1
        with self.assertRaisesRegex(ValueError, 'destination floor'):
            check_fill_destination_floor([a,b,mapped], samples)

    def test_drift_is_block_level_and_resets_on_mismatch(self):
        self.assertFalse(drift([True, True, None, True], 3))
        self.assertFalse(drift([False, True, False], 3))
        self.assertTrue(drift([False, True, True, True], 3))


def repin(plan, cuts):
    for r in cuts:
        r.update(plan=digest(plan), ben_key=run_key(plan,r['cell'],r['block'],r['route']))
