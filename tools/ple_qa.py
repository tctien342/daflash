#!/usr/bin/env python3
"""Replay matched PLE evidence exports. This never selects a runtime route."""
import argparse
import hashlib
import json
import statistics
import sys
from fractions import Fraction
from pathlib import Path

from bench import canonical, manifest_key, unique_object
from ple_qa_trace import clock, fields, index, peaks, physical, reads, requests, require, sha, uint

IDENTITY = '''binary build harness weights tokenizer_template adapters context_rope machine runtime
              topology placement power_load generation backing storage_path ple_layout quality thinking
              speculation tuner sampling correctness'''
CHECKS = '''row_parity graph_parity charge_trace_complete sparse_restart no_whole_table_or_shard
            cache_state_observed offered_trace_matches'''


def digest(obj):
    return hashlib.sha256(canonical(obj).encode('utf-8')).hexdigest()


def run_key(plan, cell, block, route):
    i = plan['identity']
    c = plan['cells'][cell]
    return manifest_key(dict(
        schema=1,
        engine={k:i[k] for k in ('binary','build','harness')},
        model={k:i[k] for k in ('weights','tokenizer_template','adapters','context_rope')},
        environment={k:i[k] for k in ('machine','runtime','topology','placement','power_load')},
        workload=dict(corpus=digest(c['offers']), route=route, arrival=c['trace'], slots=plan['slots'],
                      output_limit=max(o['output_n'] for o in c['offers']), sampling=i['sampling']),
        policy=dict(quality=i['quality'], thinking=i['thinking'], speculation=i['speculation'],
                    cache=c['cache_recipe'], tuner=i['tuner']),
        trial=dict(kind='simulation' if plan['source']=='synthetic' else 'hardware',
                   protocol=digest([plan,cell]), replicate=block+1, seed=c['seeds'][block])))


def check_plan(plan):
    fields(plan, 'version source identity table row_bytes slots ple_cap io_bytes_cap io_ops_cap ttft_ns '
           'gap_ns row_p95_ns min_latency_samples gain_bps drift_blocks routes cells', 'plan')
    require(uint(plan['version']) and plan['version'] == 1
            and plan['source'] in ('synthetic', 'captured'), 'plan version or source')
    fields(plan['identity'], IDENTITY, 'plan identity')
    require(all(map(sha, plan['identity'].values())), 'plan identity requires SHA-256 pins')
    for k in ('row_bytes','slots','ple_cap','io_bytes_cap','io_ops_cap','ttft_ns','gap_ns',
              'row_p95_ns','min_latency_samples','gain_bps','drift_blocks'):
        require(uint(plan[k]) and plan[k] > 0, f'invalid plan {k}')
    require(plan['slots'] >= 2 and plan['drift_blocks'] >= 3 and plan['gain_bps'] <= 10000,
            'invalid plan slots, drift, or gain')
    if plan['source'] == 'captured':
        require(plan['min_latency_samples'] >= 100, 'captured tail sample minimum is 100 per run')
    t = plan['table']
    require(isinstance(t,list) and len(t) == 2 and clock(*t), 'plan table range')
    require(plan['row_bytes'] <= plan['ple_cap'] < t[1]-t[0]
            and (t[1]-t[0]) % plan['row_bytes'] == 0, 'PLE cap or layout invalid')
    routes = plan['routes']
    require(isinstance(routes,list) and len(routes) == 2 and routes[0] != routes[1]
            and all(r in ('buffered','direct','mmap') for r in routes), 'expected two distinct routes')
    require(isinstance(plan['cells'],dict) and plan['cells'], 'cells required')
    primary = set()
    for c in plan['cells'].values():
        fields(c, 'cache workload cache_recipe trace offers seeds', 'cell')
        require(c['cache'] in ('cold','warm') and c['workload'] in ('sparse_decode','batched_prefill')
                and sha(c['cache_recipe']) and sha(c['trace']), 'cache or workload cell')
        primary.add((c['cache'], c['workload']))
        seeds = c['seeds']
        require(isinstance(seeds,list) and len(seeds) >= 4 and len(seeds)%2 == 0
                and all(map(uint,seeds)) and len(set(seeds)) == len(seeds), 'balanced AB/BA seeds')
        offers = index(c['offers'], 'offer', 'at_ns input prompt_n output_n cancel_ns tokens')
        require(len(offers) >= plan['slots'], 'insufficient offered concurrency')
        for o in offers.values():
            require(sha(o['input']) and all(uint(o[k]) for k in ('at_ns','prompt_n','output_n'))
                    and o['prompt_n'] > 0 and o['output_n'] > 0
                    and (o['cancel_ns'] is None or uint(o['cancel_ns'])), 'invalid offer')
            require(isinstance(o['tokens'],list) and len(o['tokens']) == o['output_n']
                    and all(map(uint,o['tokens'])), 'oracle must cover the exact offered output count')
        require(min(o['at_ns'] for o in offers.values()) == 0, 'first offer must have zero offset')
    require({('cold','sparse_decode'),('warm','batched_prefill')} <= primary, 'missing primary cells')


def check_run(plan, run, cell, idx, route):
    fields(run, '''cell block route plan identity cache_check ben_key attempt review checks process_ns listen_ns
                   ready_ns end_ns cpu_ns evictions requests flights rows charges device residency open_io''', 'run')
    require(run['cell'] == cell and uint(run['block']) and run['block'] == idx
            and run['route'] == route, 'pair order, block, or route mismatch')
    require(run['plan'] == digest(plan), 'run plan pin mismatch')
    require(run['identity'] == plan['identity'] and sha(run['cache_check']), 'run identity or cache proof mismatch')
    require(run['ben_key'] == run_key(plan,cell,idx,route), 'BEN key mismatch')
    if plan['source'] == 'synthetic':
        require(run['attempt'] is None and run['review'] is None, 'synthetic evidence cannot have a BEN attempt')
    else:
        require(uint(run['attempt']) and run['attempt'] > 0 and sha(run['review']), 'missing BEN attempt or audit reference')
    fields(run['checks'], CHECKS, 'evidence checks')
    require(all(v is True for v in run['checks'].values()), 'one or more validity checks failed')
    require(clock(run['process_ns'], run['listen_ns'], run['ready_ns'], run['end_ns'])
            and uint(run['cpu_ns']) and uint(run['evictions']), 'startup clock or cost')
    cfg = plan['cells'][cell]
    offers = {o['id']:o for o in cfg['offers']}
    reqs, report = requests(run, offers)
    by_slot = {}
    for r in reqs.values():
        require(uint(r['slot']) and r['slot'] < plan['slots'] and uint(r['epoch']), 'slot or epoch missing')
        by_slot.setdefault(r['slot'], []).append((r['submitted_ns'],r['terminal_ns'],r['epoch']))
    for history in by_slot.values():
        history.sort()
        require(all(a[2] < b[2] and a[1] <= b[0] for a,b in zip(history,history[1:])), 'slot epoch overlap or reuse')
    report.update(reads(run, plan, reqs))
    report.update(peaks(run, plan))
    report.update(physical(run, plan))
    startup = run['open_io']
    fields(startup, 'before_first_commit ple_index ple_data ple_proof non_ple_other non_ple_snapshot_peak', 'open I/O')
    require(all(uint(v) for v in startup.values()), 'open I/O counters invalid')
    first_commit = min((t[1] for r in reqs.values() for t in r['tokens']), default=None)
    require(first_commit is None or startup['before_first_commit'] == first_commit,
            'open I/O must cover process start through first committed output')
    report.update(route=route, ben_key=run['ben_key'], attempt=run['attempt'], block=idx,
                  cache_check=run['cache_check'], review=run['review'],
                  open_io=startup, cpu_ns=run['cpu_ns'], evictions=run['evictions'],
                  process_to_listen_ns=run['listen_ns']-run['process_ns'],
                  process_to_ready_ns=run['ready_ns']-run['process_ns'],
                  committed_toks_s=round(Fraction(report['committed']*10**9,report['wall_ns']),6))
    # JSON carries a display number only; all decisions below use integer/rational arithmetic.
    report['committed_toks_s'] = float(report['committed_toks_s'])
    return report


def compare(plan, left, right):
    routes = plan['routes']
    minimum = plan['min_latency_samples']
    stable = [all(r['statuses']['failed'] == 0 and r['committed'] > 0
                  and r['ttft_count'] >= minimum and r['gap_count'] >= minimum
                  and r['row_wait_count'] >= minimum and r['ttft_max_ns'] <= plan['ttft_ns']
                  and r['gap_max_ns'] <= plan['gap_ns'] and r['row_p95_ns'] <= plan['row_p95_ns']
                  and r['row_delivered_by_path'][route] > 0 for r in runs)
              for route, runs in zip(routes, (left,right))]
    require(all(a['demand_rows_sha256'] == b['demand_rows_sha256'] for a,b in zip(left,right)),
            'paired per-request packed row demands mismatch')
    comparable = all(a['statuses'] == b['statuses'] and all(
        (u['id'],u['status'],u['reason'],u['committed'],u['returned'],u['fresh'],u['matched'],u['restored']) ==
        (v['id'],v['status'],v['reason'],v['committed'],v['returned'],v['fresh'],v['matched'],v['restored'])
        for u,v in zip(sorted(a['requests'],key=lambda x:x['id']),sorted(b['requests'],key=lambda x:x['id'])))
                     for a,b in zip(left,right))
    rates = [[Fraction(r['committed'],r['wall_ns']) for r in runs] for runs in (left,right)]
    diffs = [10000*(b/a-1) for a,b in zip(*rates) if a and b]
    candidate = None
    if comparable and any(stable):
        if stable.count(True) == 1:
            # A failed latency constraint is not a throughput superiority claim.
            # If the peer never exercised the claimed path, there was no A/B in the first place.
            if all(r['row_delivered_by_path'][route] > 0 for route,runs in zip(routes,(left,right)) for r in runs):
                candidate = routes[stable.index(True)]
        else:
            for i in (0,1):
                if all(a >= b*(10000+plan['gain_bps'])/10000 for a,b in zip(rates[i],rates[1-i])):
                    candidate = routes[i]
    return dict(arithmetic_candidate=candidate, matched_work=comparable,
                constraints=dict(zip(routes,stable)), paired_b_over_a_bps=[float(x) for x in diffs],
                b_over_a_median_bps=float(statistics.median(diffs)) if diffs else None,
                b_over_a_range_bps=[float(min(diffs)),float(max(diffs))] if diffs else None,
                # External gate reviewers verify attested provenance/capability independently.
                winner=None, verified_safe_fallback=None, qualification='unqualified')


def evaluate(plan, bundle):
    check_plan(plan)
    require(isinstance(bundle,list) and len(bundle) == sum(2*len(c['seeds']) for c in plan['cells'].values()),
            'pair missing or extra records')
    out = {}
    device_artifacts, rss_artifacts = set(), set()
    cursor = 0
    routes = plan['routes']
    for cell,c in sorted(plan['cells'].items()):
        runs = []
        by_route = {route:[] for route in routes}
        for idx in range(len(c['seeds'])):
            for route in routes[::1 if idx%2 == 0 else -1]:
                r = check_run(plan,bundle[cursor],cell,idx,route)
                if r['device_counter'] is not None:
                    device_artifacts.add(r['device_counter']['artifact'])
                if r['linux_rss'] is not None:
                    rss_artifacts.add(r['linux_rss']['artifact'])
                runs.append(r)
                by_route[route].append(r)
                cursor += 1
        out[cell] = compare(plan, *(by_route[route] for route in routes))
        out[cell]['runs'] = runs
    require(device_artifacts.isdisjoint(rss_artifacts), 'device and residency require distinct raw artifacts')
    return dict(protocol='disk-ple-qa-v1-hardened', source=plan['source'], plan_sha256=digest(plan),
                trace_sha256=digest(bundle), cells=out, gate='open')


def drift(blocks, threshold):
    """Input True for breached comparable blocks, False for stable, None for unmatched."""
    require(uint(threshold) and threshold >= 3, 'drift threshold')
    streak = 0
    for flag in blocks:
        require(flag is None or type(flag) is bool, 'invalid drift block')
        streak = streak+1 if flag is True else 0
    return streak >= threshold


def load(path, pin):
    payload = Path(path).read_bytes()
    require(sha(pin) and hashlib.sha256(payload).hexdigest() == pin, f'file digest mismatch: {path}')
    return json.loads(payload, object_pairs_hook=unique_object, parse_constant=lambda x: reject_constant(x))


def reject_constant(token):
    raise ValueError(f'invalid JSON number: {token}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('plan')
    p.add_argument('trace')
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--trace-sha256', required=True)
    a = p.parse_args(argv)
    try:
        out = evaluate(load(a.plan,a.plan_sha256), load(a.trace,a.trace_sha256))
    except (ValueError, OSError, TypeError, RecursionError, UnicodeError) as e:
        print(f'PLE QA rejected: {e}', file=sys.stderr)
        return 2
    out.update(plan_file_sha256=a.plan_sha256, trace_file_sha256=a.trace_sha256)
    print(canonical(out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
