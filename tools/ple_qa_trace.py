"""Validate and summarize PLE event exports; no ownership or collection here."""
from collections import Counter, defaultdict
from hashlib import sha256

from bench import canonical


def require(ok, context):
    if not ok:
        raise ValueError(context)


def fields(obj, names, context):
    require(isinstance(obj, dict) and set(obj) == set(names.split()), f'{context}: fields')


def uint(n):
    return type(n) is int and 0 <= n < (1 << 64)


def sha(s):
    return (isinstance(s, str) and len(s) == 64
            and all(c in '0123456789abcdef' for c in s))


def clock(*points):
    return all(map(uint, points)) and all(a <= b for a, b in zip(points, points[1:]))


def ordered_list(seq, context):
    require(isinstance(seq, list), f'{context}: list')
    return seq


def span(s, table):
    require(isinstance(s, list) and len(s) == 2 and s[0] != s[1]
            and clock(table[0], *s, table[1]), 'range is outside same generation PLE table')
    return tuple(s)


def index(seq, context, fieldspec):
    result = {}
    for item in ordered_list(seq, context):
        fields(item, fieldspec + ' id', context)
        key = item['id']
        require(uint(key) and key not in result, f'{context}: non-unique or invalid ID')
        result[key] = item
    return result


def p95(values):
    return sorted(values)[(95*len(values) + 99)//100 - 1] if values else None


def union_size(spans):
    last = total = 0
    for start, end in sorted(spans):
        total += max(0, end - max(start, last))
        last = max(last, end)
    return total


def requests(run, offers):
    reqs = index(run['requests'], 'request', 'submitted_ns first_event_ns first_thinking_ns '
                 'fresh matched restored terminal_ns status reason slot epoch tokens')
    require(set(reqs) == set(offers), 'offered requests do not match')
    require(all(uint(r['submitted_ns']) for r in reqs.values()), 'invalid submitted time')
    first_submit = min(r['submitted_ns'] for r in reqs.values())
    require(run['listen_ns'] == first_submit,
            'startup request must arrive when listener opens')
    committed = delivered = 0
    statuses = dict(complete=0, canceled=0, failed=0)
    ttft, gaps, first_events, thinking, by_request = [], [], [], [], []
    for rid, obs in reqs.items():
        offer = offers[rid]
        submit, terminal = obs['submitted_ns'], obs['terminal_ns']
        require(clock(first_submit, submit, terminal, run['end_ns'])
                and submit == first_submit + offer['at_ns'], 'offered arrival or terminal mismatch')
        require(all(uint(obs[k]) for k in ('fresh', 'matched', 'restored'))
                and obs['restored'] <= obs['matched'] <= offer['prompt_n']
                and obs['fresh'] + obs['restored'] <= offer['prompt_n'], 'invalid prefill accounting')
        status = obs['status']
        require(isinstance(status, str) and status in statuses, 'request terminal status')
        reason = obs['reason']
        require((status == 'complete' and reason is None) or
                (status != 'complete' and isinstance(reason,str) and reason.strip()), 'terminal reason')
        statuses[status] += 1
        cancel_ns = offer['cancel_ns']
        if status == 'canceled':
            require(cancel_ns is not None and submit + cancel_ns <= terminal, 'unplanned cancellation')
        event, thought = obs['first_event_ns'], obs['first_thinking_ns']
        if event is not None:
            require(clock(submit, event, terminal), 'first protocol event timestamp')
            first_events.append(event - submit)
        if thought is not None:
            require(event is not None and clock(event, thought, terminal), 'first thinking timestamp')
            thinking.append(thought - submit)
        tokens = ordered_list(obs['tokens'], 'tokens')
        require(len(tokens) <= offer['output_n'] and len(tokens) <= len(offer['tokens']), 'oracle token count')
        previous_commit = submit
        previous_delivery = None
        request_delivered = 0
        for i, token in enumerate(tokens):
            require(isinstance(token, list) and len(token) == 3, 'token shape')
            tok, commit, delivery = token
            require(uint(tok) and tok == offer['tokens'][i], 'incorrect token oracle')
            require(clock(max(run['ready_ns'], previous_commit), commit, terminal)
                    and (cancel_ns is None or commit < submit + cancel_ns), 'commit after cancel or out of order')
            previous_commit = commit
            if delivery is not None:
                require(i == request_delivered and event is not None
                        and clock(max(event, commit, previous_delivery or submit), delivery, terminal)
                        and (cancel_ns is None or delivery < submit + cancel_ns), 'invalid first output or content delivery')
                if previous_delivery is None:
                    ttft.append(delivery - submit)
                else:
                    gaps.append(delivery - previous_delivery)
                previous_delivery = delivery
                request_delivered += 1
        if status == 'complete':
            require(request_delivered == len(tokens) == len(offer['tokens']) > 0
                    and obs['fresh'] + obs['restored'] == offer['prompt_n'], 'incomplete success')
        elif status == 'canceled':
            require(all(t[2] is not None for t in tokens), 'undelivered canceled output: incomparable')
        committed += len(tokens)
        delivered += request_delivered
        by_request.append(dict(id=rid, status=status, reason=reason, committed=len(tokens), returned=request_delivered,
                               prompt_n=offer['prompt_n'], fresh=obs['fresh'], matched=obs['matched'],
                               restored=obs['restored'], elapsed_ns=terminal - submit,
                               committed_toks_s=len(tokens)*10**9/(terminal-submit) if terminal > submit else None))
    # Exactly the common workload lifecycle, excluding warmup and post-work drain.
    last_terminal = max(r['terminal_ns'] for r in reqs.values())
    elapsed = last_terminal - first_submit
    require(elapsed > 0, 'empty measurement window')
    return reqs, dict(committed=committed, returned=delivered, wall_ns=elapsed, statuses=statuses,
                      requests=by_request, ttft_count=len(ttft), gap_count=len(gaps),
                      ttft_p95_ns=p95(ttft), gap_p95_ns=p95(gaps),
                      ttft_max_ns=max(ttft, default=None), gap_max_ns=max(gaps, default=None),
                      process_to_first_output_ns=min((r['tokens'][0][2]-run['process_ns']
                          for r in reqs.values() if r['tokens'] and r['tokens'][0][2] is not None), default=None),
                      first_event_p95_ns=p95(first_events), first_thinking_p95_ns=p95(thinking))


def reads(run, plan, reqs):
    table = plan['table']
    flights = index(run['flights'], 'flight', 'role span start_ns end_ns outcome actual fallback reads')
    rows = index(run['rows'], 'row', 'req span start_ns end_ns lookup flight status')
    uses = {fid: [] for fid in flights}
    demand_slots = {fid: set() for fid in flights}
    issued = {p: dict(data=0, proof=0) for p in ('buffered', 'direct')}
    fetched = {p: dict(data=0, proof=0) for p in issued}
    fetched_by_fid = {}
    actual_counts = {p: 0 for p in (*issued, 'mmap')}
    successful_paths = actual_counts.copy()
    row_delivered_by_path = actual_counts.copy()
    fallbacks = 0
    for fid, f in flights.items():
        start, end = span(f['span'], table)
        require(clock(run['process_ns'], f['start_ns'], f['end_ns'], run['end_ns']), 'flight clock')
        require(f['role'] in ('demand', 'prefetch') and f['outcome'] in ('ok', 'failed', 'canceled'), 'flight type')
        actual = f['actual']
        require(actual in actual_counts, 'unknown actual route')
        actual_counts[actual] += 1
        successful_paths[actual] += int(f['outcome'] == 'ok')
        require((run['route'] == actual and f['fallback'] is None)
                or (run['route'] == 'direct' and actual == 'buffered'
                    and f['fallback'] in ('short_direct', 'unsupported_direct', 'unaligned_edge')),
                'fallback is absent or incompatible')
        fallbacks += int(f['fallback'] is not None)
        returned_extents = []
        complete_data_reads = set()
        pulled = 0
        has_short = False
        for read in ordered_list(f['reads'], 'read attempts'):
            fields(read, 'path kind off issued returned', 'read attempt')
            path, kind, off, n, got = (read[k] for k in ('path','kind','off','issued','returned'))
            require(path in (run['route'], actual, 'buffered') and path in issued
                    and kind in ('data', 'proof'), 'unissued path/read kind')
            require(clock(0, got, n, plan['io_bytes_cap']) and n > 0 and uint(off)
                    and uint(off+n), 'read over-return or invalid issued range')
            if kind == 'data':
                require(actual != 'mmap' and (path == actual or path == 'direct'), 'unissued data path')
                # Each complete DATA extent is materialized at most once per path
                # within one flight. Short reads and alternate-path retries are distinct.
                if got == n:
                    sig = (path, off, n)
                    require(sig not in complete_data_reads, 'duplicate complete data return in one flight')
                    complete_data_reads.add(sig)
                if path == actual and got:
                    returned_extents.append((max(off, start), min(off+got, end)))
                has_short |= path == 'direct' and 0 < got < n
            issued[path][kind] += n
            fetched[path][kind] += got
            pulled += got
        if f['fallback'] == 'short_direct':
            require(has_short, 'short direct fallback without short return')
        if f['outcome'] == 'ok' and actual != 'mmap':
            require(union_size((a,b) for a,b in returned_extents if a < b) == end-start,
                    'successful flight without exact returned range')
        fetched_by_fid[fid] = pulled
    logical = delivered = shared_hits = 0
    demand = defaultdict(Counter)
    waits, counts = [], dict(miss=0, join=0, hit=0, denied=0)
    for r in sorted(rows.values(), key=lambda o: (o['start_ns'], o['id']) if uint(o['start_ns']) else (-1,0)):
        a,b = span(r['span'], table)
        n = b-a
        require((a-table[0]) % plan['row_bytes'] == n % plan['row_bytes'] == 0, 'not a packed row span')
        require(uint(r['req']) and r['req'] in reqs, 'unknown row request')
        req = reqs[r['req']]
        require(clock(req['submitted_ns'], r['start_ns'], r['end_ns'], req['terminal_ns']), 'row lifetime')
        lookup, status, fid = r['lookup'], r['status'], r['flight']
        require(lookup in counts and status in ('ok','failed','canceled'), 'invalid row lookup or status')
        counts[lookup] += 1
        logical += n
        # Half-open boundary deltas encode a multiset without expanding large spans.
        demand[r['req']][a] += 1
        demand[r['req']][b] -= 1
        waits.append(r['end_ns']-r['start_ns'])
        if lookup == 'denied':
            require(fid is None and status != 'ok', 'denied row was published')
            continue
        require(uint(fid) and fid in flights, 'row references unissued flight')
        f = flights[fid]
        require(clock(f['span'][0], a, b, f['span'][1]), 'row outside flight')
        if lookup == 'hit':
            require(f['outcome'] == 'ok' and f['end_ns'] <= r['start_ns'], 'hit before fill')
        if lookup == 'join':
            require(f['start_ns'] <= r['start_ns'] <= f['end_ns'], 'join outside flight')
        if lookup == 'miss':
            require(f['role'] == 'demand' and r['start_ns'] <= f['start_ns'], 'miss has no matching demand flight')
        if status == 'ok':
            require(f['outcome'] == 'ok' and f['end_ns'] <= r['end_ns'], 'row published before flight completion')
            delivered += n
            row_delivered_by_path[f['actual']] += n
            shared_hits += int(lookup == 'hit' and bool(demand_slots[fid] - {req['slot']}))
            demand_slots[fid].add(req['slot'])
            uses[fid].append((a,b))
    prefetch_used = prefetch_wasted = 0
    prefetch_ranges = []
    mmap_prefetch = False
    for fid, f in flights.items():
        if f['role'] == 'prefetch':
            unique = union_size(uses[fid])
            prefetch_ranges.extend(uses[fid])
            prefetch_used += unique
            if f['actual'] == 'mmap':
                mmap_prefetch = True  # page-cache/refault traffic not observed here
            else:
                require(unique <= fetched_by_fid[fid], 'useful bytes exceed fetched')
                prefetch_wasted += fetched_by_fid[fid] - unique
    total_reads = sum(sum(p.values()) for p in fetched.values())
    demand_pin = sha256(canonical(sorted((rid, sorted((k,v) for k,v in endpoints.items() if v))
                                         for rid,endpoints in demand.items())).encode('utf-8')).hexdigest()
    return dict(logical_requested_bytes=logical, logical_delivered_bytes=delivered,
                demand_rows_sha256=demand_pin, row_delivered_by_path=row_delivered_by_path,
                read_issued=issued, read_returned=fetched, read_returned_bytes=total_reads,
                explicit_read_amplification=total_reads/logical if logical and not actual_counts['mmap'] else None,
                actual_paths=actual_counts, successful_paths=successful_paths,
                fallback_flights=fallbacks, lookups=counts,
                shared_hot_hits=shared_hits, prefetch_useful_bytes=union_size(prefetch_ranges),
                prefetch_useful_bytes_per_fill_sum=prefetch_used,
                prefetch_wasted_read_bytes=None if mmap_prefetch else prefetch_wasted,
                row_p95_ns=p95(waits), row_wait_count=len(waits))


def peaks(run, plan):
    # Single producer emits consecutive snapshots at every ledger transition, before allocation.
    samples = ordered_list(run['charges'], 'charge samples')
    require(len(samples) >= 2, 'missing charge peaks')
    prev = run['process_ns']
    peak = io_bytes = io_ops = 0
    for sample in samples:
        require(isinstance(sample, list) and len(sample) == 11 and all(map(uint, sample)), 'charge sample shape')
        t, *b, inflight, ops = sample
        require(clock(prev, t, run['end_ns']), 'charge sample clock')
        require(sum(b) <= plan['ple_cap'], 'peak PLE budget exceeded')
        require(inflight <= plan['io_bytes_cap'] and ops <= plan['io_ops_cap'], 'peak I/O budget exceeded')
        peak, io_bytes, io_ops = max(peak,sum(b)), max(io_bytes,inflight), max(io_ops,ops)
        prev = t
    require(samples[0] == [run['process_ns']]+[0]*10 and samples[-1] == [run['end_ns']]+[0]*10,
            'missing clean start or final drain')
    destination_floor = check_fill_destination_floor(run['flights'], samples)
    return dict(peak_ple_bytes=peak, ple_cap=plan['ple_cap'],
                explicit_fill_destination_floor_bytes=destination_floor, peak_io_bytes=io_bytes,
                peak_io_ops=io_ops, io_bytes_cap=plan['io_bytes_cap'], io_ops_cap=plan['io_ops_cap'])


def check_fill_destination_floor(flights, samples):
    """The supported explicit-fill producer holds a dedicated packed destination.

    The span size is a lower bound for that allocation, not for staging, proof
    bytes, cache leases, physical I/O, or a file-mapped extent. The run's
    snapshots are post-transition; intervals are half-open.
    """
    deltas = Counter()
    for f in flights:  # already checked by reads()
        if f['actual'] != 'mmap' and f['start_ns'] < f['end_ns']:
            n = f['span'][1] - f['span'][0]
            deltas[f['start_ns']] += n
            deltas[f['end_ns']] -= n
    charges = {s[0]: sum(s[1:-2]) for s in samples}
    live = ledger = floor = 0
    for t in sorted(deltas.keys() | charges.keys()):
        live += deltas[t]
        ledger = charges.get(t, ledger)
        floor = max(floor,live)
        require(ledger >= live, 'charge ledger below live explicit fill destination floor')
    return floor


def physical(run, plan):
    dev, res = run['device'], run['residency']
    if plan['source'] == 'synthetic':
        require(dev is None and res is None, 'synthetic device and residency must be unavailable')
    if dev is not None:
        fields(dev, 'source artifact storage_path bytes start_ns end_ns', 'device')
        require(dev['source'] in ('isolated_block_counter','attributed_block_trace')
                and sha(dev['artifact']) and dev['storage_path'] == plan['identity']['storage_path']
                and uint(dev['bytes']) and dev['start_ns'] == run['process_ns']
                and dev['end_ns'] == run['end_ns'], 'invalid device counter source or scope')
    if res is not None:
        fields(res, 'source artifact samples', 'residency')
        require(res['source'] == 'linux_proc_status' and sha(res['artifact']), 'invalid residency source')
        s = res['samples']
        fields(s, 'startup ready first_read first_output', 'residency stages')
        for values in s.values():
            require(isinstance(values,list) and len(values)==3 and all(map(uint,values)), 'residency sample')
        require(clock(run['process_ns'], s['startup'][0], s['ready'][0], run['end_ns'])
                and clock(run['process_ns'], s['first_read'][0], s['first_output'][0], run['end_ns']),
                'residency sample clock')
    return dict(device_bytes=None if dev is None else dev['bytes'], device_counter=dev, linux_rss=res)
