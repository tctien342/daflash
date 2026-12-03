use super::*;

const fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

fn decode(slot: usize, position: u64) -> ReadySlot {
    ReadySlot {
        slot: SlotKey(slot, 1),
        position,
        work: ReadyWork::Decode,
        age: slot as u64,
    }
}

fn prefill(slot: usize, position: u64, count: usize, age: u64) -> ReadySlot {
    ReadySlot {
        slot: SlotKey(slot, 1),
        position,
        work: ReadyWork::Prefill {
            remaining: NonZeroUsize::new(count).unwrap(),
        },
        age,
    }
}

/// An independent clock advances by the executor's joined wave cost. A group
/// always sees the same shape in this fixture, so accepted history is a bound,
/// not an assumption about the physical host.
#[test]
fn long_prompt_never_displaces_three_decoders() {
    let mut planner = StepPlanner::new(StepTarget(ms(60)), ms(17), 4);
    let wave_cost = [0, 17, 21, 27, 32];
    let mut now = Duration::ZERO;
    let mut last_commit = now;
    let mut gaps = Vec::new();
    let mut frontier = 0;
    const PROMPT: usize = 32 * 1024;
    // One established decode-only step, then the prompt arrives.
    planner.record_wave(3, ms(wave_cost[3]));
    for step in 0..PROMPT {
        let ready = [
            prefill(3, frontier as u64, PROMPT - frontier, 3),
            decode(0, step as u64),
            decode(1, step as u64),
            decode(2, step as u64),
        ];
        let plan = planner.plan(&ready);
        assert!(plan.estimate <= planner.target());
        assert_eq!(
            plan.rows()[..3]
                .iter()
                .map(|row| (row.slot.0, row.kind))
                .collect::<Vec<_>>(),
            [
                (0, RowKind::Decode),
                (1, RowKind::Decode),
                (2, RowKind::Decode)
            ]
        );
        for wave in plan.waves() {
            let elapsed = ms(wave_cost[wave.len()]);
            now += elapsed;
            planner.record_wave(wave.len(), elapsed);
            for row in wave.iter().filter(|r| r.kind == RowKind::Prefill) {
                assert_eq!(row.position, frontier as u64);
                frontier += 1;
            }
        }
        // Retirement/visibility is at the end of each step, not row submit.
        gaps.push(now - last_commit);
        last_commit = now;
        if frontier == PROMPT {
            break;
        }
    }
    assert_eq!(frontier, PROMPT);
    gaps.sort_unstable();
    assert!(gaps[(95 * gaps.len()).div_ceil(100) - 1] <= planner.target());
    assert!(now <= ms(PROMPT as u64 * 60));
}

#[test]
fn oldest_waiting_prompt_gets_the_only_spare_row() {
    let mut planner = StepPlanner::new(StepTarget(ms(6)), ms(3), 4);
    planner.record_wave(2, ms(5));
    let plan = planner.plan(&[prefill(1, 4, 9, 19), prefill(0, 8, 9, 17), decode(3, 15)]);
    assert_eq!(
        plan.rows(),
        &[
            StepRow {
                slot: SlotKey(3, 1),
                position: 15,
                kind: RowKind::Decode
            },
            StepRow {
                slot: SlotKey(0, 1),
                position: 8,
                kind: RowKind::Prefill
            },
        ]
    );
}

#[test]
fn mixed_steps_do_not_make_decode_wait_for_a_prefill_suffix() {
    let mut planner = StepPlanner::new(StepTarget(ms(6000)), ms(1120), 2);
    planner.record_wave(2, ms(2090));
    for pending in [8, 7, 6] {
        let plan = planner.plan(&[prefill(1, 60 - pending, pending as usize, 0), decode(0, 60)]);
        // A second prefill wave fits the nominal target, but it would run
        // after the decoder's wave and delay its next token.
        assert_eq!(plan.waves().count(), 1);
        assert_eq!(
            plan.rows().iter().map(|row| row.kind).collect::<Vec<_>>(),
            [RowKind::Decode, RowKind::Prefill]
        );
        assert_eq!(plan.estimate, ms(2090));
    }
}

#[test]
fn prefill_only_uses_multiple_causal_waves() {
    let mut planner = StepPlanner::new(StepTarget(ms(7)), ms(2), 4);
    planner.record_wave(2, ms(3));
    let plan = planner.plan(&[prefill(2, 41, 5, 8), prefill(1, 19, 2, 5)]);
    let order = plan
        .waves()
        .map(|wave| {
            wave.iter()
                .map(|r| (r.slot.0, r.position))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    assert_eq!(order, [vec![(1, 19), (2, 41)], vec![(1, 20), (2, 42)]]);
    assert_eq!(plan.estimate, ms(6));
}

#[test]
fn prefill_only_does_not_spend_every_narrow_tail_on_the_oldest_prompt() {
    let mut planner = StepPlanner::new(StepTarget(ms(6000)), ms(2300), 2);
    planner.record_wave(2, ms(3100));
    for initial_lead in [0, 1] {
        let mut pos = [initial_lead, 0];
        while pos[0] < 54 {
            let plan = planner.plan(&[
                prefill(1, pos[1], 54 - pos[1] as usize, 1),
                prefill(0, pos[0], 54 - pos[0] as usize, 0),
            ]);
            let terminal_catchup = pos[0] == 53 && initial_lead == 1;
            let expected: &[usize] = if terminal_catchup {
                &[0, 1, 1]
            } else {
                &[0, 1]
            };
            assert_eq!(plan.waves().count(), if terminal_catchup { 2 } else { 1 });
            assert_eq!(
                plan.rows().iter().map(|r| r.slot.0).collect::<Vec<_>>(),
                expected
            );
            assert_eq!(
                plan.estimate,
                ms(if terminal_catchup { 5400 } else { 3100 })
            );
            for row in plan.rows() {
                assert_eq!(pos[row.slot.0], row.position);
                pos[row.slot.0] += 1;
            }
            assert_eq!(
                pos[0] - pos[1],
                if terminal_catchup { 0 } else { initial_lead }
            );
        }
        assert_eq!(pos, [54, 54]);
        let decode = planner.plan(&[decode(0, 54), decode(1, 54)]);
        assert_eq!(decode.waves().count(), 1);
        assert_eq!(decode.rows().len(), 2);
        assert!(decode.rows().iter().all(|r| r.kind == RowKind::Decode));
    }

    // A tail covering the only surviving prompt is a full wave.
    let plan = planner.plan(&[prefill(0, 53, 1, 0), prefill(1, 52, 2, 1)]);
    assert_eq!(plan.waves().map(<[_]>::len).collect::<Vec<_>>(), [2, 1]);
    assert_eq!(plan.rows()[2].position, 53);
}

#[test]
fn infeasible_decode_budget_drops_prefill_not_credit_ready_decoders() {
    let planner = StepPlanner::new(StepTarget(ms(5)), ms(4), 4);
    let ready = [decode(0, 90), decode(2, 5), prefill(3, 0, 12, 4)];
    let plan = planner.plan(&ready);
    // Slot 1 has no output credit, so it is absent from the granted ready set.
    assert_eq!(
        plan.rows().iter().map(|r| r.slot.0).collect::<Vec<_>>(),
        [0, 2]
    );
    assert_eq!(plan.estimate, ms(8));
    let plan = planner.plan(&[prefill(3, 0, 12, 4)]);
    assert_eq!(plan.rows().len(), 1);
    let two = StepPlanner::new(StepTarget(ms(1)), ms(4), 4);
    assert_eq!(two.plan(&[prefill(3, 0, 12, 4)]).rows().len(), 1);
    assert!(two.plan(&[]).rows().is_empty());
}
