use super::*;
use crate::{
    cpu::tests::{fixture_config, fixture_weights},
    scheduler::CpuByteBudget,
    serving::session::reduced::ReducedAdmission,
    slots::SlotReceiver,
};

fn claim(
    pool: &SlotPool<Delta, ChatEnd>,
    budget: &CpuByteBudget,
    wake: &Arc<SlotWake>,
    prompt: Vec<u32>,
    age: u64,
    limit: usize,
) -> (SlotKey, Actor, SlotReceiver<Delta, ChatEnd>) {
    let cfg = fixture_config();
    let admission =
        ReducedAdmission::reserve(cfg, Arc::new(fixture_weights(&cfg)), budget).unwrap();
    let (writer, receiver) = pool.try_claim_writer(Arc::clone(wake)).unwrap();
    let (i, epoch) = writer.key();
    let actor = Actor::bind(
        writer,
        Arc::new(QfnTokenizer::for_reduced_cpu(*b"ABC")),
        CheckedOffer { prompt, limit },
        None,
        age,
        || admission.bind(),
    )
    .unwrap();
    (SlotKey(i, epoch), actor, receiver)
}

fn planner() -> StepPlanner {
    StepPlanner::new(
        StepTarget(Duration::from_secs(6)),
        Duration::from_secs(1),
        2,
    )
}

#[test]
fn spare_seats_get_an_admission_turn_after_the_first_wave() {
    let pool = SlotPool::new(4, 1);
    let wake = Arc::new(SlotWake::default());
    let budget = CpuByteBudget::new(64 << 20);
    let (first_key, first, _first_rx) = claim(&pool, &budget, &wake, vec![0; 8], 0, 1);
    let mut actors = BTreeMap::from([(first_key, first)]);
    let admission_planner = || {
        StepPlanner::new(
            StepTarget(Duration::from_secs(6)),
            Duration::from_millis(100),
            4,
        )
    };
    let mut planner = admission_planner();
    let (plan, mut scheduled) = plan_step(&mut actors, &planner);
    assert_eq!(plan.waves().map(<[_]>::len).collect::<Vec<_>>(), [1]);

    // Model seats claimed while the first joined wave is in flight. Their
    // actors become visible at the next dispatcher turn, not in that wave.
    let mut arrivals = Vec::new();
    execute(
        &plan,
        &mut planner,
        &mut actors,
        &mut scheduled,
        None,
        |rows| {
            for age in 1..4 {
                arrivals.push(claim(&pool, &budget, &wake, vec![1; 8], age, 1));
            }
            wave::step_rows(rows)
        },
    );
    let mut receivers = Vec::new();
    for (key, actor, receiver) in arrivals {
        actors.insert(key, actor);
        receivers.push(receiver);
    }
    // Test the admission turn and actor positions, not a wave budget derived
    // from how much CPU time this fixture got during execute.
    let (plan, _) = plan_step(&mut actors, &admission_planner());
    let first_wave = plan.waves().next().unwrap();
    assert_eq!(first_wave.len(), 4);
    assert_eq!(first_wave[0].slot, first_key);
    assert_eq!(first_wave[0].position, 1);
    assert!(first_wave[1..].iter().all(|row| row.position == 0));
}

#[test]
fn failed_prefill_wave_skips_only_its_causal_suffix() {
    let pool = SlotPool::new(2, 2);
    let wake = Arc::new(SlotWake::default());
    let budget = CpuByteBudget::new(16 << 20);
    let (a, first, mut a_rx) = claim(&pool, &budget, &wake, vec![0, u32::MAX, 1], 0, 1);
    let (b, second, _b_rx) = claim(&pool, &budget, &wake, vec![1, 2, 1], 1, 1);
    let mut actors = BTreeMap::from([(a, first), (b, second)]);
    let mut planner = planner();
    let (plan, mut schedule) = plan_step(&mut actors, &planner);
    assert_eq!(plan.waves().map(<[_]>::len).collect::<Vec<_>>(), [2, 2, 2]);
    let mut called = Vec::new();
    execute(
        &plan,
        &mut planner,
        &mut actors,
        &mut schedule,
        None,
        |rows| {
            called.push(
                rows.iter()
                    .map(|r| (r.expected_position, r.token))
                    .collect::<Vec<_>>(),
            );
            let out = wave::step_rows(rows)?;
            if called.len() == 2 {
                assert!(matches!(out[0], CpuRowOutcome::Failed(_)));
                assert_eq!(rows[0].cpu.position(), 1);
            }
            Ok(out)
        },
    );
    assert_eq!(
        called,
        [
            vec![(0, 0), (0, 1)],
            vec![(1, u32::MAX), (1, 2)],
            vec![(2, 1)]
        ]
    );
    assert!(actors[&a].cpu.is_none());
    assert_eq!(actors[&b].cpu.as_ref().unwrap().position(), 3);
    assert!(actors[&b].logits.is_some());
    assert!(actors.get_mut(&a).unwrap().deliver_end());
    assert!(matches!(
        a_rx.recv_timeout(Duration::ZERO),
        Ok(SlotEvent::End(ChatEnd::Failed(_)))
    ));
    a_rx.ack();
    assert!(budget.used_bytes() > 0);
    drop(actors);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn credit_exhaustion_excludes_only_that_decoder_and_ack_makes_it_eligible() {
    let pool = SlotPool::new(2, 1);
    let wake = Arc::new(SlotWake::default());
    let budget = CpuByteBudget::new(16 << 20);
    let (a, first, mut a_rx) = claim(&pool, &budget, &wake, vec![0], 0, 3);
    let (b, second, _b_rx) = claim(&pool, &budget, &wake, vec![1], 1, 3);
    let mut actors = BTreeMap::from([(a, first), (b, second)]);
    let mut planner = planner();
    let (plan, mut schedule) = plan_step(&mut actors, &planner);
    execute(
        &plan,
        &mut planner,
        &mut actors,
        &mut schedule,
        None,
        wave::step_rows,
    );
    actors
        .get_mut(&a)
        .unwrap()
        .writer
        .try_publish(SlotEvent::Delta(Delta::Reasoning("held".into())))
        .unwrap();
    let (plan, schedule) = plan_step(&mut actors, &planner);
    assert_eq!(
        plan.rows(),
        &[StepRow {
            slot: b,
            position: 1,
            kind: RowKind::Decode
        }]
    );
    drop(schedule);
    assert!(matches!(
        a_rx.recv_timeout(Duration::ZERO),
        Ok(SlotEvent::Delta(_))
    ));
    // A delivered but unacknowledged delta still consumes the only credit.
    let (plan, schedule) = plan_step(&mut actors, &planner);
    assert_eq!(plan.rows().len(), 1);
    drop(schedule);
    let generation = wake.generation();
    a_rx.ack();
    assert_ne!(wake.generation(), generation);
    wake.wait_after(generation);
    let (plan, _) = plan_step(&mut actors, &planner);
    assert_eq!(
        plan.rows().iter().map(|r| r.slot).collect::<Vec<_>>(),
        [a, b]
    );
}

#[test]
fn mixed_wave_publishes_decode_without_running_a_prefill_suffix() {
    let pool = SlotPool::new(2, 2);
    let wake = Arc::new(SlotWake::default());
    let budget = CpuByteBudget::new(16 << 20);
    let (a, mut first, mut a_rx) = claim(&pool, &budget, &wake, vec![0], 0, 3);
    let (b, second, _b_rx) = claim(&pool, &budget, &wake, vec![1, 2, 1], 1, 3);
    first.logits = Some(first.cpu.as_mut().unwrap().step(0).unwrap());
    let mut actors = BTreeMap::from([(a, first), (b, second)]);
    let mut planner = planner();
    let (plan, mut schedule) = plan_step(&mut actors, &planner);
    let mut calls = 0;
    execute(
        &plan,
        &mut planner,
        &mut actors,
        &mut schedule,
        None,
        |rows| {
            calls += 1;
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0].expected_position, 1);
            assert_eq!(rows[1].expected_position, 0);
            assert!(a_rx.recv_timeout(Duration::ZERO).is_err());
            wave::step_rows(rows)
        },
    );
    assert_eq!(calls, 1);
    assert!(matches!(
        a_rx.recv_timeout(Duration::ZERO),
        Ok(SlotEvent::Delta(_))
    ));
    assert_eq!(actors[&a].committed, 1);
    assert_eq!(actors[&b].cpu.as_ref().unwrap().position(), 1);
}

#[test]
fn detach_during_prefill_keeps_charge_until_join_and_never_runs_suffix() {
    let pool = SlotPool::new(2, 1);
    let wake = Arc::new(SlotWake::default());
    let budget = CpuByteBudget::new(16 << 20);
    let (a, first, mut a_rx) = claim(&pool, &budget, &wake, vec![0, 1, 1], 0, 1);
    let (b, second, _b_rx) = claim(&pool, &budget, &wake, vec![1, 2, 1], 1, 1);
    let mut actors = BTreeMap::from([(a, first), (b, second)]);
    let mut planner = planner();
    let (plan, mut schedule) = plan_step(&mut actors, &planner);
    let mut widths = Vec::new();
    execute(
        &plan,
        &mut planner,
        &mut actors,
        &mut schedule,
        None,
        |rows| {
            widths.push(rows.len());
            if widths.len() == 1 {
                let charged = budget.used_bytes();
                a_rx.cancel();
                assert_eq!(budget.used_bytes(), charged);
                assert!(matches!(
                    pool.try_claim_writer(Arc::clone(&wake)),
                    Err(SubmitError::Full)
                ));
            }
            wave::step_rows(rows)
        },
    );
    assert_eq!(widths, [2, 1, 1]);
    assert_eq!(actors[&a].cpu.as_ref().unwrap().position(), 1);
    assert_eq!(actors[&b].cpu.as_ref().unwrap().position(), 3);
    assert!(a_rx.recv_timeout(Duration::ZERO).is_err());
    let charged = budget.used_bytes();
    let (plan, _) = plan_step(&mut actors, &planner);
    assert!(!actors.contains_key(&a));
    assert!(budget.used_bytes() < charged);
    assert!(plan.rows().iter().all(|r| r.slot == b));
    let (new_writer, _new_rx) = pool.try_claim_writer(wake).unwrap();
    assert_eq!(new_writer.key().0, a.0);
    assert_ne!(new_writer.key().1, a.1);
}
