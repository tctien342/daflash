use super::*;
use crate::{
    cpu::{QfnCpu, charged_session_tests::bind_reduced, greedy, tests as fixtures},
    model::Attention,
};

const PROMPT: [u32; 3] = [0, 2, 0];

fn prefill(cpu: &mut QfnCpu<'_>) -> Vec<f32> {
    for &id in &PROMPT[..PROMPT.len() - 1] {
        cpu.step(id).unwrap();
    }
    cpu.step(PROMPT[PROMPT.len() - 1]).unwrap()
}

#[test]
fn greedy_verifies_real_reduced_cpu_rows_against_target_only() {
    let mut cfg = fixtures::fixture_config();
    cfg.context_length = 8;
    cfg.qsa.indexer_top_k = 3;
    cfg.layers[3] = Attention::Qsa {
        compression_ratio: 3,
    };
    let weights = fixtures::fixture_weights(&cfg);
    let bind = || bind_reduced(&cfg, &weights).unwrap();
    let mut control = bind();
    let mut row = prefill(&mut control);
    let expected: [u32; 3] = std::array::from_fn(|_| {
        let id = greedy(&row).unwrap();
        row = control.step(id).unwrap();
        id
    });
    let after_control = row;

    let mut frontier = bind();
    let row0 = prefill(&mut frontier);
    let before = (frontier.position(), frontier.committed_state_bytes());
    let mut tentative = bind();
    assert_eq!(prefill(&mut tentative), row0);
    let row1 = tentative.step(expected[0]).unwrap();
    let row2 = tentative.step(expected[1]).unwrap();
    assert_ne!(row0, row1);
    let w = window(
        cfg.vocab_size as usize,
        (cfg.context_length - before.0) as usize,
    );
    let mut proposals = [
        greedy_proposal(expected[0], &row0),
        greedy_proposal(expected[1], &row1),
    ];
    assert_eq!(
        verify_greedy(w, &proposals, Some(greedy_row(&row2))),
        Ok(candidate(2, Some(Extra::Bonus(expected[2])), None))
    );

    // Replace the second proposal with a non-winner without changing its
    // conditioning prefix. The real row after it is on the rejected branch.
    proposals[1].id = (expected[1] + 1) % w.vocab as u32;
    let mut rejected = bind();
    prefill(&mut rejected);
    assert_eq!(rejected.step(expected[0]).unwrap(), row1);
    let rejected_row = rejected.step(proposals[1].id).unwrap();
    assert_ne!(rejected_row, row2);
    assert_eq!(
        verify_greedy(w, &proposals, Some(greedy_row(&rejected_row))),
        Ok(candidate(1, Some(Extra::Correction(expected[1])), None))
    );
    proposals[1].row.logits = &row1[..2];
    assert_eq!(verify_greedy(w, &proposals, None), Err(VerifyError::Shape));
    assert_eq!(
        (frontier.position(), frontier.committed_state_bytes()),
        before
    );
    // No candidate changed the live graph. Replay on the untouched frontier
    // reaches the same rows as the uninterrupted target-only trajectory.
    assert_eq!(frontier.step(expected[0]).unwrap(), row1);
    assert_eq!(frontier.step(expected[1]).unwrap(), row2);
    assert_eq!(frontier.step(expected[2]).unwrap(), after_control);
    assert_eq!(frontier.position(), control.position());
}
