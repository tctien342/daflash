# Stage B: private CPU checkpoint acceptance

**CAC-03/04, SLT-03/04, SCH-03/06 (reduced fixture only).** The internal library test target on Mac sealed an actual CPU frontier at position 5, dropped the producer, and restored two writable children from the same immutable checkpoint. Neither install attempted, prepared or committed a token step. The test target uses the real CPU graph, synchronous slot grants and byte ledger. Release does not link the private checkpoint modules and has no checkpoint caller. The existing wire fixtures are regression checks only; the restore itself uses no socket.

## Numerical and ownership checks

The source consumed `[0,2,0,2,2]` once. The children consumed `[0,2]` and `[2,0]` respectively, then each consumed its own first greedy ID (2). Every vocabulary entry matched its corresponding fresh, charged full replay. Positions count consumed IDs.

| Position | A row, f32 bits in vocabulary order | B row, f32 bits in vocabulary order |
| ---: | --- | --- |
| 5 | `bc9619fa bccea63e 3d8aa20a` | `bc9619fa bccea63e 3d8aa20a` |
| 6 | `bd8d05d3 bd93c723 3de67dac` | `bda15a99 bdae5022 3db2e0a6` |
| 7 | `3d2f4da7 3d38edda 3dd607be` | `bca9d301 bc524d35 3e31eb39` |
| 8 | `bd92fa0d bda66c72 3df6e8cb` | `bba4760c bc8570f7 3dfae76a` |

Per child: **matched 5, restored 5, replayed 0, fresh 3**. The producer committed 5; the two replay controls committed 16 in total. A nonmutating scratch diagnostic compared GDN matrix and convolution histories, QSA K/V, pooled and raw-tail rows, and the PLE ring, cursor and predecessor IDs. All bits matched the source or uninterrupted control at the checked boundaries. Nonempty buffers under simultaneous live owners used distinct addresses. The only changes for that diagnostic were test assertions and accessors in scratch (`stage-b-payload.w7wDAUmv/harness.diff`, SHA-256 `02f1ebeca94afe3629bd223aa1ca22938499d6365e3428ac154365077e9b8b1a`); they were not picked up into `main`. The candidate also reproduced the 18 Stage A trace lines and all three saved synthetic Rust head streams, without running an upstream reference.

## Denials and accounting

| Boundary | Logical charge | Observed result |
| --- | ---: | --- |
| Source at 5 | 6,644 B state high water + 12 B decision row | The successful final authorized prefix step supplies the actual row and its generation/position. Seal does not accept a caller-supplied row or cursor. |
| Seal at 5 | +3,536 B while source is still live; 10,192 B total | Includes 3,504 B state, 12 B row and 20 B of prefix IDs. One byte short causes no allocation or copy. |
| Each restore at 5 | +6,688 B; 16,912 B for the seal plus two installed children | Includes the 6,676 B next-step state peak and retained row. The source can be gone. One byte short causes no allocation or copy. |
| First child step | 6,700 B per child | The old and new rows can coexist. One byte short causes no CPU attempt or logical change. A token error after legal growth leaves the old row and position intact and retains the high-water charge. |
| Greedy step, 7 to 8 | 6,724 B per child | Checked as 6,700 B state peak plus two 12 B rows. |

`private_checkpoint_identity_denials_do_not_read_or_copy_a_row` rejects a different owner, same-capacity different ledger, separately bound but identically shaped graph generation, wrong schema/profile or prefix, and a four-step continuation when only three are authorized (even though it fits native context). The source with a wrong decision tag cannot seal. Ledger coverage alone grants no authority.

`private_checkpoint_partial_copy_failure_and_panic_release_only_candidate` injects an error and an unwind after real copying observed under its destination permit. Partial payload is dropped before its permit and the surviving source or seal stays usable. `private_checkpoint_cancel_during_grant_discards_tentative_child` detaches before retirement and drops the tentative child without publishing it. `private_checkpoint_detach_after_restore_keeps_charge_until_owner_discards_child` detaches the worker after it has acquired its own child: the charge stays held until teardown; a stale step, restore grant and delta publication all fail. Both drain cases preserve the peer and seal. Tests exercise different drop orders and end at zero outstanding bytes. These are logical reservations, not measured RSS or copy bandwidth.

## Main-checkout receipt

Applied one unstaged patch covering 18 approved CPU, session and scheduler paths (7 modified, 11 new); the other 73 runtime/build inputs and the index matched Stage A. Git HEAD `6da79e71b097e9140a8d02927f9201d63a00dd5c` does not identify the unstaged source alone. Main pickup source manifest SHA-256 `d303d78b50cf92c3c75ef1ba80ddca3b59c15f69429abdbe028c048c86bf26f1`; combined patch SHA-256 `1f4cbc6434f3139ab433050cfdbaa0b89d28a1facae175960d4f81bda98f3d02`. The manifest predates documentation-only follow-up edits.

Mac arm64, Rust 1.96, Cargo offline and locked. The pinned scratch candidate and the integrated checkout both passed 2 CPU + 6 session checkpoint tests, 14 existing wire fixtures, and the full suite (140 library, 2 CLI, 2 integration; 3 ignored). Format and all-target Clippy with `-D warnings` passed. The Linux x86-64 musl static PIE was cross-built, not executed. Source call sites for seal, restore and generation identity are confined to the test-linked CPU and session modules. Neither the existing CLI nor HTTP invokes them.

Commands, exit statuses, logs and raw rows: `/local/private-path`, `STAGE-B.SHA256SUMS` SHA-256 `08d41d7006cf91a603b69b5566c854f73b7bab5973b59abcebfa289871edf3d7`. `stage-b-scratch-gates/status.tsv` and `stage-b-main-gates/status.tsv` record each successful command; both runs printed identical row and work-count lines (SHA-256 `77267dd21d7d84dbf50779f8c0a49faf5fb20d92429fad02515cde888acddee1`).

No release feature, cache index or wire hit, cross-principal sharing, COW, checkpoint persistence, restart, new upstream run, original weights or PLE, guest/host/device run, frozen G1 change, or performance qualification. Full CAC-03/04, SLT-03 and SCH-03 remain open.
