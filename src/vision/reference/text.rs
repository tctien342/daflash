//! Real-pack probe: isolate projected inputs from PNG/projector differences.
use std::{env, fs, num::NonZeroUsize, path::PathBuf, sync::Arc};

use crate::{
    cpu::{ImageRow, QfnCpu, greedy, numa::CpuExecution},
    model::{ImagePart, QfnTokenizer, render_image_chat},
    pack::QfnPack,
};

fn arg(key: &str) -> PathBuf {
    env::var_os(key)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("set {key}"))
}

#[test]
#[ignore = "requires the pinned mmap model pack and output of mtmd-text-reference"]
fn projected_prompt() {
    const WIDTH: usize = 2560;
    let pack_path = arg("DAFLASH_VISION_PACK");
    // SAFETY: This ignored probe is launched only against the pinned immutable
    // local reference files. The operator keeps them unchanged across the run.
    let pack = unsafe { QfnPack::open_trusted_file_backed(&pack_path, 96 << 30) }.unwrap();
    let tok = QfnTokenizer::from_metadata(pack.metadata()).unwrap();
    let grid: [u32; 2] = env::var("DAFLASH_VISION_GRID")
        .unwrap()
        .split(',')
        .map(|n| n.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let count = usize::try_from(grid[0].checked_mul(grid[1]).unwrap()).unwrap();
    let rows = if let Some(path) = env::var_os("DAFLASH_VISION_PNG") {
        use crate::vision::{CancelToken, Exec, Limits, Projector, encode, png_input, pool::Team};

        let png = fs::read(path).unwrap();
        let image = png_input::decode(&png, 1024 * 1024).unwrap();
        let projector = Projector::open(&arg("DAFLASH_VISION_PROJECTOR")).unwrap();
        let team = Team::start(&[]).unwrap();
        let cancel = CancelToken::new();
        let embedded = encode(
            &projector,
            &image.rgb,
            image.width,
            image.height,
            Limits {
                min_tokens: 1,
                max_tokens: count as u32,
            },
            &Exec {
                team: &team,
                cancel: &cancel,
                shutdown: None,
            },
        )
        .unwrap();
        assert_eq!(embedded.grid.token_shape(), grid.map(|n| n as usize));
        embedded.values
    } else {
        let data = fs::read(arg("DAFLASH_VISION_ROWS")).unwrap();
        assert_eq!(data.len(), count * WIDTH * 4);
        data.chunks_exact(4)
            .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
            .collect()
    };
    assert_eq!(rows.len(), count * WIDTH);
    assert!(rows.iter().all(|value| value.is_finite()));
    let question = env::var("DAFLASH_VISION_QUESTION").unwrap();
    let prompt = render_image_chat(
        &tok,
        None,
        &[
            ImagePart::Image(NonZeroUsize::new(count).unwrap()),
            ImagePart::Text(&question),
        ],
    )
    .unwrap();
    let span = prompt.images[0].clone();
    println!(
        "prompt n_tokens={} n_pos={}",
        prompt.ids.len(),
        prompt.ids.len() - count + grid[0].max(grid[1]) as usize
    );
    println!("prefix {:?}", &prompt.ids[..span.start]);
    println!("suffix {:?}", &prompt.ids[span.end..]);
    let cpus: Vec<usize> = env::var("DAFLASH_VISION_CORES")
        .unwrap()
        .split(',')
        .map(|n| n.parse().unwrap())
        .collect();
    let execution = Arc::new(CpuExecution::single_node(&cpus).unwrap());
    let mut cpu = QfnCpu::with_execution(&pack, execution).unwrap();
    let mut logits = None;
    for (cell, &token) in prompt.ids.iter().enumerate() {
        logits = Some(if span.contains(&cell) {
            let at = cell - span.start;
            cpu.step_image(ImageRow {
                values: &rows[at * WIDTH..(at + 1) * WIDTH],
                grid,
                index: at as u32,
            })
            .unwrap()
        } else {
            cpu.step(token).unwrap()
        });
    }
    let mut logits = logits.unwrap();
    let bytes: Vec<_> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
    fs::write(arg("DAFLASH_VISION_LOGITS"), bytes).unwrap();
    let steps: usize = env::var("DAFLASH_VISION_GREEDY")
        .unwrap_or_else(|_| "8".into())
        .parse()
        .unwrap();
    assert!(steps <= 64);
    for step in 0..steps {
        let id = greedy(&logits).unwrap();
        println!("greedy {step} id={id}");
        if step + 1 < steps {
            logits = cpu.step(id).unwrap();
        }
    }
}
