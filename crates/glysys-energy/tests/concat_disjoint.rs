use glysys::{BuildOptions, SystemBuilder};
use glysys_energy::{EnergyEvaluator, EnergyOptions, Obc2Options};

fn set_chain_and_shift_x(pdb: &str, chain: char, dx: f64, res_offset: i32) -> String {
    let mut out = String::new();
    for line in pdb.lines() {
        if line.starts_with("ATOM  ") && line.len() >= 54 {
            let mut row = line.to_string();
            let x: f64 = row[30..38].trim().parse().unwrap();
            let resseq: i32 = row[22..26].trim().parse().unwrap();
            let prefix = &row[..21];
            let mid = &row[26..30];
            let suffix = &row[38..];
            row = format!("{prefix}{chain}{:4}{mid}{:8.3}{suffix}", resseq + res_offset, x + dx);
            out.push_str(&row);
            out.push('\n');
        }
    }
    out
}

#[test]
fn concat_disjoint_matches_full_complex_energy() {
    let dipeptide = include_str!("../../../tests/fixtures/dipeptide.pdb");
    let mut combined = set_chain_and_shift_x(dipeptide, 'A', 0.0, 0);
    combined.push_str("TER\n");
    combined.push_str(&set_chain_and_shift_x(dipeptide, 'B', 10.0, 0));
    combined.push_str("TER\nEND\n");

    let builder = SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        repair: true,
        lone_residues: true,
        ..BuildOptions::default()
    })
    .unwrap();
    let full = builder.prepare_pdb_str(&combined).unwrap();
    let a_idx: Vec<usize> = full
        .residues()
        .iter()
        .filter(|r| r.chain() == "A")
        .flat_map(|r| r.atom_range())
        .collect();
    let b_idx: Vec<usize> = full
        .residues()
        .iter()
        .filter(|r| r.chain() == "B")
        .flat_map(|r| r.atom_range())
        .collect();
    assert!(!a_idx.is_empty() && !b_idx.is_empty());
    let a_sub = full.subsystem(&a_idx).unwrap();
    let b_sub = full.subsystem(&b_idx).unwrap();
    let merged = a_sub.concat_disjoint(&b_sub).unwrap();

    let opts = EnergyOptions {
        cutoff: None,
        dielectric: 2.0,
        obc2: Some(Obc2Options {
            solute_dielectric: 2.0,
            solvent_dielectric: 78.5,
            probe_radius: 1.4,
            surface_tension: 0.00542,
        }),
        ..EnergyOptions::default()
    };
    let e_full = EnergyEvaluator::new(&full, opts.clone())
        .unwrap()
        .components(&full.coordinates())
        .unwrap()
        .total();
    let e_merged = EnergyEvaluator::new(&merged, opts)
        .unwrap()
        .components(&merged.coordinates())
        .unwrap()
        .total();
    let diff = (e_full - e_merged).abs();
    assert!(
        diff < 1e-12,
        "concat_disjoint energy mismatch: full={e_full} merged={e_merged} diff={diff}"
    );
}
