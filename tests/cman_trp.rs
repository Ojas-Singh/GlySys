//! C-mannosylated tryptophan: a tryptophan whose CD1 carries the C1 of an
//! alpha-D-mannopyranose is built as the lab's TRC and ChA, with the bonded
//! parameters of the C1-CD1 link, and fixed, prepared and written like any
//! other glycoprotein.
//!
//! The cut-outs are residues of PDB 3T5O (human complement C6, MAN on Trp 8)
//! and 3OJY (complement C8, BMA on Trp 14); the peptides were built with tleap
//! and minimized in OpenMM (`benchmarks/preparation/cman_peptide.py`).

use glysys::{
    BuildOptions, FixOptions, Naming, ParameterizedSystem, ProteinForceField, StructureFixer,
    SystemBuilder,
};

const CUTOUT: &str = include_str!("fixtures/cman/3t5o_ala7_trp8_thr9_man1008.pdb");
const BETA: &str = include_str!("fixtures/cman/3ojy_trp14_bma.pdb");
const CAPPED: &str = include_str!("fixtures/cman/peptide_ace_ala_trc_ala_nhe.pdb");
const UNCAPPED: &str = include_str!("fixtures/cman/peptide_ala_ala_trc_ala_ala.pdb");

fn builder(options: BuildOptions) -> SystemBuilder {
    SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        ..options
    })
    .unwrap()
}

fn prepare(pdb: &str) -> ParameterizedSystem {
    builder(BuildOptions::default())
        .prepare_pdb_str(pdb)
        .unwrap()
}

/// Atom indices of a residue by name and atom name.
fn atom(system: &ParameterizedSystem, residue: &str, name: &str) -> usize {
    let residue = system
        .residues()
        .iter()
        .find(|candidate| candidate.name() == residue)
        .unwrap_or_else(|| panic!("no residue {residue}"));
    residue
        .atom_range()
        .find(|&index| system.atoms()[index].name() == name)
        .unwrap_or_else(|| panic!("no atom {name} in {}", residue.name()))
}

fn distance(a: glysys::Vec3, b: glysys::Vec3) -> f64 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt()
}

fn charge(system: &ParameterizedSystem, residue: &str) -> f64 {
    let residue = system
        .residues()
        .iter()
        .find(|candidate| candidate.name() == residue)
        .unwrap();
    residue
        .atom_range()
        .map(|index| system.atoms()[index].charge())
        .sum()
}

#[test]
fn a_tryptophan_bonded_to_alpha_mannose_is_built_as_trc_and_cha() {
    let system = prepare(CUTOUT);
    let names = system
        .residues()
        .iter()
        .map(|residue| residue.name())
        .collect::<Vec<_>>();
    assert_eq!(names, ["ALA", "TRC", "THR", "ChA"]);
    let report = system.report();
    assert!(report.unsupported_residues.is_empty());
    // TRC is a tryptophan without HD1, ChA is GLYCAM's 0MA
    let trc = &system.residues()[1];
    let cha = &system.residues()[3];
    assert_eq!((trc.atom_range().len(), cha.atom_range().len()), (23, 22));
    assert!(
        trc.atom_range()
            .all(|index| system.atoms()[index].name() != "HD1")
    );
    // each residue has the charge the library gives it, the pair is neutral
    assert!((charge(&system, "TRC") + 0.2062).abs() < 1.0e-9);
    assert!((charge(&system, "ChA") - 0.2062).abs() < 1.0e-9);
    assert!((report.solute_charge).abs() < 1.0e-6);
    // the link: CD1 (CW) - C1 (Cg), 321 kcal/mol/A^2 at 1.516 A
    let (cd1, c1) = (atom(&system, "TRC", "CD1"), atom(&system, "ChA", "C1"));
    assert_eq!(system.atoms()[cd1].atom_type(), "CW");
    assert_eq!(system.atoms()[c1].atom_type(), "Cg");
    let link = system
        .bonds()
        .iter()
        .find(|bond| {
            let [a, b] = bond.atoms();
            (a, b) == (cd1, c1) || (a, b) == (c1, cd1)
        })
        .expect("CD1 - C1 bond");
    assert_eq!((link.force(), link.length()), (321.0, 1.516));
    // the term counts tleap 24.8 gives the same atoms (checked by
    // benchmarks/preparation/cman_parity.py): 72 atoms, 74 bonds, 132 angles,
    // 282 torsion terms of which 14 impropers
    assert_eq!(system.atom_count(), 72);
    assert_eq!(system.bonds().len(), 74);
    assert_eq!(system.angles().len(), 132);
    assert_eq!(system.dihedrals().len(), 282);
    assert_eq!(
        system
            .dihedrals()
            .iter()
            .filter(|d| d.is_improper())
            .count(),
        14
    );
    // six proper torsions turn about the link ({CG, NE1} x {C2, O5, H1}) and
    // the improper that keeps CD1 planar has the sugar carbon among its outer atoms
    let about_link = system
        .dihedrals()
        .iter()
        .filter(|d| {
            !d.is_improper() && {
                let [_, b, c, _] = d.atoms();
                (b, c) == (cd1, c1) || (b, c) == (c1, cd1)
            }
        })
        .count();
    assert_eq!(about_link, 6);
    assert!(
        system
            .dihedrals()
            .iter()
            .any(|d| d.is_improper() && d.atoms()[2] == cd1 && d.atoms().contains(&c1))
    );
}

#[test]
fn the_sugar_has_its_hydrogens_where_its_ring_puts_them() {
    // 3T5O MAN 1008 is a skew boat in the deposit; every hydrogen must stand on its
    // parent as a tetrahedral substituent whatever the ring does
    let system = prepare(CUTOUT);
    let cha = &system.residues()[3];
    let hydrogens = cha
        .atom_range()
        .filter(|&index| system.atoms()[index].element() == 1)
        .collect::<Vec<_>>();
    assert_eq!(hydrogens.len(), 11);
    for &hydrogen in &hydrogens {
        let position = system.atoms()[hydrogen].position();
        let (parent, length) = cha
            .atom_range()
            .filter(|&index| index != hydrogen)
            .map(|index| (index, distance(position, system.atoms()[index].position())))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        assert!(
            (0.94..1.12).contains(&length),
            "{} {length}",
            system.atoms()[hydrogen].name()
        );
        // no other heavy atom within 2.0 A
        for index in 0..system.atom_count() {
            let other = &system.atoms()[index];
            if index != hydrogen && index != parent && other.element() > 1 {
                assert!(
                    distance(position, other.position()) > 1.9,
                    "{} {}",
                    system.atoms()[hydrogen].name(),
                    other.name()
                );
            }
        }
    }
    // the anomeric hydrogen: C1 bonds C2, O5, CD1 and H1 at tetrahedral angles
    let c1 = atom(&system, "ChA", "C1");
    let centre = system.atoms()[c1].position();
    let neighbours = ["C2", "O5", "H1"]
        .map(|name| system.atoms()[atom(&system, "ChA", name)].position())
        .into_iter()
        .chain([system.atoms()[atom(&system, "TRC", "CD1")].position()])
        .collect::<Vec<_>>();
    for (first, a) in neighbours.iter().enumerate() {
        for b in &neighbours[first + 1..] {
            let (u, v) = (
                [a.x - centre.x, a.y - centre.y, a.z - centre.z],
                [b.x - centre.x, b.y - centre.y, b.z - centre.z],
            );
            let cosine = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2])
                / ((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt()
                    * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
            let angle = cosine.acos().to_degrees();
            assert!((95.0..125.0).contains(&angle), "angle at C1 {angle}");
        }
    }
}

#[test]
fn a_link_without_a_record_is_found_from_the_distance() {
    let without = CUTOUT
        .lines()
        .filter(|line| !line.starts_with("LINK"))
        .collect::<Vec<_>>()
        .join("\n");
    let with = prepare(CUTOUT);
    let found = prepare(&without);
    assert_eq!(found.atom_count(), with.atom_count());
    assert_eq!(found.bonds().len(), with.bonds().len());
    for (a, b) in found.atoms().iter().zip(with.atoms()) {
        assert_eq!((a.name(), a.atom_type()), (b.name(), b.atom_type()));
        assert_eq!(a.charge(), b.charge());
    }
}

#[test]
fn a_sugar_the_atoms_read_as_beta_is_refused_not_built_as_alpha() {
    // 3OJY deposits BMA, beta-D-mannose, and its C1 is a beta centre
    let error = builder(BuildOptions::default())
        .prepare_pdb_str(BETA)
        .err()
        .expect("beta C-mannose is refused")
        .to_string();
    assert!(error.contains("Trp CD1"), "{error}");
    assert!(error.contains("beta-D-mannopyranose"), "{error}");
    assert!(error.contains("0MB"), "{error}");
}

#[test]
fn a_c_mannosylated_tryptophan_at_a_chain_end_is_refused() {
    // the library has no terminal TRC: Trp 8 as the first residue
    let first = CUTOUT
        .lines()
        .filter(|line| !(line.starts_with("ATOM") && &line[17..26] == "ALA A   7"))
        .collect::<Vec<_>>()
        .join("\n");
    let error = builder(BuildOptions::default())
        .prepare_pdb_str(&first)
        .err()
        .expect("terminal TRC is refused")
        .to_string();
    assert!(error.contains("N terminus"), "{error}");
    assert!(error.contains("TRC"), "{error}");
    // and as the last one
    let last = CUTOUT
        .lines()
        .filter(|line| !(line.starts_with("ATOM") && &line[17..26] == "THR A   9"))
        .collect::<Vec<_>>()
        .join("\n");
    let error = builder(BuildOptions::default())
        .prepare_pdb_str(&last)
        .err()
        .expect("terminal TRC is refused")
        .to_string();
    assert!(error.contains("C terminus"), "{error}");
}

fn fixed(pdb: &str, naming: Naming) -> String {
    StructureFixer::new(FixOptions {
        naming,
        ..FixOptions::default()
    })
    .unwrap()
    .fix_pdb_str(pdb)
    .unwrap()
    .pdb
}

#[test]
fn fix_adds_no_hd1_and_no_o1_and_keeps_the_link() {
    let output = fixed(CUTOUT, Naming::Pdb);
    let record = |name: &str, residue: &str| {
        output
            .lines()
            .filter(|line| line.starts_with("ATOM") || line.starts_with("HETATM"))
            .any(|line| line[12..16].trim() == name && line[17..20].trim() == residue)
    };
    assert!(!record("HD1", "TRP"), "HD1 added to a C-glycosylated CD1");
    assert!(record("CD1", "TRP") && record("HE1", "TRP"));
    assert!(!record("O1", "MAN"), "O1 added to C1, which bonds CD1");
    assert!(record("H1", "MAN") && record("H2O", "MAN") && record("H6O", "MAN"));
    let link = output
        .lines()
        .find(|line| line.starts_with("LINK"))
        .unwrap();
    assert!(link.contains("CD1 TRP A   8") && link.contains("C1  MAN A1008"));
    // the pair is not read as a clash: nothing is reported unresolved
    let report = StructureFixer::new(FixOptions::default())
        .unwrap()
        .fix_pdb_str(CUTOUT)
        .unwrap()
        .report;
    assert!(report.unresolved.is_empty(), "{:?}", report.unresolved);
    assert_eq!(report.hydrogen_contacts, 0);
}

#[test]
fn fix_names_the_pair_for_amber_and_prepare_reads_it_back_to_the_same_system() {
    let amber = fixed(CUTOUT, Naming::Amber);
    let names = amber
        .lines()
        .filter(|line| line.starts_with("LINK"))
        .collect::<Vec<_>>();
    assert_eq!(names.len(), 1);
    assert!(names[0].contains("CD1 TRC A   8") && names[0].contains("C1  ChA A1008"));
    let pdb = fixed(CUTOUT, Naming::Pdb);
    let (from_amber, from_pdb) = (prepare(&amber), prepare(&pdb));
    assert_eq!(from_amber.atom_count(), from_pdb.atom_count());
    for (a, b) in from_amber.atoms().iter().zip(from_pdb.atoms()) {
        assert_eq!((a.name(), a.atom_type()), (b.name(), b.atom_type()));
        assert_eq!(a.charge(), b.charge());
        assert_eq!(a.position().x, b.position().x);
    }
    // fix and prepare together give the system `prepare` gives the fixed file
    let together = builder(BuildOptions {
        repair: true,
        ..BuildOptions::default()
    })
    .prepare_pdb_str(CUTOUT)
    .unwrap();
    assert_eq!(together.atom_count(), from_pdb.atom_count());
    // the glycan is listed, at its tryptophan
    let glycans = &together.report().glycans;
    assert_eq!(glycans.len(), 1);
    assert_eq!(glycans[0].attachment_site.as_deref(), Some("A/TRP/8"));
}

#[test]
fn fix_infers_the_link_when_no_record_names_it() {
    let without = CUTOUT
        .lines()
        .filter(|line| !line.starts_with("LINK"))
        .collect::<Vec<_>>()
        .join("\n");
    let output = fixed(&without, Naming::Pdb);
    assert!(!output.lines().any(|line| line.contains(" HD1 TRP")));
    assert!(output.lines().any(|line| {
        line.starts_with("LINK") && line.contains("CD1 TRP A   8") && line.contains("C1  MAN A1008")
    }));
}

#[test]
fn the_library_peptides_prepare_capped_and_uncapped() {
    // ACE-ALA-TRC-ALA-NHE and NALA-ALA-TRC-ALA-CALA as tleap writes them: the
    // names TRC and ChA are the library's; neither peptide has a record for the link
    for (pdb, residues, atoms) in [(CAPPED, 6, 74), (UNCAPPED, 6, 88)] {
        let system = builder(BuildOptions {
            repair: true,
            ..BuildOptions::default()
        })
        .prepare_pdb_str(pdb)
        .unwrap();
        assert_eq!(system.residues().len(), residues);
        assert_eq!(system.atom_count(), atoms);
        assert!(system.residues().iter().any(|r| r.name() == "TRC"));
        assert!(system.residues().iter().any(|r| r.name() == "ChA"));
        assert!(system.report().solute_charge.abs() < 1.0e-6);
    }
}

#[test]
fn ff19sb_gives_trc_no_cmap_and_its_neighbours_theirs() {
    // tleap: TRC is in no CMAP residue list, so it has no grid; each ALA on
    // either side has one (C-N-CA-C-N over its own neighbours)
    let system = builder(BuildOptions {
        protein_force_field: ProteinForceField::Ff19sb,
        repair: true,
        ..BuildOptions::default()
    })
    .prepare_pdb_str(CAPPED)
    .unwrap();
    assert_eq!(system.cmaps().len(), 2);
    let trc = system
        .residues()
        .iter()
        .find(|residue| residue.name() == "TRC")
        .unwrap()
        .atom_range();
    for cmap in system.cmaps() {
        // the five atoms are C(i-1), N, CA, C, N(i+1) of residue i, never TRC's CA
        assert!(!trc.contains(&cmap.atoms()[2]));
    }
    // the link terms are the same as with ff14SB
    let link = system
        .bonds()
        .iter()
        .filter(|bond| bond.force() == 321.0)
        .count();
    assert_eq!(link, 1);
}

#[test]
fn the_files_for_amber_and_gromacs_name_the_pair() {
    let system = prepare(CUTOUT);
    let files = system.bundle_strings().unwrap();
    let top = &files["system.top"];
    assert!(top.contains("TRC") && top.contains("ChA"));
    let gro = &files["system.gro"];
    assert!(gro.contains("TRC") && gro.contains("ChA"));
    let prmtop = &files["system.prmtop"];
    assert!(prmtop.contains("TRC") && prmtop.contains("ChA"));
    // the pair is in the PDB the system writes, as ATOM and HETATM records
    let pdb = system.pdb_string();
    assert!(
        pdb.lines()
            .any(|l| l.starts_with("ATOM") && l.contains(" TRC "))
    );
    assert!(
        pdb.lines()
            .any(|l| l.starts_with("HETATM") && l.contains(" ChA "))
    );
}

#[test]
fn the_structure_lists_the_site_under_either_naming() {
    // ReGlyco and other callers name the pair TRP and MAN, or TRC and ChA as `fix --naming
    // amber` writes them
    for pdb in [CUTOUT.to_string(), fixed(CUTOUT, Naming::Amber)] {
        let structure = glysys::read_pdb_str(&pdb, &BuildOptions::default()).unwrap();
        let sites = &structure.metadata().glycosylation_sites;
        assert_eq!(sites.len(), 1, "{sites:?}");
        assert_eq!(sites[0].protein_atom, "CD1");
        assert_eq!(sites[0].glycan_atom, "C1");
        assert_eq!(sites[0].protein_residue.number, 8);
        assert_eq!(sites[0].glycan_residue.number, 1008);
    }
}

#[test]
fn the_report_names_the_c_mannosyl_files_only_for_a_system_that_uses_them() {
    let with = prepare(CUTOUT);
    let carbohydrate = &with.report().force_field_versions["carbohydrate"];
    assert!(carbohydrate.contains("cman_trp.lib") && carbohydrate.contains("frcmod.cman_trp"));
    // `inspect` says the same, and a system without the link keeps the text it had
    let inspected = builder(BuildOptions::default())
        .inspect_pdb_str(CUTOUT)
        .unwrap();
    assert_eq!(
        inspected.force_field_versions["carbohydrate"],
        *carbohydrate
    );
    let without = builder(BuildOptions::default())
        .prepare_pdb_str(include_str!("fixtures/dipeptide.pdb"))
        .unwrap();
    assert_eq!(
        without.report().force_field_versions["carbohydrate"],
        "GLYCAM06j-1 + GLYCAM-Web GLYCAM_06k_gmml2 additions"
    );
}
