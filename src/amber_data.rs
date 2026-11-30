pub(crate) const AMINO: &str = include_str!("../data/amber/lib/amino12.lib");
pub(crate) const AMINO_N: &str = include_str!("../data/amber/lib/aminont12.lib");
pub(crate) const AMINO_C: &str = include_str!("../data/amber/lib/aminoct12.lib");
pub(crate) const GLYCAM_AMINO: &str = include_str!("../data/amber/lib/GLYCAM_amino_06j_12SB.lib");
pub(crate) const GLYCAM_AMINO_N: &str =
    include_str!("../data/amber/lib/GLYCAM_aminont_06j_12SB.lib");
pub(crate) const GLYCAM_AMINO_C: &str =
    include_str!("../data/amber/lib/GLYCAM_aminoct_06j_12SB.lib");
pub(crate) const DNA_OL15: &str = include_str!("../data/amber/lib/DNA.OL15.lib");
pub(crate) const RNA_OL3: &str = include_str!("../data/amber/lib/RNA.lib");
pub(crate) const ATOMIC_IONS: &str = include_str!("../data/amber/lib/atomic_ions.lib");
pub(crate) const TIP3P_BOX: &str = include_str!("../data/amber/lib/tip3pbox.off");
pub(crate) const GLYCAM_PREP: &str = include_str!("../data/amber/prep/GLYCAM_06j-1.prep");
// The base GLYCAM distribution omits the GAG extension residue table.  Keep
// it separate so the standard carbohydrate data remains easy to audit while
// sulfated glycosaminoglycans (for example QYS and VYS) are fully supported.
pub(crate) const GLYCAM_GAG_PREP: &str = include_str!("../data/amber/prep/GLYCAM_06j-1_GAGS.prep");
pub(crate) const GLYCAM_GAG_LIB: &str = include_str!("../data/amber/lib/GLYCAM_06k_GAGS.lib");
// Residues GLYCAM-Web builds with that GLYCAM06j-1 lacks (furanose Gal, KDN,
// Kdo, protonated amines, ...), copied unmodified from GMML's
// GLYCAM_06k_gmml2.lib by scripts/data/extract_glycam_gmml2.py.
pub(crate) const GLYCAM_GMML2_LIB: &str =
    include_str!("../data/amber/lib/GLYCAM_06k_gmml2_additions.lib");

// C-mannosylated tryptophan (TRC) and its alpha-D-mannopyranosyl residue (ChA),
// supplied by the repository owner; see data/amber/PROVENANCE.md.
pub(crate) const CMAN_TRP_LIB: &str = include_str!("../data/amber/lib/cman_trp.lib");
pub(crate) const CMAN_TRP_FRCMOD: &str = include_str!("../data/amber/parm/frcmod.cman_trp");

pub(crate) const PARM10: &str = include_str!("../data/amber/parm/parm10.dat");
pub(crate) const FF14SB: &str = include_str!("../data/amber/parm/frcmod.ff14SB");
pub(crate) const GLYCAM: &str = include_str!("../data/amber/parm/GLYCAM_06j.dat");
pub(crate) const TIP3P: &str = include_str!("../data/amber/parm/frcmod.tip3p");
pub(crate) const IONS_JC: &str = include_str!("../data/amber/parm/frcmod.ionsjc_tip3p");
pub(crate) const IONS_LM: &str = include_str!("../data/amber/parm/frcmod.ions234lm_126_tip3p");
pub(crate) const DNA_OL15_FRCMOD: &str = include_str!("../data/amber/parm/frcmod.DNA.OL15");

// ff19SB and the water models other than TIP3P, from AmberTools 24.8
// (`leaprc.protein.ff19SB`, `leaprc.water.{opc,opc3,spce,tip4pew}`); see
// data/amber/PROVENANCE.md.
pub(crate) const AMINO19: &str = include_str!("../data/amber/lib/amino19.lib");
pub(crate) const PARM19: &str = include_str!("../data/amber/parm/parm19.dat");
pub(crate) const FF19SB: &str = include_str!("../data/amber/parm/frcmod.ff19SB");
pub(crate) const OPC_BOX: &str = include_str!("../data/amber/lib/opcbox.off");
pub(crate) const OPC3_BOX: &str = include_str!("../data/amber/lib/opc3box.off");
pub(crate) const SPCE_BOX: &str = include_str!("../data/amber/lib/spcebox.off");
pub(crate) const TIP4PEW_BOX: &str = include_str!("../data/amber/lib/tip4pewbox.off");
pub(crate) const OPC: &str = include_str!("../data/amber/parm/frcmod.opc");
pub(crate) const OPC3: &str = include_str!("../data/amber/parm/frcmod.opc3");
pub(crate) const SPCE: &str = include_str!("../data/amber/parm/frcmod.spce");
pub(crate) const TIP4PEW: &str = include_str!("../data/amber/parm/frcmod.tip4pew");
pub(crate) const IONS_LM_OPC: &str = include_str!("../data/amber/parm/frcmod.ionslm_126_opc");
pub(crate) const IONS_LM_OPC3: &str = include_str!("../data/amber/parm/frcmod.ionslm_126_opc3");
pub(crate) const IONS_JC_SPCE: &str = include_str!("../data/amber/parm/frcmod.ionsjc_spce");
pub(crate) const IONS_LM_SPCE: &str = include_str!("../data/amber/parm/frcmod.ions234lm_126_spce");
pub(crate) const IONS_JC_TIP4PEW: &str = include_str!("../data/amber/parm/frcmod.ionsjc_tip4pew");
pub(crate) const IONS_LM_TIP4PEW: &str =
    include_str!("../data/amber/parm/frcmod.ions234lm_126_tip4pew");
