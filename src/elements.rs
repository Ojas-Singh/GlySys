//! The elements: symbol and standard atomic weight, one table for every
//! mass GlySys assigns from an element (small molecules typed by the generic
//! force field; any atom type a parameter file gives no mass).

/// Symbol and standard atomic weight (IUPAC abridged values, five
/// significant figures; for an element without a stable isotope, the mass
/// number of its longest-lived isotope), by atomic number 1-96.
const ELEMENTS: [(&str, f64); 96] = [
    ("H", 1.008),
    ("He", 4.0026),
    ("Li", 6.94),
    ("Be", 9.0122),
    ("B", 10.81),
    ("C", 12.011),
    ("N", 14.007),
    ("O", 15.999),
    ("F", 18.998),
    ("Ne", 20.180),
    ("Na", 22.990),
    ("Mg", 24.305),
    ("Al", 26.982),
    ("Si", 28.085),
    ("P", 30.974),
    ("S", 32.06),
    ("Cl", 35.45),
    ("Ar", 39.95),
    ("K", 39.098),
    ("Ca", 40.078),
    ("Sc", 44.956),
    ("Ti", 47.867),
    ("V", 50.942),
    ("Cr", 51.996),
    ("Mn", 54.938),
    ("Fe", 55.845),
    ("Co", 58.933),
    ("Ni", 58.693),
    ("Cu", 63.546),
    ("Zn", 65.38),
    ("Ga", 69.723),
    ("Ge", 72.630),
    ("As", 74.922),
    ("Se", 78.971),
    ("Br", 79.904),
    ("Kr", 83.798),
    ("Rb", 85.468),
    ("Sr", 87.62),
    ("Y", 88.906),
    ("Zr", 91.224),
    ("Nb", 92.906),
    ("Mo", 95.95),
    ("Tc", 98.0),
    ("Ru", 101.07),
    ("Rh", 102.91),
    ("Pd", 106.42),
    ("Ag", 107.87),
    ("Cd", 112.41),
    ("In", 114.82),
    ("Sn", 118.71),
    ("Sb", 121.76),
    ("Te", 127.60),
    ("I", 126.90),
    ("Xe", 131.29),
    ("Cs", 132.91),
    ("Ba", 137.33),
    ("La", 138.91),
    ("Ce", 140.12),
    ("Pr", 140.91),
    ("Nd", 144.24),
    ("Pm", 145.0),
    ("Sm", 150.36),
    ("Eu", 151.96),
    ("Gd", 157.25),
    ("Tb", 158.93),
    ("Dy", 162.50),
    ("Ho", 164.93),
    ("Er", 167.26),
    ("Tm", 168.93),
    ("Yb", 173.05),
    ("Lu", 174.97),
    ("Hf", 178.49),
    ("Ta", 180.95),
    ("W", 183.84),
    ("Re", 186.21),
    ("Os", 190.23),
    ("Ir", 192.22),
    ("Pt", 195.08),
    ("Au", 196.97),
    ("Hg", 200.59),
    ("Tl", 204.38),
    ("Pb", 207.2),
    ("Bi", 208.98),
    ("Po", 209.0),
    ("At", 210.0),
    ("Rn", 222.0),
    ("Fr", 223.0),
    ("Ra", 226.0),
    ("Ac", 227.0),
    ("Th", 232.04),
    ("Pa", 231.04),
    ("U", 238.03),
    ("Np", 237.0),
    ("Pu", 244.0),
    ("Am", 243.0),
    ("Cm", 247.0),
];

/// The standard atomic weight of an element, by atomic number (`None` for 0,
/// a virtual site, and beyond curium).
pub fn standard_atomic_weight(atomic_number: u8) -> Option<f64> {
    let index = usize::from(atomic_number).checked_sub(1)?;
    ELEMENTS.get(index).map(|&(_, weight)| weight)
}

/// The symbol of an element, by atomic number.
pub(crate) fn symbol(atomic_number: u8) -> Option<&'static str> {
    let index = usize::from(atomic_number).checked_sub(1)?;
    ELEMENTS.get(index).map(|&(symbol, _)| symbol)
}

/// The atomic number of an element symbol (case-insensitive; D is hydrogen).
pub(crate) fn atomic_number(symbol: &str) -> Option<u8> {
    let symbol = symbol.trim();
    if symbol.eq_ignore_ascii_case("D") {
        return Some(1);
    }
    ELEMENTS
        .iter()
        .position(|(known, _)| known.eq_ignore_ascii_case(symbol))
        .map(|index| index as u8 + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_element_has_a_symbol_and_a_positive_weight() {
        for z in 1..=96u8 {
            let weight = standard_atomic_weight(z).unwrap();
            assert!(weight > 0.0);
            assert_eq!(atomic_number(ELEMENTS[usize::from(z) - 1].0), Some(z));
        }
        // Weights grow with the atomic number, apart from the known
        // inversions (Ar/K, Co/Ni, Te/I, Th/Pa, U/Np, Pu/Am).
        let inversions = [19, 28, 53, 91, 93, 95];
        for z in 2..=96u8 {
            if !inversions.contains(&z) {
                assert!(
                    standard_atomic_weight(z) > standard_atomic_weight(z - 1),
                    "{z}"
                );
            }
        }
        assert_eq!(standard_atomic_weight(0), None);
        assert_eq!(standard_atomic_weight(97), None);
        assert_eq!(atomic_number("br"), Some(35));
        assert_eq!(atomic_number("D"), Some(1));
        assert_eq!(symbol(35), Some("Br"));
        assert_eq!(symbol(0), None);
    }
}
