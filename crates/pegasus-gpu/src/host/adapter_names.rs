//! What an adapter's description says about the card.

/// Whether an adapter description names an NVIDIA Blackwell card. The
/// professional cards say "Blackwell" outright. The GeForce ones are the
/// RTX 50 series, whose names share their start with older professional
/// cards: the Quadro RTX 5000 (Turing) and the RTX 5000 Ada Generation.
pub(crate) fn names_a_blackwell_card(adapter_text: &str) -> bool {
    let name = adapter_text.to_ascii_uppercase();
    if name.contains("BLACKWELL") {
        return true;
    }
    let older_professional = name.contains("QUADRO")
        || name.contains("RTX 5000")
        || name
            .split(|ch: char| !ch.is_ascii_alphanumeric())
            .any(|word| word == "ADA");
    !older_professional && name.contains("RTX 50")
}

#[cfg(test)]
mod tests {
    use super::names_a_blackwell_card as blackwell;

    #[test]
    fn rtx_50_and_named_blackwell_cards_count_and_older_ones_do_not() {
        let geforce = ["5060 Laptop GPU", "5070", "5070 Ti", "5080"]
            .map(|model| format!("NVIDIA GeForce RTX {model}"));
        let mut yes = geforce.to_vec();
        yes.push("NVIDIA RTX PRO 6000 Blackwell Workstation Edition".to_owned());
        let older = ["4070 Ti SUPER", "4060 Ti", "3070 Ti"]
            .map(|model| format!("NVIDIA GeForce RTX {model}"));
        let mut no = older.to_vec();
        no.push("Quadro RTX 5000".to_owned());
        no.push(format!("NVIDIA RTX {} Ada Generation", 5000));
        for name in &yes {
            assert!(blackwell(name), "{name}");
        }
        for name in &no {
            assert!(!blackwell(name), "{name}");
        }
    }
}
