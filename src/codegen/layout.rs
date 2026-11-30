//! where each func went in the last build, its file and its number (its place in the stale flags and starts),
//! so the next build puts it in the same place. a build after a small change, a mod or an update, then writes
//! every file but the ones w/ changed funcs as it was, and compiling skips those (see compile's stamps)

use std::collections::BTreeMap;

/// what the file starts with, a layout w/o it, or another version, is left out
const VERSION: &str = "3dsrecomp layout 1";

/// a func's place, its number and the file it's in
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Place {
    pub number: u32,
    pub file: String,
}

/// every func's place, by unit (the exe is "", a module its name) then by entry (bit 0 for Thumb)
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Layout {
    units: BTreeMap<String, BTreeMap<u32, Place>>,
}

impl Layout {
    /// the layout written by write, an empty one for anything else
    pub fn read(text: &str) -> Layout {
        let mut lines = text.lines();
        if lines.next() != Some(VERSION) {
            return Layout::default();
        }
        let mut layout = Layout::default();
        let mut unit = None;
        for line in lines {
            if let Some(name) = line.strip_prefix("= ") {
                unit = Some(layout.units.entry(if name == "-" { String::new() } else { name.to_owned() }).or_default());
                continue;
            }
            let mut fields = line.split_whitespace();
            let (Some(entry), Some(number), Some(file), None) = (fields.next(), fields.next(), fields.next(), fields.next()) else {
                return Layout::default();
            };
            let (Ok(entry), Ok(number), Some(unit)) = (u32::from_str_radix(entry, 16), number.parse(), unit.as_mut()) else {
                return Layout::default();
            };
            unit.insert(entry, Place { number, file: file.to_owned() });
        }
        layout
    }

    pub fn write(&self) -> String {
        let mut text = format!("{VERSION}\n");
        for (unit, places) in &self.units {
            text.push_str(&format!("= {}\n", if unit.is_empty() { "-" } else { unit }));
            for (entry, place) in places {
                text.push_str(&format!("{entry:08X} {} {}\n", place.number, place.file));
            }
        }
        text
    }

    /// the places of unit's funcs
    pub fn unit(&self, unit: &str) -> Option<&BTreeMap<u32, Place>> {
        self.units.get(unit)
    }

    pub fn insert(&mut self, unit: &str, entry: u32, place: Place) {
        self.units.entry(unit.to_owned()).or_default().insert(entry, place);
    }

    /// every file a func is in
    pub fn files(&self) -> impl Iterator<Item = &str> {
        self.units.values().flat_map(|places| places.values().map(|place| place.file.as_str()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_layout_reads_back_what_it_wrote() {
        let mut layout = Layout::default();
        layout.insert("", 0x0010_0000, Place { number: 0, file: "code_00100000.c".to_owned() });
        layout.insert("", 0x0010_0011, Place { number: 3, file: "giant_00100011.c".to_owned() });
        layout.insert("cro/Battle.cro", 0x40, Place { number: 1, file: "code_m001_00000040.c".to_owned() });
        assert_eq!(Layout::read(&layout.write()), layout);
        assert_eq!(layout.unit("cro/Battle.cro").unwrap()[&0x40].number, 1);
        assert_eq!(layout.files().count(), 3);
    }

    #[test]
    fn a_layout_of_another_version_or_damaged_is_empty() {
        assert_eq!(Layout::read("3dsrecomp layout 0\n= -\n00100000 0 a.c\n"), Layout::default());
        assert_eq!(Layout::read(&format!("{VERSION}\n= -\n00100000 zero a.c\n")), Layout::default());
        assert_eq!(Layout::read(&format!("{VERSION}\n00100000 0 a.c\n")), Layout::default());
        assert_eq!(Layout::read(""), Layout::default());
    }
}
