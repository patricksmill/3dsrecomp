//! recompiles a title end to end, writes the C, compiles it, installs the lib
//! for the cli and for programs that run it themselves and follow its events

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::discover::{self, Analysis, Mode, Program, Source};
use crate::natives;
use crate::overrides::{self, Override};
use crate::rom::Title;
use crate::{abi, codegen, compile, Mods};

/// what happens along the way
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// the C got written
    Generated { files: usize, bytes: usize, overrides: usize },
    /// smth worth knowing that doesn't stop it
    Note(String),
    Compiled { done: usize, total: usize },
    /// the lib got linked
    Built { library: PathBuf, took: Duration },
    Installed(PathBuf),
}

/// what a build should do
#[derive(Default)]
pub struct Options<'a> {
    /// where to work (the cache if none), then the lib gets installed where hosts find it
    pub dir: Option<&'a Path>,
    /// C files of handwritten funcs, see docs/overrides.md
    pub overrides: Option<&'a Path>,
    /// overrides a host carries, each set for one revision of a title's
    /// code and left out of a library of any other.
    pub pinned: &'a [overrides::Pinned<'a>],
    /// set from elsewhere to stop it.
    pub cancel: Option<&'a AtomicBool>,
    /// code and modules a mod changes, recompiled instead of the title's own
    pub mods: Mods<'a>,
    /// the C compiler, whatever CC names or the first one around
    pub compiler: Option<compile::Compiler>,
    /// how hard compiling pushes the computer, see compile::Pace
    pub pace: compile::Pace<'a>,
}

/// the title's code as C
pub struct Generated {
    pub title: Title,
    pub dir: PathBuf,
    /// files to compile, names inside dir
    pub sources: Vec<String>,
}

/// writes the title at rom as C in the dir pick chooses, overrides included, plus what mods swap in for the title's own code and files
pub fn generate(
    rom: &Path,
    pick: impl FnOnce(&Title) -> PathBuf,
    overrides: Option<&Path>,
    pinned: &[overrides::Pinned],
    mods: Mods,
    events: &(dyn Fn(Event) + Sync),
) -> Result<Generated, String> {
    let title = Title::load(rom).map_err(|error| format!("could not load {}, {error}", rom.display()))?;
    let mut programs = crate::programs(&title, mods).map_err(|error| format!("could not read the code, {error}"))?;
    let dir = pick(&title);
    let mut files = match overrides {
        Some(path) => overrides::load(path)?,
        None => Vec::new(),
    };
    files.extend(pinned_files(title.program_id(), &programs, pinned, events)?);
    let mut replaced: Vec<Override> = files.iter().flat_map(|file| file.overrides.iter().cloned()).collect();
    for (i, file) in files.iter().enumerate() {
        if files[..i].iter().any(|earlier| earlier.path.file_name() == file.path.file_name()) {
            return Err(format!("two override files are called {}", file.path.display()));
        }
    }
    for (i, item) in replaced.iter().enumerate() {
        if replaced[..i].iter().any(|earlier| earlier.module == item.module && earlier.address == item.address) {
            return Err(format!("0x{:08X} is overridden twice", item.address));
        }
    }
    let by_hand = replaced.len();
    // the C lib's divisions run on the host as their own overrides, unless a handwritten one takes the addr
    // modules call the exe's
    let natives: Vec<natives::Native> = natives::find(&programs[0].1.text)
        .into_iter()
        .filter(|native| !replaced.iter().any(|item| item.module.is_none() && item.address == native.address))
        .collect();
    let native_source = (!natives.is_empty()).then(|| natives::source(&natives));
    if let Some(source) = &native_source {
        replaced.extend(overrides::parse(source)?);
        events(Event::Note(format!("{} of the C library's divisions run on the host", natives.len())));
    }
    // whatever an override replaces still gets generated, so it can call it
    for item in &replaced {
        let name = item.module.as_deref().unwrap_or("executable");
        let Some((_, program)) = programs.iter_mut().find(|(program, _)| program == name) else {
            return Err(format!("the title has no module called {name}"));
        };
        program.seeds.insert(0, (item.address, Source::Override));
    }

    let mut analyses: Vec<Analysis> = programs.iter().map(|(_, program)| discover::analyze(program)).collect();
    let functions = apply_hints(&title, &mut programs, &mut analyses);
    if functions > 0 {
        events(Event::Note(format!("{functions} of the places Zakuro interpreted start new functions")));
    }
    for item in &replaced {
        let index = programs.iter().position(|(name, _)| Some(name.as_str()) == item.module.as_deref()).unwrap_or(0);
        let thumb = item.address & 1 != 0;
        let found = analyses[index]
            .functions
            .values()
            .any(|f| (f.mode == Mode::Thumb) == thumb && f.labels.contains(&(item.address & !1)));
        if !found {
            events(Event::Note(format!(
                "no code at 0x{:08X} for {} to replace, so it cannot call the original",
                item.address, item.name
            )));
        }
    }
    let units: Vec<codegen::Unit> = programs
        .iter()
        .zip(&analyses)
        .enumerate()
        .map(|(i, ((name, program), analysis))| codegen::Unit { module: (i > 0).then_some(name.as_str()), program, analysis })
        .collect();
    // each func in the place the last build in dir gave it, so the files of the ones that didn't change come out the same
    let last = std::fs::read_to_string(dir.join(LAYOUT)).map(|text| codegen::Layout::read(&text)).unwrap_or_default();
    let (generated, layout) = codegen::generate_laid(&units, &replaced, &last);

    let write = |path: &Path, contents: &[u8]| {
        std::fs::write(path, contents).map_err(|error| format!("could not write {}, {error}", path.display()))
    };
    let folder = if files.is_empty() { dir.clone() } else { dir.join("hand") };
    std::fs::create_dir_all(&folder).map_err(|error| format!("could not create {}, {error}", folder.display()))?;
    remove_leftovers(&dir, &generated);
    for (name, contents) in &generated {
        write(&dir.join(name), contents.as_bytes())?;
    }
    write(&dir.join(LAYOUT), layout.write().as_bytes())?;
    let mut sources: Vec<String> = generated.iter().map(|(name, _)| name.clone()).filter(|name| name.ends_with(".c")).collect();
    for file in &files {
        let name = format!("hand/{}", file.path.file_name().unwrap_or_default().to_string_lossy());
        write(&dir.join(&name), file.source.as_bytes())?;
        sources.push(name);
    }
    if let Some(source) = &native_source {
        write(&dir.join("natives.c"), source.as_bytes())?;
        sources.push("natives.c".to_owned());
    }
    let bytes = generated.iter().map(|(_, contents)| contents.len()).sum();
    events(Event::Generated { files: generated.len(), bytes, overrides: by_hand });
    Ok(Generated { title, dir, sources })
}

/// where generate keeps the places it gave the funcs, for the next build in the same dir
pub const LAYOUT: &str = "layout.txt";

/// takes out of dir the funcs' files an earlier build wrote that this one doesn't, w/ their objects and stamps,
/// so they don't pile up. only names codegen gives, code_ and giant_ ones and the numbered ones it gave b4 those
fn remove_leftovers(dir: &Path, generated: &[(String, String)]) {
    let Ok(listing) = std::fs::read_dir(dir) else { return };
    let ours = |name: &str| {
        let stem = name.split('.').next().unwrap_or_default();
        let numbered = |prefix: &str| stem.strip_prefix(prefix).is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
        stem.starts_with("code_") || stem.starts_with("giant_") || numbered("code") || numbered("giant")
    };
    for entry in listing.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let source = name.split('.').next().map(|stem| format!("{stem}.c")).unwrap_or_default();
        if ours(&name) && !generated.iter().any(|(file, _)| *file == source) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// the files of the pinned sets for the title's executable as it is, by its
/// code's hash. a set for another revision of it is left out, and said so.
fn pinned_files(
    program_id: u64,
    programs: &[(String, Program)],
    pinned: &[overrides::Pinned],
    events: &(dyn Fn(Event) + Sync),
) -> Result<Vec<overrides::File>, String> {
    let ours: Vec<&overrides::Pinned> = pinned.iter().filter(|set| set.program_id == program_id).collect();
    let executable = programs.iter().find(|(name, _)| name == "executable").map(|(_, program)| program);
    let (Some(executable), false) = (executable, ours.is_empty()) else { return Ok(Vec::new()) };
    let hash = code_hash(executable);
    let mut files = Vec::new();
    for set in ours {
        if set.code_hash != hash {
            events(Event::Note(format!(
                "the {} overrides kept for code {:016X} stay out, this code is {hash:016X}",
                set.files.len(),
                set.code_hash
            )));
            continue;
        }
        files.extend(set.load()?);
    }
    Ok(files)
}

/// recompiles the title at rom into a library and returns where it ended
/// up, installed when the options name no dir.
pub fn build(rom: &Path, options: &Options, events: &(dyn Fn(Event) + Sync)) -> Result<PathBuf, String> {
    let compiler = compile::check(options.compiler.as_ref())?;
    let stopped = || options.cancel.is_some_and(|cancel| cancel.load(Ordering::Relaxed));
    let pick = |title: &Title| options.dir.map(Path::to_owned).unwrap_or_else(|| cache_dir(title.program_id()));
    let generated = generate(rom, pick, options.overrides, options.pinned, options.mods, events)?;
    if stopped() {
        return Err("stopped".to_owned());
    }
    let program_id = generated.title.program_id();
    let library = generated.dir.join(abi::library_name(program_id));
    let plan = compile::plan(&compiler, &generated.dir, &generated.sources);
    if options.dir.is_none() {
        if let Some(installed) = kept(program_id, plan.key) {
            events(Event::Note("nothing the library is made from changed since it was installed, so it stays".to_owned()));
            events(Event::Installed(installed.clone()));
            return Ok(installed);
        }
    }
    let total = generated.sources.len();
    if !plan.stale.is_empty() && plan.stale.len() < total {
        let shown = plan.stale.iter().take(STALE_SHOWN).cloned().collect::<Vec<_>>().join(" ");
        let more = if plan.stale.len() > STALE_SHOWN { format!(" and {} more", plan.stale.len() - STALE_SHOWN) } else { String::new() };
        events(Event::Note(format!("{} of {total} files changed since they were last compiled, {shown}{more}", plan.stale.len())));
    }
    let start = Instant::now();
    let progress = |done, total| {
        events(Event::Compiled { done, total });
        !stopped()
    };
    let reused = compile::compile(&compiler, &generated.dir, &generated.sources, &library, &progress, options.pace)?;
    if reused > 0 {
        events(Event::Note(format!("{reused} of {} files compiled as they were last time, and were used again", generated.sources.len())));
    }
    events(Event::Built { library: library.clone(), took: start.elapsed() });
    if options.dir.is_some() {
        return Ok(library);
    }
    let installed = install(&library, program_id)?;
    if let Err(error) = std::fs::write(key_path(&installed), format!("{:016X}\n", plan.key)) {
        events(Event::Note(format!("what the library was made from can't be kept, the next build links it again, {error}")));
    }
    events(Event::Installed(installed.clone()));
    Ok(installed)
}

/// how many of the files that changed a build names
const STALE_SHOWN: usize = 12;

/// where the key of what an installed lib was linked from is kept, next to it (see compile::Plan)
pub fn key_path(library: &Path) -> PathBuf {
    let mut name = library.as_os_str().to_owned();
    name.push(".built");
    PathBuf::from(name)
}

/// the title's installed lib, when it was linked from what key says, so building it again would make the same lib
/// a lib installed w/o a key, by an older build or by hand, is never taken for one
fn kept(program_id: u64, key: u64) -> Option<PathBuf> {
    let library = abi::library_dir()?.join(abi::library_name(program_id));
    let kept = std::fs::read_to_string(key_path(&library)).ok()?;
    (library.is_file() && kept.trim() == format!("{key:016X}")).then_some(library)
}

/// takes in where the emu had to interpret the title's last lib (it only ever ran code)
/// spots outside the known funcs start new ones, found by analyzing the exe again, returns how many
/// a spot inside one adds nothing, discovery already labels every way in (branch targets, returns from calls and svcs)
/// zakuro used to log where it finished a block the budget didn't cover, which as labels split hot loops into single instrs, oops
pub fn apply_hints(title: &Title, programs: &mut [(String, Program)], analyses: &mut [Analysis]) -> usize {
    let Some(index) = programs.iter().position(|(name, _)| name == "executable") else { return 0 };
    let program = &mut programs[index].1;
    let text = program.text.base..program.text.end();
    // this player's and everyone's who ran the same code
    let mut hinted = hints(title.program_id());
    hinted.extend(bundled(title.program_id(), code_hash(program)));
    hinted.retain(|&address| text.contains(&(address & !1)));
    hinted.sort_unstable();
    hinted.dedup();
    if hinted.is_empty() {
        return 0;
    }
    let outside = new_functions(&analyses[index], &hinted);
    if !outside.is_empty() {
        // plus the hints the first pass already starts a func at in their mode, the second pass goes its own way
        // and a guess could grab their spot (alpha sapphire's 0x500000 flipped from arm to a thumb pointer)
        let analysis = &analyses[index];
        let starts = hinted.iter().copied().filter(|&address| {
            analysis.functions.get(&(address & !1)).is_some_and(|f| (f.mode == Mode::Thumb) == (address & 1 != 0))
        });
        let seeds: Vec<u32> = outside.iter().copied().chain(starts).collect();
        program.seeds.extend(seeds.into_iter().map(|address| (address, Source::Hint)));
        analyses[index] = discover::analyze(program);
    }
    outside.len()
}

/// hinted spots no found func holds, they start their own funcs, odd for Thumb
pub fn new_functions(analysis: &Analysis, hinted: &[u32]) -> Vec<u32> {
    let mut owned = std::collections::HashSet::new();
    for function in analysis.functions.values() {
        let thumb = (function.mode == Mode::Thumb) as u32;
        owned.extend(function.instructions.iter().map(|&address| address | thumb));
    }
    hinted.iter().copied().filter(|address| !owned.contains(address)).collect()
}

/// addrs zakuro wrote next to a title's lib, ones it interpreted for lack of code, odd for Thumb
pub fn hints(program_id: u64) -> Vec<u32> {
    let Some(dir) = abi::library_dir() else { return Vec::new() };
    let path = dir.join(abi::library_name(program_id)).with_extension("hints");
    std::fs::read_to_string(path).map(|text| read_hints(&text)).unwrap_or_default()
}

/// the addrs in a hints file
pub fn read_hints(text: &str) -> Vec<u32> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .filter_map(|line| u32::from_str_radix(line.trim_start_matches("0x"), 16).ok())
        .collect()
}

/// where players' runs hit code the analysis misses, gathered from their hints, by game and code version
const BUNDLED: &str = include_str!("../hints.txt");

/// hash of a title's exe code (FNV1a over its bytes) so one revision's hints stay out of another's
pub fn code_hash(program: &Program) -> u64 {
    program.text.bytes.iter().fold(0xCBF2_9CE4_8422_2325, |hash, &byte| (hash ^ byte as u64).wrapping_mul(0x0100_0000_01B3))
}

/// the list's hints for a title's code
pub fn bundled(program_id: u64, hash: u64) -> Vec<u32> {
    section(BUNDLED, program_id, hash)
}

/// addrs under a list's header for a title's code
fn section(list: &str, program_id: u64, hash: u64) -> Vec<u32> {
    let mut taking = false;
    let mut found = Vec::new();
    for line in list.lines().map(str::trim).filter(|line| !line.is_empty() && !line.starts_with('#')) {
        if let Some(header) = line.strip_prefix('=') {
            let mut fields = header.split_whitespace().map(|field| u64::from_str_radix(field, 16).ok());
            taking = fields.next().flatten() == Some(program_id) && fields.next().flatten() == Some(hash);
        } else if taking {
            found.extend(u32::from_str_radix(line.trim_start_matches("0x"), 16).ok());
        }
    }
    found
}

/// where build works on a title whose lib it installs
pub fn cache_dir(program_id: u64) -> PathBuf {
    let var = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty()).map(PathBuf::from);
    let base = if cfg!(windows) {
        var("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        var("HOME").map(|home| home.join("Library/Caches"))
    } else {
        var("XDG_CACHE_HOME").or_else(|| var("HOME").map(|home| home.join(".cache")))
    };
    base.unwrap_or_else(std::env::temp_dir).join("3dsrecomp").join(format!("{program_id:016X}"))
}

/// copies the lib to where hosts look, under another name first so a host running the old one keeps it
pub fn install(library: &Path, program_id: u64) -> Result<PathBuf, String> {
    let dir = abi::library_dir().ok_or("there is no place to install the library")?;
    let target = dir.join(abi::library_name(program_id));
    let partial = target.with_extension(format!("{}.new", std::env::consts::DLL_EXTENSION));
    // the old lib's key goes first, so it's never taken for the new lib's, or for an old one put back
    let _ = std::fs::remove_file(key_path(&target));
    std::fs::create_dir_all(&dir)
        .and_then(|()| std::fs::copy(library, &partial))
        .and_then(|_| step_aside(&target))
        .and_then(|()| std::fs::rename(&partial, &target))
        .map_err(|error| format!("could not install {}, {error}", target.display()))?;
    Ok(target)
}

/// moves the lib at target out of the way, if there is one
/// windows refuses to replace a lib a running game loaded but lets you rename it, the game keeps using it till it loads the new one
/// older moved ones go away once nothing holds them
fn step_aside(target: &Path) -> std::io::Result<()> {
    if !cfg!(windows) || !target.exists() {
        return Ok(());
    }
    let aside = |n: u32| target.with_extension(format!("{}.old{n}", std::env::consts::DLL_EXTENSION));
    for n in 0..16 {
        // still loaded, or not there
        let _ = std::fs::remove_file(aside(n));
    }
    let free = (0..16).map(aside).find(|path| !path.exists()).unwrap_or_else(|| aside(16));
    std::fs::rename(target, free)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// a game's hints in the list go to the code they were gathered on, a revision or update w/ other code gets none
    #[test]
    fn the_list_gives_hints_to_the_code_they_are_for() {
        let list = "# a note\n= 0004000000033500 00000000000000AB\n00100000\n00100011\n\n= 0004000000033500 00000000000000AC\n00200000\n";
        assert_eq!(section(list, 0x0004_0000_0003_3500, 0xAB), [0x0010_0000, 0x0010_0011]);
        assert_eq!(section(list, 0x0004_0000_0003_3500, 0xAC), [0x0020_0000]);
        assert!(section(list, 0x0004_0000_0003_3600, 0xAB).is_empty());
        assert!(section(list, 0x0004_0000_0003_3500, 0xAD).is_empty());
    }

    #[test]
    fn every_line_of_the_list_reads() {
        for line in BUNDLED.lines().map(str::trim).filter(|line| !line.is_empty() && !line.starts_with('#')) {
            match line.strip_prefix('=') {
                Some(header) => {
                    let fields: Vec<&str> = header.split_whitespace().collect();
                    assert!(fields.len() >= 2, "{line}");
                    assert!(u64::from_str_radix(fields[0], 16).is_ok() && u64::from_str_radix(fields[1], 16).is_ok(), "{line}");
                }
                None => assert!(u32::from_str_radix(line, 16).is_ok(), "{line}"),
            }
        }
    }
    use crate::cro::tests::named;
    use crate::rom::tests::rom;

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    /// a piece of code as the tables write it, w/ its bytes' hash
    fn piece(start: u32, end: u32, bytes: &[u8]) -> String {
        let mut hash = abi::CodeHash::default();
        hash.add(bytes);
        format!("{{0x{start:08X}u, 0x{end:08X}u, 0x{:016X}ull}},", hash.value())
    }

    /// code made w/ a mod's code and modules says it came from them, so a host running the mod finds nothing stale
    #[test]
    fn generating_with_mods_makes_code_of_what_they_change() {
        let (own, modded) = ([0xE3A0_0000, 0xE12F_FF1E], [0xE3A0_0001, 0xE12F_FF1E]);
        let path = rom("generate-mods", &bytes(&own), &[("cro/Battle.cro", &named("Battle", &own))]);
        let dir = std::env::temp_dir().join(format!("3dsrecomp-generate-mods-{}", std::process::id()));
        let (code, module) = (bytes(&modded), named("Battle", &modded));
        let romfs = |path: &str| (path == "cro/Battle.cro").then(|| module.clone());
        let tables = |mods: Mods| {
            generate(&path, |_| dir.clone(), None, &[], mods, &|_| {}).unwrap();
            std::fs::read_to_string(dir.join("entries.c")).unwrap()
        };

        let tables_modded = tables(Mods { code: Some(&code), romfs: Some(&romfs), ..Mods::default() });
        // the exe's func and the module's, a piece each
        assert!(tables_modded.contains(&piece(0x0010_0000, 0x0010_0008, &code)), "{tables_modded}");
        assert!(tables_modded.contains(&piece(0x200, 0x208, &code)), "{tables_modded}");
        let plain = tables(Mods::default());
        assert!(plain.contains(&piece(0x0010_0000, 0x0010_0008, &bytes(&own))), "{plain}");
        assert!(plain.contains(&piece(0x200, 0x208, &bytes(&own))), "{plain}");

        std::fs::remove_dir_all(dir).unwrap();
        std::fs::remove_file(path).unwrap();
    }

    /// a pinned set goes into the library of the code it was checked
    /// against, and only that one's: another revision's gets a note.
    #[test]
    fn pinned_overrides_go_only_with_their_code() {
        let own = [0xE3A0_0000, 0xE12F_FF1E];
        let path = rom("generate-pinned", &bytes(&own), &[]);
        let dir = std::env::temp_dir().join(format!("3dsrecomp-generate-pinned-{}", std::process::id()));
        let title = Title::load(&path).unwrap();
        let programs = crate::programs(&title, Mods::default()).unwrap();
        let hash = code_hash(&programs.iter().find(|(name, _)| name == "executable").unwrap().1);
        let source = "#include \"overrides.h\"\nRECOMP_OVERRIDE(0x00100000) { RETURN_TO(ctx->r[14]); }\n";
        let files = [("kept.c", source)];
        let set = |code_hash| overrides::Pinned { program_id: title.program_id(), code_hash, files: &files };
        let notes = std::sync::Mutex::new(Vec::new());
        let events = |event: Event| {
            if let Event::Note(note) = event {
                notes.lock().unwrap().push(note);
            }
        };
        let run = |pinned: &[overrides::Pinned]| {
            let _ = std::fs::remove_dir_all(&dir);
            generate(&path, |_| dir.clone(), None, pinned, Mods::default(), &events).map(|generated| generated.sources)
        };

        let sources = run(&[set(hash)]).unwrap();
        assert!(sources.contains(&"hand/kept.c".to_owned()), "{sources:?}");
        assert_eq!(std::fs::read_to_string(dir.join("hand/kept.c")).unwrap(), source);

        let sources = run(&[set(hash ^ 1)]).unwrap();
        assert!(!sources.iter().any(|name| name.starts_with("hand/")), "{sources:?}");
        assert!(notes.lock().unwrap().iter().any(|note| note.contains("stay out")), "{:?}", notes.lock().unwrap());

        let other = overrides::Pinned { program_id: title.program_id() ^ 1, ..set(hash) };
        assert!(!run(&[other]).unwrap().iter().any(|name| name.starts_with("hand/")));

        let twice = run(&[set(hash), set(hash)]).err().unwrap();
        assert!(twice.contains("two override files"), "{twice}");
        let again = [("again.c", source)];
        let twice = run(&[set(hash), overrides::Pinned { files: &again, ..set(hash) }]).err().unwrap();
        assert!(twice.contains("overridden twice"), "{twice}");

        let _ = std::fs::remove_dir_all(dir);
        std::fs::remove_file(path).unwrap();
    }
}
