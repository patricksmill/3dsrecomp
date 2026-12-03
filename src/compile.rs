//! compiles the generated C into a shared lib for hosts or a static one programs link in
//! one compiler per core as long as memory holds out

use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::{Condvar, Mutex};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

/// floats must round exactly like the interpreter, so nothing gets fused into a multiply add
/// the optimization level goes first, see Optimization. -g0 bc zig cc adds debug info unasked, which on Kid Icarus
/// made its lib 1.87 GB instead of 335 MB and its compile ~20% slower
const FLAGS: &[&str] = &["-ffp-contract=off", "-fno-math-errno", "-w", "-g0"];
/// stuff that only matters for ELF and Mach O, windows compilers refuse or ignore it
const UNIX_FLAGS: &[&str] = &["-fPIC", "-fvisibility=hidden"];

/// gcc collects garbage way less often on a box w/ lots of RAM, then one generated file peaked at 7.8 GB instead of 4.8
const GCC_FLAGS: &[&str] = &["--param", "ggc-min-expand=20", "--param", "ggc-min-heapsize=65536"];

/// roughly how many bytes a compiler peaks at per byte of generated C, w/ room to spare. on Kid Icarus's code gcc 16 w/ GCC_FLAGS
/// took 146 for a 1.2 MB file, the usual size, and 234 for its biggest, 4.3 MB, clang 22 ~155 for both. 600 kept a box w/ 8 GB
/// compiling the biggest files one at a time
const MEMORY_PER_BYTE: u64 = 300;

/// a giant func's file (see codegen's GIANT) compiled w/o optimizing goes by its own measure: gcc 16 at -O0 peaked
/// at ~500 bytes per byte for the biggest, 1.47 GB for 4.3 MB, but 563 MB for one of 400 KB, so each gets a floor too
const GIANT_MEMORY_PER_BYTE: u64 = 500;
const GIANT_MEMORY_FLOOR: u64 = 640 << 20;

/// roughly the most memory compiling the file at path takes
fn memory_needed(path: &Path) -> u64 {
    let bytes = std::fs::metadata(path).map_or(0, |m| m.len());
    let giant = path.file_name().is_some_and(|name| name.to_string_lossy().starts_with(crate::codegen::GIANT_FILE));
    if giant { (bytes * GIANT_MEMORY_PER_BYTE).max(GIANT_MEMORY_FLOOR) } else { bytes * MEMORY_PER_BYTE }
}

/// memory to leave for everything else
const RESERVE: u64 = 1 << 30;

/// what progress hears after each file (done, total), answers whether to go on
pub type Progress<'a> = &'a (dyn Fn(usize, usize) -> bool + Sync);

/// how hard compiling pushes the computer
#[derive(Debug, Clone, Copy, Default)]
pub enum Pace<'a> {
    /// a compiler per core, at normal priority
    #[default]
    Full,
    /// compilers below normal priority, one per core but for a core left free while playing says a game
    /// is being played, or always w/o it. the free core's compiler finishes its file first, and starts
    /// again within a second of the game stopping
    Background { playing: Option<&'a AtomicBool> },
}

impl Pace<'_> {
    fn background(&self) -> bool {
        matches!(self, Pace::Background { .. })
    }

    /// should the compiler of the last core leave it free for now
    fn spare(&self) -> bool {
        match self {
            Pace::Full => false,
            Pace::Background { playing } => playing.is_none_or(|playing| playing.load(Ordering::Relaxed)),
        }
    }
}

/// how often the compiler of a core left free looks whether it can have it back
const SPARE_CHECK: Duration = Duration::from_secs(1);

/// how hard the compiler optimizes the generated C
/// O1 compiles faster than O2 (~20% w/ zig cc on Kid Icarus, more w/ LLVM-MinGW clang), which matters most on slow machines (a Steam Deck), and
/// on Kid Icarus its code ran as fast in UprisingHack's benchmarks, so a host can pick it
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Optimization {
    O1,
    #[default]
    O2,
}

impl Optimization {
    /// zig cc turns -O1 into -O2 (its ReleaseFast) b4 clang sees it, and w/o an -O at all it builds Debug w/ sanitizers,
    /// so for zig -O2 stays and clang gets -O1 behind it, the last -O clang sees being the one it uses
    fn flags(self, zig: bool) -> &'static [&'static str] {
        match (self, zig) {
            (Optimization::O1, true) => &["-O2", "-Xclang", "-O1"],
            (Optimization::O1, false) => &["-O1"],
            (Optimization::O2, _) => &["-O2"],
        }
    }
}

/// a C compiler, the program plus args that go first (none for gcc, cc for zig, whose compiler is zig cc),
/// and the optimization level it compiles at
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Compiler {
    pub program: PathBuf,
    pub leading: Vec<String>,
    pub optimization: Optimization,
}

impl Compiler {
    pub fn new(program: impl Into<PathBuf>, leading: &[&str]) -> Compiler {
        Compiler { program: program.into(), leading: leading.iter().map(|arg| arg.to_string()).collect(), optimization: Optimization::default() }
    }

    /// the same compiler at another optimization level
    pub fn optimizing(self, optimization: Optimization) -> Compiler {
        Compiler { optimization, ..self }
    }

    /// whatever CC names, else the first usual one that runs
    /// on windows MinGW's gcc comes first, it links a DLL w/ nothing else installed
    pub fn find() -> Option<Compiler> {
        if let Some(named) = std::env::var("CC").ok().filter(|named| !named.trim().is_empty()) {
            return Some(Compiler::named(&named));
        }
        let compilers: &[&str] = if cfg!(windows) { &["gcc", "clang", "cc"] } else { &["cc", "gcc", "clang"] };
        compilers.iter().map(|name| Compiler::new(name, &[])).find(Compiler::runs)
    }

    /// what CC holds, a program or a program plus leading args split by spaces, like zig cc
    fn named(value: &str) -> Compiler {
        if Path::new(value).exists() {
            return Compiler::new(value, &[]);
        }
        let mut words = value.split_whitespace();
        let program = words.next().unwrap_or(value);
        Compiler { program: program.into(), leading: words.map(str::to_owned).collect(), optimization: Optimization::default() }
    }

    /// does it run, asked for its version
    pub fn runs(&self) -> bool {
        self.command().arg("--version").stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success())
    }

    /// a command that runs it, leading args included
    fn command(&self) -> Command {
        let mut command = Command::new(&self.program);
        hide_window(&mut command);
        command.args(&self.leading);
        command
    }

    /// what it says its version is, empty if it doesn't
    fn version(&self) -> String {
        let output = self.command().arg("--version").output();
        output.map(|output| String::from_utf8_lossy(&output.stdout).into_owned()).unwrap_or_default()
    }

    /// is it gcc, the others refuse its garbage options
    fn is_gcc(&self) -> bool {
        self.version().contains("Free Software Foundation")
    }

    /// is it zig cc
    fn is_zig(&self) -> bool {
        self.program.file_stem().is_some_and(|stem| stem == "zig") && self.leading.first().is_some_and(|arg| arg == "cc")
    }

    /// how it's called, for messages
    pub fn describe(&self) -> String {
        std::iter::once(self.program.display().to_string()).chain(self.leading.iter().cloned()).collect::<Vec<_>>().join(" ")
    }
}

/// on windows, a console program started by a host w/ no console of its own (a game's window) gets a console window
/// of its own, which pops up over the game and takes focus, so it runs w/o one instead
pub fn hide_window(command: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = command;
}

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// makes command run below normal priority so a game being played keeps the cpu while it compiles
#[cfg(unix)]
fn lower(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    // safe bc setpriority is fine to call between fork and exec
    unsafe {
        command.pre_exec(|| {
            libc::setpriority(libc::PRIO_PROCESS, 0, 10);
            Ok(())
        });
    }
}

#[cfg(windows)]
fn lower(command: &mut Command) {
    use std::os::windows::process::CommandExt;
    const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
    // creation_flags replaces the flags, so the hidden window has to be asked for again
    command.creation_flags(CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS);
}

#[cfg(not(any(unix, windows)))]
fn lower(_: &mut Command) {}

/// memory the system can spare, MemAvailable on linux and free physical memory on windows, or none if it can't tell
fn spare_memory() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let info = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = info.lines().find(|line| line.starts_with("MemAvailable:"))?;
        let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kib * 1024)
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatus {
            length: u32,
            load: u32,
            total_physical: u64,
            available_physical: u64,
            total_page_file: u64,
            available_page_file: u64,
            total_virtual: u64,
            available_virtual: u64,
            available_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
        }
        // safe bc the struct is MEMORYSTATUSEX w/ its length filled in
        unsafe {
            let mut status: MemoryStatus = std::mem::zeroed();
            status.length = std::mem::size_of::<MemoryStatus>() as u32;
            (GlobalMemoryStatusEx(&mut status) != 0).then_some(status.available_physical)
        }
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    None
}

/// the compiler to build with, the given one or else whatever find() picks, if it runs
pub fn check(given: Option<&Compiler>) -> Result<Compiler, String> {
    let compiler = given.cloned().or_else(Compiler::find);
    if let Some(compiler) = compiler.as_ref().filter(|compiler| compiler.runs()) {
        return Ok(compiler.clone());
    }
    let name = compiler.map(|compiler| compiler.describe()).unwrap_or_else(|| if cfg!(windows) { "gcc" } else { "cc" }.to_owned());
    let suggestion = if cfg!(windows) {
        "install MinGW-w64's gcc, from MSYS2 or WinLibs, or LLVM's clang"
    } else {
        "install one such as gcc or clang"
    };
    Err(format!("there is no C compiler ({name}), {suggestion}, or name it in CC"))
}

/// compiles sources (names inside dir) at pace and links them into library, telling progress after each one
/// returns how many objects it took from an earlier build, see objects
pub fn compile(compiler: &Compiler, dir: &Path, sources: &[String], library: &Path, progress: Progress, pace: Pace) -> Result<usize, String> {
    let (objects, reused) = objects_reusing(compiler, dir, sources, progress, pace)?;
    shared(compiler, &objects, library)?;
    Ok(reused)
}

/// compiles sources (names inside dir) each into an object next to it, stopping when progress says so
/// a compiler starts once spare memory holds what it'll likely take, and one always runs
/// so a low memory box builds slower instead of going oom
/// an object an earlier build made from the same source, headers, compiler and flags gets used again, see Stamp
pub fn objects(compiler: &Compiler, dir: &Path, sources: &[String], progress: Progress, pace: Pace) -> Result<Vec<PathBuf>, String> {
    objects_reusing(compiler, dir, sources, progress, pace).map(|(objects, _)| objects)
}

/// the flags compiler compiles w/, and what goes in every stamp: which compiler it is and those flags
fn compiling(compiler: &Compiler) -> (Vec<&'static str>, String) {
    let version = compiler.version();
    let gcc = version.contains("Free Software Foundation");
    let flags: Vec<&str> = [compiler.optimization.flags(compiler.is_zig()), FLAGS, if gcc { GCC_FLAGS } else { &[] }, if cfg!(windows) { &[][..] } else { UNIX_FLAGS }].concat();
    let compiling = format!("{}\n{}", identity(compiler, &version), flags.join(" "));
    (flags, compiling)
}

/// which compiler it is, by its program's name, its leading args and its version, not the folder it's in,
/// so the same Zig downloaded into another folder (a portable copy's, a launcher's) uses the objects again.
/// clang's version names its folder, that line goes. one that gives no version is known by its whole path
fn identity(compiler: &Compiler, version: &str) -> String {
    let version: Vec<&str> = version.lines().filter(|line| !line.trim_start().starts_with("InstalledDir:")).collect();
    let version = version.join("\n");
    if version.trim().is_empty() {
        return format!("{}\n", compiler.describe());
    }
    let name = compiler.program.file_name().map_or_else(|| compiler.program.display().to_string(), |name| name.to_string_lossy().into_owned());
    let named = std::iter::once(name).chain(compiler.leading.iter().cloned()).collect::<Vec<_>>().join(" ");
    format!("{named}\n{version}")
}

/// what linking sources would make, w/o compiling anything: a key, the same for the same sources, headers,
/// compiler, flags and linking, and the sources whose objects aren't there for what they are now
pub struct Plan {
    pub key: u64,
    pub stale: Vec<String>,
}

/// the plan for linking sources (names inside dir) w/ compiler, see Plan
pub fn plan(compiler: &Compiler, dir: &Path, sources: &[String]) -> Plan {
    let (_, compiling) = compiling(compiler);
    let mut key = recomp_abi::CodeHash::default();
    // shared's own args, which follow the compiler
    key.add(if cfg!(windows) && compiling.contains("Free Software Foundation") { b"-static-libgcc -shared\n" } else { b"-shared\n" });
    let mut stale = Vec::new();
    for source in sources {
        let stamp = Stamp::of(dir, source, &compiling);
        key.add(source.as_bytes());
        key.add(b"\n");
        key.add(stamp.text().as_bytes());
        if !stamp.matches() {
            stale.push(source.clone());
        }
    }
    Plan { key: key.value(), stale }
}

/// objects, plus how many of them it used again
fn objects_reusing(compiler: &Compiler, dir: &Path, sources: &[String], progress: Progress, pace: Pace) -> Result<(Vec<PathBuf>, usize), String> {
    let (flags, compiling) = compiling(compiler);
    let stamps: Vec<Stamp> = sources.iter().map(|source| Stamp::of(dir, source, &compiling)).collect();
    let jobs = std::thread::available_parallelism().map_or(4, |n| n.get());
    let budget = spare_memory().map(|spare| spare.saturating_sub(RESERVE));
    let needs: Vec<u64> = sources.iter().map(|source| memory_needed(&dir.join(source))).collect();
    // biggest first, so none of them starts last and holds the others up, the ones an earlier build made left out
    let mut order: Vec<usize> = (0..sources.len()).filter(|&i| !stamps[i].matches()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(needs[i]));
    let reused = sources.len() - order.len();
    if reused > 0 && !progress(reused, sources.len()) {
        return Err("stopped".to_owned());
    }

    // next in order to start, plus memory and compilers in use
    let state = Mutex::new((0usize, 0u64, 0usize));
    let freed = Condvar::new();
    let done = AtomicUsize::new(reused);
    let stopped = AtomicBool::new(false);
    let failures = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for worker in 0..jobs {
            // the last core's compiler, the one a game being played gets, unless it's the only one
            let spare = worker > 0 && worker == jobs - 1;
            let (state, freed, done, stopped, failures, order, needs, flags, stamps) =
                (&state, &freed, &done, &stopped, &failures, &order, &needs, &flags, &stamps);
            scope.spawn(move || loop {
                let index = {
                    let mut state = state.lock().unwrap();
                    loop {
                        let (next, using, running) = *state;
                        if stopped.load(Ordering::Relaxed) || next == order.len() {
                            break None;
                        }
                        let index = order[next];
                        let held = spare && pace.spare();
                        if !held && (running == 0 || budget.is_none_or(|budget| using + needs[index] <= budget)) {
                            *state = (next + 1, using + needs[index], running + 1);
                            break Some(index);
                        }
                        state = if held { freed.wait_timeout(state, SPARE_CHECK).unwrap().0 } else { freed.wait(state).unwrap() };
                    }
                };
                let Some(index) = index else { break };
                let source = &sources[index];
                let path = dir.join(source);
                let mut command = compiler.command();
                if pace.background() {
                    lower(&mut command);
                }
                stamps[index].clear();
                let status = command
                    .args(flags)
                    .arg("-I")
                    .arg(dir)
                    .arg("-c")
                    .arg(&path)
                    .arg("-o")
                    .arg(path.with_extension("o"))
                    .status();
                if status.is_ok_and(|s| s.success()) {
                    stamps[index].write();
                } else {
                    failures.lock().unwrap().push(source.clone());
                }
                if !progress(done.fetch_add(1, Ordering::Relaxed) + 1, sources.len()) {
                    stopped.store(true, Ordering::Relaxed);
                }
                let mut state = state.lock().unwrap();
                state.1 -= needs[index];
                state.2 -= 1;
                freed.notify_all();
            });
        }
    });
    if stopped.into_inner() {
        return Err("stopped".to_owned());
    }
    let failures = failures.into_inner().unwrap();
    if !failures.is_empty() {
        return Err(format!("{} failed to compile, {}", failures.len(), failures.join(" ")));
    }
    Ok((sources.iter().map(|source| dir.join(source).with_extension("o")).collect(), reused))
}

/// what an object was made from, written next to it as name.stamp once it's made: a hash of its source, the headers
/// the source includes, the compiler's name and version and the flags. an object whose stamp says the same as now
/// gets used again, so a build after a small change compiles only the files that changed
/// the prototype headers (functions.h, m001_functions.h...) are left out: every func is uint32_t f(Context *), a source
/// names whatever it calls, and one calling a func that's gone is a changed source, so a header w/ funcs added or gone
/// makes the same object of a source that didn't change
struct Stamp {
    path: PathBuf,
    object: PathBuf,
    hash: u64,
}

impl Stamp {
    fn of(dir: &Path, source: &str, compiling: &str) -> Stamp {
        let path = dir.join(source);
        let mut hash = recomp_abi::CodeHash::default();
        let mut add = |bytes: &[u8]| {
            hash.add(&(bytes.len() as u64).to_le_bytes());
            hash.add(bytes);
        };
        add(compiling.as_bytes());
        let text = std::fs::read(&path).unwrap_or_default();
        add(&text);
        // quoted includes, from the source's folder or else dir, as the compiler looks for them
        let folder = path.parent().unwrap_or(dir);
        for line in String::from_utf8_lossy(&text).lines().filter(|line| line.starts_with("#include \"")) {
            let Some(header) = line["#include \"".len()..].split('"').next() else { continue };
            if header.ends_with("functions.h") {
                continue;
            }
            add(header.as_bytes());
            add(&std::fs::read(folder.join(header)).or_else(|_| std::fs::read(dir.join(header))).unwrap_or_default());
        }
        Stamp { path: path.with_extension("stamp"), object: path.with_extension("o"), hash: hash.value() }
    }

    fn text(&self) -> String {
        format!("{:016X}\n", self.hash)
    }

    /// is there an object made from what the source is made from now
    fn matches(&self) -> bool {
        self.object.exists() && std::fs::read_to_string(&self.path).is_ok_and(|stamp| stamp == self.text())
    }

    /// b4 compiling, so an object a compile stopped or failed partway thru never gets taken for one that's whole
    fn clear(&self) {
        let _ = std::fs::remove_file(&self.path);
    }

    fn write(&self) {
        let _ = std::fs::write(&self.path, self.text());
    }
}

/// links objects into a shared lib, on windows gcc's runtime goes in too so the DLL needs no buddies
pub fn shared(compiler: &Compiler, objects: &[PathBuf], library: &Path) -> Result<(), String> {
    let mut command = compiler.command();
    if cfg!(windows) && compiler.is_gcc() {
        command.arg("-static-libgcc");
    }
    let library = std::path::absolute(library).map_err(|e| format!("linking failed, {e}"))?;
    let objects = from_folder(&mut command, objects);
    finished(command.arg("-shared").arg("-o").arg(library).args(objects).status(), "linking")
}

/// has command run in the folder objects are all in, or under, and gives
/// their paths from there, hand/scalar.o for an override's, their whole
/// paths when they share no folder. a command line on Windows holds 32767
/// characters, which the whole paths of the 600 objects of Monster Hunter 3
/// Ultimate or Pokémon Sun pass, and the 529 of Kid Icarus with overrides.
fn from_folder(command: &mut Command, objects: &[PathBuf]) -> Vec<PathBuf> {
    match common_folder(objects) {
        Some((folder, relative)) => {
            command.current_dir(folder);
            relative
        }
        None => objects.to_vec(),
    }
}

/// the folder nearest the root of those the objects are in, when every one
/// is in it or under it, with their paths from it.
fn common_folder(objects: &[PathBuf]) -> Option<(PathBuf, Vec<PathBuf>)> {
    let folder = objects
        .iter()
        .filter_map(|object| object.parent())
        .filter(|folder| !folder.as_os_str().is_empty())
        .min_by_key(|folder| folder.components().count())?;
    let relative = objects.iter().map(|object| object.strip_prefix(folder).ok().map(Path::to_owned)).collect::<Option<Vec<_>>>()?;
    Some((folder.to_owned(), relative))
}

/// what a tool's run came to, an error saying why when it failed.
fn finished(status: std::io::Result<ExitStatus>, what: &str) -> Result<(), String> {
    match status {
        Ok(status) if status.success() => Ok(()),
        Ok(status) => Err(format!("{what} failed, {status}")),
        Err(error) => Err(format!("{what} failed, {error}")),
    }
}

/// puts objects into a static lib
pub fn archive(objects: &[PathBuf], library: &Path) -> Result<(), String> {
    // ar adds to what's there, which could hold objects no longer built
    if library.exists() {
        std::fs::remove_file(library).map_err(|e| format!("could not replace {}, {e}", library.display()))?;
    }
    let ar = std::env::var("AR")
        .ok()
        .filter(|name| !name.is_empty())
        .or_else(|| ["ar", "llvm-ar"].into_iter().find(|tool| Compiler::new(tool, &[]).runs()).map(str::to_owned))
        .unwrap_or_else(|| "ar".to_owned());
    let library = std::path::absolute(library).map_err(|e| format!("archiving failed, {e}"))?;
    let mut command = Command::new(&ar);
    hide_window(&mut command);
    let objects = from_folder(&mut command, objects);
    finished(command.arg("rcs").arg(library).args(objects).status(), "archiving")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// the objects of overrides, in hand below the generated ones, are
    /// given from the generated ones' folder too, keeping the line short.
    #[test]
    fn objects_are_given_from_the_folder_they_are_all_under() {
        let dir = Path::new("cache").join("0004000000030100");
        let objects = [dir.join("code000.o"), dir.join("hand").join("scalar.o"), dir.join("entries.o")];
        let (folder, relative) = common_folder(&objects).unwrap();
        assert_eq!(folder, dir);
        assert_eq!(relative, [PathBuf::from("code000.o"), Path::new("hand").join("scalar.o"), PathBuf::from("entries.o")]);
        // all under hand, hand is the folder
        let hand = [dir.join("hand").join("a.o"), dir.join("hand").join("b.o")];
        assert_eq!(common_folder(&hand).unwrap().0, dir.join("hand"));
        // none in common, whole paths
        assert!(common_folder(&[Path::new("one").join("a.o"), Path::new("two").join("b.o")]).is_none());
        assert!(common_folder(&[PathBuf::from("a.o")]).is_none());
    }

    #[test]
    fn cc_names_a_program_and_what_goes_before_the_rest() {
        assert_eq!(Compiler::named("zig cc"), Compiler::new("zig", &["cc"]));
        assert_eq!(Compiler::named("gcc"), Compiler::new("gcc", &[]));
        // a program that's there stays whole, spaces and all
        let dir = std::env::temp_dir().join(format!("3dsrecomp cc {}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let program = dir.join("my cc");
        std::fs::write(&program, b"").unwrap();
        assert_eq!(Compiler::named(program.to_str().unwrap()), Compiler::new(&program, &[]));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// O2 stays the default and keeps its old stamp text, so builds from before the option still match,
    /// and O1 goes in the flags and the stamp, so its objects never pass for O2's
    #[test]
    fn the_optimization_level_leads_the_flags_and_the_stamp() {
        let Some(compiler) = Compiler::find() else { return };
        let (flags, stamp) = compiling(&compiler);
        assert_eq!(flags[..5], ["-O2", "-ffp-contract=off", "-fno-math-errno", "-w", "-g0"]);
        let (flags, quick) = compiling(&compiler.clone().optimizing(Optimization::O1));
        assert_eq!(flags[0], "-O1");
        assert_ne!(stamp, quick);
        assert_eq!(compiler.clone().optimizing(Optimization::O1).optimizing(Optimization::O2), compiler);
    }

    /// zig cc would turn a plain -O1 into -O2, so clang gets it behind zig's back
    #[test]
    fn zig_gets_o1_thru_to_clang() {
        let zig = Compiler::new(Path::new("tools").join(if cfg!(windows) { "zig.exe" } else { "zig" }), &["cc"]);
        assert!(zig.is_zig() && !Compiler::new("clang", &[]).is_zig() && !Compiler::new("zig", &["build-exe"]).is_zig());
        assert_eq!(Optimization::O1.flags(true), ["-O2", "-Xclang", "-O1"]);
        assert_eq!(Optimization::O1.flags(false), ["-O1"]);
        assert_eq!(Optimization::O2.flags(true), ["-O2"]);
    }

    /// a big game's objects link however long their paths are, on windows too (32767 char command lines lol)
    #[test]
    fn objects_link_however_long_their_paths_are() {
        let Some(compiler) = Compiler::find() else { return };
        let folder = format!("3dsrecomp {}{}", "a folder with a long name ".repeat(3), std::process::id());
        let dir = std::env::temp_dir().join(folder);
        std::fs::create_dir_all(&dir).unwrap();
        let sources: Vec<String> = (0..400).map(|i| format!("code{i:03}.c")).collect();
        for (i, source) in sources.iter().enumerate() {
            std::fs::write(dir.join(source), format!("int f{i}(void) {{ return {i}; }}\n")).unwrap();
        }
        let length: usize = sources.iter().map(|source| dir.join(source).with_extension("o").as_os_str().len() + 1).sum();
        assert!(length > 32_767, "the whole paths would not fit on a command line on Windows");
        let library = dir.join(if cfg!(windows) { "many.dll" } else { "libmany.so" });
        compile(&compiler, &dir, &sources, &library, &|_, _| true, Pace::Full).unwrap();
        assert!(library.exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// a core gets left free while a game is played, always w/o word of one, and never at full pace
    #[test]
    fn a_core_is_left_free_only_while_playing() {
        let playing = AtomicBool::new(true);
        let pace = Pace::Background { playing: Some(&playing) };
        assert!(pace.spare() && pace.background());
        playing.store(false, Ordering::Relaxed);
        assert!(!pace.spare() && pace.background());
        assert!(Pace::Background { playing: None }.spare());
        assert!(!Pace::Full.spare() && !Pace::Full.background());
    }

    /// the files all get compiled w/ a core left free, the others taking its share
    #[test]
    fn a_build_leaving_a_core_free_finishes() {
        let Some(compiler) = Compiler::find() else { return };
        let dir = std::env::temp_dir().join(format!("3dsrecomp spare {}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let sources: Vec<String> = (0..24).map(|i| format!("code{i:03}.c")).collect();
        for (i, source) in sources.iter().enumerate() {
            std::fs::write(dir.join(source), format!("int f{i}(void) {{ return {i}; }}\n")).unwrap();
        }
        let playing = AtomicBool::new(true);
        let objects = objects(&compiler, &dir, &sources, &|_, _| true, Pace::Background { playing: Some(&playing) }).unwrap();
        assert!(objects.iter().all(|object| object.exists()));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// the stamps know a compiler by what it is, so another folder's copy of it reuses the objects
    #[test]
    fn the_same_compiler_in_another_folder_is_the_same_compiler() {
        let here = Compiler::new("/a/UserData/tools/zig-0.17.0/zig", &["cc"]);
        let there = Compiler::new("/b/launcher/tools/zig-0.17.0/zig", &["cc"]);
        let version = |dir: &str| format!("clang version 20.1.2\nTarget: x86_64-unknown-linux\nThread model: posix\nInstalledDir: {dir}\n");
        assert_eq!(identity(&here, &version("/a/UserData/tools/zig-0.17.0")), identity(&there, &version("/b/launcher/tools/zig-0.17.0")));
        // another version, or zig asked for something else, isn't
        assert_ne!(identity(&here, &version("/a")), identity(&there, "clang version 21.0.0\n"));
        assert_ne!(identity(&here, "v"), identity(&Compiler::new("/a/UserData/tools/zig-0.17.0/zig", &["c++"]), "v"));
        // w/ no version to tell them apart, where they are does
        assert_ne!(identity(&here, ""), identity(&there, ""));
    }

    /// a build again compiles only the files whose source or included header changed, a prototype header aside,
    /// and a stamp that doesn't match, or an object that's gone, gets the file compiled again
    #[test]
    fn objects_made_from_the_same_files_get_used_again() {
        let Some(compiler) = Compiler::find() else { return };
        let dir = std::env::temp_dir().join(format!("3dsrecomp stamps {}", std::process::id()));
        std::fs::create_dir_all(dir.join("hand")).unwrap();
        let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
        write("recomp.h", "#define ONE 1\n");
        write("functions.h", "int a(void);\n");
        write("a.c", "#include \"recomp.h\"\n#include \"functions.h\"\nint a(void) { return ONE; }\n");
        write("b.c", "#include \"functions.h\"\nint b(void) { return a(); }\n");
        write("hand/c.c", "#include \"recomp.h\"\nint c(void) { return ONE; }\n");
        let sources = ["a.c".to_owned(), "b.c".to_owned(), "hand/c.c".to_owned()];
        let build = || objects_reusing(&compiler, &dir, &sources, &|_, _| true, Pace::Full).unwrap().1;
        assert_eq!(build(), 0);
        assert_eq!(build(), 3);
        write("b.c", "#include \"functions.h\"\nint b(void) { return a() + 1; }\n");
        assert_eq!(build(), 2, "b changed");
        write("functions.h", "int a(void);\nint d(void);\n");
        assert_eq!(build(), 3, "a prototype header changes no object");
        write("recomp.h", "#define ONE 2\n");
        assert_eq!(build(), 1, "a and hand/c include recomp.h");
        std::fs::remove_file(dir.join("b.o")).unwrap();
        std::fs::write(dir.join("a.stamp"), "0\n").unwrap();
        assert_eq!(build(), 1, "b's object and a's stamp are wrong");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// the same files make the same key, a changed one another, and the plan names what has no object for what it is
    #[test]
    fn a_plan_keys_what_the_library_is_made_from() {
        let Some(compiler) = Compiler::find() else { return };
        let dir = std::env::temp_dir().join(format!("3dsrecomp plan {}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
        write("recomp.h", "#define ONE 1\n");
        write("a.c", "#include \"recomp.h\"\nint a(void) { return ONE; }\n");
        write("b.c", "int b(void) { return 2; }\n");
        let sources = ["a.c".to_owned(), "b.c".to_owned()];
        let first = plan(&compiler, &dir, &sources);
        assert_eq!(first.stale, sources, "nothing compiled yet");
        objects(&compiler, &dir, &sources, &|_, _| true, Pace::Full).unwrap();
        let again = plan(&compiler, &dir, &sources);
        assert_eq!(again.key, first.key);
        assert!(again.stale.is_empty());
        write("recomp.h", "#define ONE 2\n");
        let changed = plan(&compiler, &dir, &sources);
        assert_ne!(changed.key, first.key, "a header a source includes changed");
        assert_eq!(changed.stale, ["a.c"]);
        write("recomp.h", "#define ONE 1\n");
        assert_ne!(plan(&compiler, &dir, &sources[..1]).key, first.key, "a file fewer links another library");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// a giant func's file, compiled w/o optimizing, gets more memory per byte and a floor
    #[test]
    fn a_giant_files_memory_goes_by_its_own_measure() {
        let dir = std::env::temp_dir().join(format!("3dsrecomp memory {}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (code, small, big) = (dir.join("code000.c"), dir.join("giant000.c"), dir.join("giant001.c"));
        std::fs::write(&code, vec![b' '; 1 << 20]).unwrap();
        std::fs::write(&small, vec![b' '; 1 << 10]).unwrap();
        std::fs::write(&big, vec![b' '; 4 << 20]).unwrap();
        assert_eq!(memory_needed(&code), (1 << 20) * MEMORY_PER_BYTE);
        assert_eq!(memory_needed(&small), GIANT_MEMORY_FLOOR);
        assert_eq!(memory_needed(&big), (4 << 20) * GIANT_MEMORY_PER_BYTE);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_compiler_that_does_not_run_is_turned_down() {
        let error = check(Some(&Compiler::new("/nowhere/cc", &[]))).unwrap_err();
        assert!(error.starts_with("there is no C compiler (/nowhere/cc)"), "{error}");
    }
}
