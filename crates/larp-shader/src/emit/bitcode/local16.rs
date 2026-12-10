//! Local half-waves: a module written for host waves of 32 lanes that are the console's waves
//! (a console wave32 compute program), rewritten for host waves of 16 in which each host wave
//! runs its half of the console wave on its own.
//!
//! Why: a host whose compiler gives a thread few registers spills a large program heavily at
//! 32 lanes. Intel's Xe-LP has 128 registers of 32 bytes a hardware thread: at 32 lanes a dword
//! takes four of them, at 16 lanes two. On the title's group-of-32 compute programs (774 of
//! the 1,201 it runs in waves of 32, 601 of its 610 largest) Mesa ANV on an RPL-U took 4x less
//! time and 3x less memory to compile one at 16 lanes, with a quarter of the spills, for about
//! the same work per lane (measured 2026-12-09, a 937 KB program: 269 s / 9.0 GB / 16,672
//! spills at 32 lanes, 65 s / 2.8 GB / 4,254 at 16).
//!
//! The group keeps its threads; each console wave becomes two host waves. The console's lane
//! numbers are kept: a thread's lane is `16 * half + host lane`, the half being bit 4 of its
//! host wave's first thread index (for a GPU that gives each host wave a run of 16 consecutive
//! thread indices, as Intel's does). Wave operations then act on the half-wave:
//! - the lane index is the console lane; the lane count is 32;
//! - a ballot is the half-wave's 16 bits moved to its half of the console's 32-bit mask, so a
//!   mask's bits still name console lanes, and the other half's lanes are never in it;
//! - a read at a lane reads that lane's place in the half (`& 15`): exact where the lane came
//!   from a mask (EXEC's first lane, a waterfall's), the same place in this half otherwise;
//! - votes, reductions, first-lane reads and prefixes are the half-wave's own.
//!
//! Quad operations stay: a quad's four lanes are in one half.
//!
//! Exact for what does not depend on how the console wave is cut: uniform values made scalar,
//! a waterfall over distinct values, slots reserved per wave with an atomic add and handed out
//! by a prefix count, branches a wave skips when none of its lanes needs them. Approximate
//! where a wave-wide result of values that differ between lanes is used as data (a tile's
//! minimum over 32 threads becomes two half-tile minima). The operations that may be are
//! counted ([`Local16`]).
//!
//! Refused (the program keeps its waves of 32): thread-group memory (a console wave shares it
//! without barriers, two host waves cannot), barriers, a wave or quad operation the rewrite
//! does not know, a ballot read other than by its dwords.

use std::collections::{HashMap, HashSet};

use super::{Attr, Bin, Module, Op, Term, V, for_each_operand, map_operands};

type Why = &'static str;

// `dx.op` codes.
const BARRIER: i64 = 80;
const THREAD_ID: i64 = 93;
const THREAD_ID_IN_GROUP: i64 = 95;
const FLAT_THREAD_ID: i64 = 96;
const WAVE_IS_FIRST_LANE: i64 = 110;
const WAVE_LANE_INDEX: i64 = 111;
const WAVE_LANE_COUNT: i64 = 112;
const WAVE_ANY: i64 = 113;
const WAVE_ALL: i64 = 114;
const WAVE_ALL_EQUAL: i64 = 115;
const WAVE_BALLOT: i64 = 116;
const WAVE_READ_AT: i64 = 117;
const WAVE_READ_FIRST: i64 = 118;
const WAVE_ACTIVE_OP: i64 = 119;
const WAVE_ACTIVE_BIT: i64 = 120;
const WAVE_PREFIX_OP: i64 = 121;
const QUAD_READ_AT: i64 = 122;
const QUAD_OP: i64 = 123;
const WAVE_ALL_BIT_COUNT: i64 = 135;
const WAVE_PREFIX_BIT_COUNT: i64 = 136;

const MEMORY: Why = "local half-waves: thread-group memory or a barrier";
const NOT_KNOWN: Why = "local half-waves: a wave or quad operation the rewrite does not know";
const BALLOT_USE: Why = "local half-waves: a ballot read other than by its dwords";

/// The operations whose half-wave result can differ from the console wave's because they read
/// values that differ between lanes (or, for prefixes and first lanes, the lanes themselves).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Local16 {
    /// First-lane reads and reads at a lane, of such values.
    pub reads: u32,
    /// Reductions of such values: sums, minima, maxima, bit operations, all-equal, bit counts.
    pub reductions: u32,
    /// Prefix operations and prefix bit counts (over the half-wave's lanes below).
    pub prefixes: u32,
    /// Ballots of such conditions.
    pub ballots: u32,
    /// Votes (any, all) on such conditions: branches each half-wave decides for itself.
    pub votes: u32,
    /// "Is the first lane": one per half-wave.
    pub firsts: u32,
}

impl Local16 {
    /// Nothing reads a lane-varying value across the half-waves' boundary but the votes, whose
    /// branches each half-wave may take for itself as the console wave would.
    pub fn exact(&self) -> bool {
        self.reads == 0 && self.reductions == 0 && self.prefixes == 0 && self.ballots == 0 && self.firsts == 0
    }
}

impl Module {
    /// Rewrites the module (see the module notes) for host waves of 16. Checks everything
    /// before its first change: on `Err` from a check the module is as it came; the caller
    /// keeps a copy for the final check ([`Module::well_formed`]).
    pub(crate) fn local16(&mut self) -> Result<Local16, Why> {
        if self.globals.iter().any(|g| g.init.is_none()) {
            return Err(MEMORY);
        }
        let (rpo, _, _) = self.analyze();

        // What differs between lanes, to a fixpoint (a loop's joins read values made later).
        // Wave-wide results are the same in every lane of a wave.
        let mut var = vec![false; self.insts.len()];
        loop {
            let mut more = false;
            for &b in &rpo {
                for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    if var[i as usize] {
                        continue;
                    }
                    let is_var = |v: V| matches!(v, V::Inst(x) if var[x as usize]);
                    let inst = &self.insts[i as usize];
                    let v = match (self.dx_code(i), &inst.op) {
                        (
                            Some(
                                WAVE_LANE_INDEX | FLAT_THREAD_ID | THREAD_ID | THREAD_ID_IN_GROUP | WAVE_PREFIX_OP
                                | WAVE_PREFIX_BIT_COUNT | WAVE_IS_FIRST_LANE,
                            ),
                            _,
                        ) => true,
                        (
                            Some(
                                WAVE_ANY | WAVE_ALL | WAVE_ALL_EQUAL | WAVE_BALLOT | WAVE_READ_FIRST | WAVE_ACTIVE_OP
                                | WAVE_ACTIVE_BIT | WAVE_ALL_BIT_COUNT | WAVE_LANE_COUNT,
                            ),
                            _,
                        ) => false,
                        (Some(WAVE_READ_AT), Op::Call(_, args)) => args.get(2).is_some_and(|&l| is_var(l)),
                        _ => {
                            let mut any = self.effect(i);
                            for_each_operand(&inst.op, |v| any |= is_var(v));
                            any
                        }
                    };
                    if v {
                        var[i as usize] = true;
                        more = true;
                    }
                }
            }
            if !more {
                break;
            }
        }

        // What the rewrite cannot carry, and what it makes approximate.
        let mut counts = Local16::default();
        let mut ballots: HashSet<u32> = HashSet::new();
        let mut reads: HashSet<u32> = HashSet::new();
        let mut lanes: Vec<u32> = Vec::new();
        for &b in &rpo {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                let Some(code) = self.dx_code(i) else { continue };
                let Op::Call(f, args) = &self.insts[i as usize].op else { continue };
                let arg_var = |k: usize| u32::from(args.get(k).is_some_and(|&a| matches!(a, V::Inst(x) if var[x as usize])));
                match code {
                    BARRIER => return Err(MEMORY),
                    WAVE_LANE_INDEX | WAVE_LANE_COUNT => lanes.push(i),
                    WAVE_BALLOT => {
                        ballots.insert(i);
                        counts.ballots += arg_var(1);
                    }
                    WAVE_READ_AT => {
                        reads.insert(i);
                        counts.reads += arg_var(1);
                    }
                    WAVE_READ_FIRST => counts.reads += arg_var(1),
                    WAVE_ACTIVE_OP | WAVE_ACTIVE_BIT | WAVE_ALL_EQUAL | WAVE_ALL_BIT_COUNT => counts.reductions += arg_var(1),
                    WAVE_PREFIX_OP | WAVE_PREFIX_BIT_COUNT => counts.prefixes += 1,
                    WAVE_ANY | WAVE_ALL => counts.votes += arg_var(1),
                    WAVE_IS_FIRST_LANE => counts.firsts += 1,
                    QUAD_READ_AT | QUAD_OP => {}
                    _ if super::opt::effect(&self.funcs[*f as usize]) == super::opt::Effect::Lanes => {
                        return Err(NOT_KNOWN);
                    }
                    _ => {}
                }
            }
        }
        // A ballot is read by its dwords; the first holds the 32 lanes (the others are 0).
        let mut low: HashSet<u32> = HashSet::new();
        for &b in &rpo {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                let op = &self.insts[i as usize].op;
                if let Op::Extract(V::Inst(x), k) = op
                    && ballots.contains(x)
                {
                    if *k == 0 {
                        low.insert(i);
                    }
                    continue;
                }
                let mut bad = false;
                for_each_operand(op, |v| bad |= matches!(v, V::Inst(x) if ballots.contains(&x)));
                if bad {
                    return Err(BALLOT_USE);
                }
            }
            if let Some(Term::CondBr(V::Inst(x), ..)) = self.blocks[b].term
                && ballots.contains(&x)
            {
                return Err(BALLOT_USE);
            }
        }

        // The rewrite. At the top of the entry block: the console lane, `16 * half` + the host
        // lane, the half being bit 4 of the host wave's first thread index (every lane runs
        // the entry block).
        let i32t = self.int(32);
        let mut pro: Vec<u32> = Vec::new();
        let lane = {
            let f = self.dx_func("waveGetLaneIndex", Attr::ReadOnly, i32t, &[]);
            let code = self.i32(WAVE_LANE_INDEX as u32);
            self.make(&mut pro, i32t, Op::Call(f, vec![code]))
        };
        let flat = {
            let f = self.dx_func("flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, &[]);
            let code = self.i32(FLAT_THREAD_ID as u32);
            self.make(&mut pro, i32t, Op::Call(f, vec![code]))
        };
        let first = {
            let f = self.dx_func("waveReadLaneFirst.i32", Attr::NoUnwind, i32t, &[i32t]);
            let code = self.i32(WAVE_READ_FIRST as u32);
            self.make(&mut pro, i32t, Op::Call(f, vec![code, flat]))
        };
        let k16 = self.i32(16);
        let half = self.make(&mut pro, i32t, Op::Bin(Bin::And, first, k16));
        let console_lane = self.make(&mut pro, i32t, Op::Bin(Bin::Add, half, lane));

        // What takes the place of a value: the console lane for the lane index, 32 for the
        // lane count, the moved dword for a ballot's first.
        let mut to: HashMap<u32, V> = HashMap::new();
        let k32 = self.i32(32);
        for &i in &lanes {
            let new = if self.dx_code(i) == Some(WAVE_LANE_INDEX) { console_lane } else { k32 };
            to.insert(i, new);
        }
        let dropped: HashSet<u32> = lanes.iter().copied().collect();
        let k15 = self.i32(15);
        // (the moves, which read the dword they replace)
        let mut moves: HashSet<u32> = HashSet::new();
        for b in 0..self.blocks.len() {
            let old = std::mem::take(&mut self.blocks[b].body);
            let mut body = if b == 0 { std::mem::take(&mut pro) } else { Vec::with_capacity(old.len()) };
            for i in old {
                if dropped.contains(&i) {
                    continue;
                }
                if reads.contains(&i) {
                    // the lane read at: its place in this half
                    let Op::Call(_, args) = &self.insts[i as usize].op else { unreachable!() };
                    let at = args[2];
                    let within = self.make(&mut body, i32t, Op::Bin(Bin::And, at, k15));
                    if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                        args[2] = within;
                    }
                }
                body.push(i);
                if low.contains(&i) {
                    let moved = self.make(&mut body, i32t, Op::Bin(Bin::Shl, V::Inst(i), half));
                    if let V::Inst(m) = moved {
                        moves.insert(m);
                    }
                    to.insert(i, moved);
                }
            }
            self.blocks[b].body = body;
        }
        let resolve = |v: &mut V| {
            if let V::Inst(x) = *v
                && let Some(&new) = to.get(&x)
            {
                *v = new;
            }
        };
        for i in 0..self.insts.len() as u32 {
            if moves.contains(&i) {
                continue;
            }
            map_operands(&mut self.insts[i as usize].op, resolve);
        }
        for b in 0..self.blocks.len() {
            if let Some(Term::CondBr(mut c, t, f)) = self.blocks[b].term {
                resolve(&mut c);
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
        }
        self.well_formed()?;
        Ok(counts)
    }
}
