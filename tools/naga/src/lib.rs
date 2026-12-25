//! WGSL to GLSL ES 3.00 for WebGL 2, as a small WebAssembly module without any glue: numbers go in and out, text lies in its memory.
//!
//!   room(bytes) -> address      space for the next text that goes in
//!   read(bytes) -> handle       parses and checks the WGSL in that space, 0 if it is wrong
//!   write(handle, stage, bytes) turns one entry point into GLSL. The space holds its name and, line by line, NAME=value of pipeline constants; 1 = done, 0 = not possible
//!   text(), size()              the answer: GLSL, or what was wrong
//!   forget(handle)
//!
//! The GLSL comes after a list of what has to be bound, one a line, closed by an empty line:
//!   block <name> <group> <binding>                          a uniform block
//!   image <name> <group> <binding> <group> <binding>        a texture and the sampler it is read with (-1 -1: read without one)
//!   first                                                   the shader wants the number of its first instance in `naga_vs_first_instance`
use naga::back::{glsl, pipeline_constants::process_overrides, PipelineConstants};
use naga::{front::wgsl, proc::BoundsCheckPolicies, valid, Arena, Block, Expression, Handle, Module, ShaderStage, Span, Statement};
use std::{collections::HashMap, fmt::Write};

struct Known { module: Module, info: valid::ModuleInfo }
struct State { input: Vec<u8>, output: String, known: Vec<Option<Known>> }
static mut STATE: State = State { input: Vec::new(), output: String::new(), known: Vec::new() };
/// WebAssembly here has one thread, and no call begins before the last one has ended.
#[allow(static_mut_refs)]
fn state() -> &'static mut State { unsafe { &mut STATE } }

#[no_mangle] pub extern "C" fn room(bytes: usize) -> *mut u8 { let s = state(); s.input.clear(); s.input.resize(bytes, 0); s.input.as_mut_ptr() }
#[no_mangle] pub extern "C" fn text() -> *const u8 { state().output.as_ptr() }
#[no_mangle] pub extern "C" fn size() -> usize { state().output.len() }
#[no_mangle] pub extern "C" fn forget(handle: usize) { if let Some(k) = state().known.get_mut(handle.wrapping_sub(1)) { *k = None; } }

fn all(e: &dyn std::error::Error) -> String { let mut o = e.to_string(); let mut at = e.source(); while let Some(x) = at { let _ = write!(o, ": {x}"); at = x.source(); } o }

#[no_mangle] pub extern "C" fn read(bytes: usize) -> usize {
    let s = state(); let source = String::from_utf8_lossy(&s.input[..bytes]).into_owned();
    match parse(&source) { Ok(k) => { s.known.push(Some(k)); s.known.len() } Err(e) => { s.output = e; 0 } }
}
fn parse(source: &str) -> Result<Known, String> {
    let line = |span: Option<Span>| span.map(|x| { let at = x.location(source); format!("line {}: ", at.line_number) }).unwrap_or_default();
    let mut module = wgsl::parse_str(source).map_err(|e| format!("{}{}", e.location(source).map(|l| format!("line {}: ", l.line_number)).unwrap_or_default(), e.message()))?;
    for (_, f) in module.functions.iter_mut() { plain_loops(&mut f.body, &mut f.expressions); }
    for e in module.entry_points.iter_mut() { plain_loops(&mut e.function.body, &mut e.function.expressions); }
    let info = valid::Validator::new(valid::ValidationFlags::all(), glsl::supported_capabilities()).validate(&module).map_err(|e| format!("{}{}", line(e.spans().next().map(|x| x.0)), all(e.as_inner())))?;
    Ok(Known { module, info })
}

#[no_mangle] pub extern "C" fn write(handle: usize, stage: u32, bytes: usize) -> usize {
    let s = state(); let ask = String::from_utf8_lossy(&s.input[..bytes]).into_owned();
    let done = match s.known.get(handle.wrapping_sub(1)) { Some(Some(k)) => translate(k, stage, &ask), _ => Err("no such shader".into()) };
    match done { Ok(t) => { s.output = t; 1 } Err(e) => { s.output = e; 0 } }
}
fn translate(k: &Known, stage: u32, ask: &str) -> Result<String, String> {
    let mut lines = ask.lines(); let name = lines.next().unwrap_or("").to_string(); let stage = if stage == 0 { ShaderStage::Vertex } else { ShaderStage::Fragment };
    let mut constants = PipelineConstants::default(); for l in lines { if let Some((n, v)) = l.split_once('=') { constants.insert(n.to_string(), v.parse::<f64>().map_err(|_| format!("{l} is no number"))?); } }
    let (module, info) = process_overrides(&k.module, &k.info, Some((stage, &name)), &constants).map_err(|e| all(&e))?;
    let options = glsl::Options { version: glsl::Version::Embedded { version: 300, is_webgl: true }, writer_flags: glsl::WriterFlags::ADJUST_COORDINATE_SPACE, ..Default::default() };
    let pipeline = glsl::PipelineOptions { shader_stage: stage, entry_point: name, multiview: None };
    let mut code = String::new();
    let found = glsl::Writer::new(&mut code, &module, &info, &options, &pipeline, BoundsCheckPolicies::default()).and_then(|mut w| w.write()).map_err(|e| all(&e))?;
    let place = |h: Handle<naga::GlobalVariable>| module.global_variables[h].binding.map(|b| format!("{} {}", b.group, b.binding)).unwrap_or("-1 -1".into());
    let mut head: Vec<String> = found.uniforms.iter().map(|(h, n)| format!("block {n} {}", place(*h))).collect();
    head.extend(found.texture_mapping.iter().map(|(n, m)| format!("image {n} {} {}", place(m.texture), m.sampler.map(place).unwrap_or("-1 -1".into())))); head.sort();
    if code.contains("(uint(gl_InstanceID) + naga_vs_first_instance)") { head.push("first".into()); }
    Ok(format!("{}\n\n{code}", head.join("\n")))
}

/* ---------- loops ---------- */

/// The writer turns `for (..; i++)` into a loop with a flag that skips the step the first time round, and compilers in phones no longer see how often it runs.
/// Here the step moves to the end of the body and before every `continue`, then it is written as an ordinary loop.
fn plain_loops(block: &mut Block, ex: &mut Arena<Expression>) {
    for s in block.iter_mut() { match s {
        Statement::Block(b) => plain_loops(b, ex),
        Statement::If { accept, reject, .. } => { plain_loops(accept, ex); plain_loops(reject, ex); }
        Statement::Switch { cases, .. } => for c in cases.iter_mut() { plain_loops(&mut c.body, ex); },
        Statement::Loop { body, continuing, break_if } => {
            plain_loops(body, ex); if break_if.is_some() || continuing.is_empty() || copy(continuing, ex).is_none() { continue; }
            before_continue(body, continuing, ex); if !matches!(body.last(), Some(Statement::Break | Statement::Continue | Statement::Return { .. } | Statement::Kill)) { if let Some(b) = copy(continuing, ex) { body.extend_block(b); } }
            *continuing = Block::new();
        }
        _ => (),
    } }
}
fn before_continue(block: &mut Block, step: &Block, ex: &mut Arena<Expression>) {
    let mut at = 0; while at < block.len() {
        match &mut block[at] {
            Statement::Continue => { if let Some(b) = copy(step, ex) { let n = b.len(); block.splice(at..at, b); at += n; } }
            Statement::Block(b) => before_continue(b, step, ex),
            Statement::If { accept, reject, .. } => { before_continue(accept, step, ex); before_continue(reject, step, ex); }
            Statement::Switch { cases, .. } => for c in cases.iter_mut() { before_continue(&mut c.body, step, ex); },
            _ => (),                                             // a loop inside has a `continue` of its own
        } at += 1;
    }
}
/// The same statements with expressions of their own, for steps as simple as `i++`; None for anything else.
fn copy(b: &Block, ex: &mut Arena<Expression>) -> Option<Block> {
    let mut to: HashMap<Handle<Expression>, Handle<Expression>> = HashMap::new(); let mut out = Block::new();
    for (s, span) in b.span_iter() {
        let new = match s {
            Statement::Emit(r) => {
                let from = ex.len(); let list: Vec<_> = r.clone().collect();
                for h in list {
                    let at = |x: &Handle<Expression>| *to.get(x).unwrap_or(x);
                    let e = match &ex[h] {
                        Expression::Load { pointer } => Expression::Load { pointer: at(pointer) },
                        Expression::Binary { op, left, right } => Expression::Binary { op: *op, left: at(left), right: at(right) },
                        Expression::As { expr, target } => Expression::As { expr: at(expr), target: *target },
                        _ => return None,
                    };
                    let span = ex.get_span(h); let n = ex.append(e, span); to.insert(h, n);
                }
                Statement::Emit(ex.range_from(from))
            }
            Statement::Store { pointer, value } => Statement::Store { pointer: *to.get(pointer).unwrap_or(pointer), value: *to.get(value).unwrap_or(value) },
            _ => return None,
        };
        out.push(new, *span);
    }
    Some(out)
}
