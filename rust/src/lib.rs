//! El bucle de escritura de KiboEngine: qué expertos se piden, cuáles se adelantan y a cuáles se quita el sitio.
//!
//! Los cálculos y el disco siguen en `swarm.cpp`; aquí se decide, que es lo que antes hacía Python en cada capa.
//! Mientras se escribe, las ranuras son de este módulo (`tomar`). Cuando Python las necesita, las recupera (`devolver`).
//! Las decisiones son las mismas que en `cache.py` y `quant.py`, que quedan de respaldo.
//!
//! Todas las direcciones que entran deben seguir vivas hasta `cerrar`; lo garantiza `bucle.py`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const SECTOR: i64 = 4096;
const LOADING: i32 = 0;
const DONE: i32 = 1;
const NONE: i32 = -1;

type Ptr = *mut c_void;

/// Las funciones de `swarm.cpp`, en el orden de `bucle.py`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Nucleo {
    load: extern "C" fn(Ptr, i32, *const i32, *const i64, *const i64, *const i64, i64, i32) -> Ptr,
    state: extern "C" fn(Ptr, Ptr) -> i32,
    wait: extern "C" fn(Ptr, Ptr) -> i32,
    raise: extern "C" fn(Ptr, Ptr),
    cancel: extern "C" fn(Ptr, Ptr) -> i32,
    forget: extern "C" fn(Ptr, Ptr),
    guess: extern "C" fn(*const f32, i32, i32, *const u8, i32, *const f64, *const f64, f64, *mut i64, *mut i64, *mut i64) -> i32,
    learn: extern "C" fn(*const i64, *const i64, i32, *const i64, i32, *mut f64, *mut f64),
    board_experts: extern "C" fn(Ptr, Ptr, i32, *const u64),
    layer_end: extern "C" fn(Ptr, Ptr, i32, *const Ptr, *const *const u8, *const *const u8, *const f32, *const i32, i32) -> i32,
    layer_begin: extern "C" fn(Ptr, Ptr),
    layer_choose: extern "C" fn(Ptr, Ptr, *const f32),
    norm: extern "C" fn(Ptr, *const f32, isize, isize, *const f32, isize, f32, *mut f32),
    brief_input: extern "C" fn(*const f32, isize, *mut u8, *mut u8, *mut u8),
    gates3: extern "C" fn(Ptr, Ptr, *const f32, i64, *mut u8),
    blend3: extern "C" fn(Ptr, Ptr, Ptr, *const f32, *const f32, i64, *mut f32),
    errand: extern "C" fn(Ptr, u64, *const u8, i64, Ptr, i64, *mut f32, u64, i64) -> i32,
    vigil_touch: extern "C" fn(Ptr, i64),
}

/// Cómo empieza una capa. Igual que `Start` en `bucle.py`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Comienzo {
    kind: i64, // 1: la hace `kibo_layer_begin`. 2: atención lineal, un viaje a la tarjeta. 3: atención normal, dos viajes
    step: Ptr,
    norm: *const f32,
    mixer: Ptr,
    first: Ptr, // encargos del primer viaje, y cuántos
    firsts: i64,
    second: Ptr,
    seconds: i64,
    stride: i64, // números que vuelven del primer viaje, si hay dos
    wide: i64,   // ancho de lo que sale de la atención
    gates: i64,  // bytes que calcula `gates3`
}

/// Lo común a todas las capas de una palabra. Igual que `Word` en `bucle.py`.
#[repr(C)]
pub struct Palabra {
    state: *const f32,
    plain: *mut f32,
    mixed: *mut f32,
    packet: *mut u8,
    back: *mut f32,
    desk: Ptr,
    board: Ptr,
    broken: *const i64,
    vigil: Ptr,
    sent: u64,
    raw: u64,
    reply: u64,
    h: i64,
    more: i64,  // como en `bucle_pedir`
    eps: f64,
    stage: i64, // por qué se paró: ver `bucle_palabra`
    code: i64,
    attention: i64, // nanosegundos
    experts: i64,
}

/// Lo que no cambia durante una conversación. Igual que `Fijo` en `bucle.py`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Fijo {
    engine: Ptr,
    layers: i64,
    experts: i64,
    top: i64,
    parts: i64,
    chunk: i64,
    bands: i64,
    fade: f64,
    sure: f64,          // confianza mínima para adelantar una lectura
    score: *mut f64,    // [capas, expertos]: frecuencia reciente
    used: *mut f64,     // lo mismo, pero olvida despacio: para la tarjeta
    reads: *mut f64,    // lecturas de la sesión
    near: *const f64,   // [capas, capas]: lo lejos que queda cada capa
    file: *const i32,   // [capas, expertos, partes]
    offset: *const i64, // ídem
    size: *const i64,   // ídem
    here: *mut u8,      // [capas, expertos]: qué hay en la RAM
    card: *const u64,   // [capas, expertos]: sitio en la tarjeta, o 0
    seen: *mut f64,     // [tramos]: lo que se sabe de los pronósticos
    right: *mut f64,
    logits: *const f32, // preferencias de la capa siguiente
    ids: *const i64,    // expertos elegidos en esta
}

#[derive(Clone)]
struct Ranura {
    base: Vec<i64>,    // dónde empieza cada parte
    address: Vec<i64>, // dónde quedó cada parte, ya alineada
    ticket: Ptr,
    state: i32,
    guess: bool,
    key: i32, // capa * expertos + experto, o NONE
}

/// Cifras y límites que Python lee y cambia. Igual que `Cuentas` en `bucle.py`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Cuentas {
    limit: i64,
    made: i64,
    hits: i64,
    misses: i64,
    guessed: i64,
    guessed_right: i64,
    card_hits: i64,
    spare: i64, // ranuras libres
}

pub struct Bucle {
    n: Nucleo,
    f: Fijo,
    slots: Vec<Ranura>,
    at: Vec<i32>, // experto -> ranura, o NONE
    free: Vec<i32>,
    leaving: Vec<i32>,
    hoped: Vec<Vec<i32>>,
    asked: Vec<Vec<(Vec<i64>, Vec<i64>, i32)>>,
    now: Vec<i32>, // ranuras de la capa en curso, para `acabar`
    wanted: Vec<i32>,
    places: Vec<u64>,
    order: Vec<i32>,
    pub counts: Cuentas,
}

impl Bucle {
    fn loading(&mut self, s: usize) -> bool {
        let slot = &mut self.slots[s];
        if !slot.ticket.is_null() {
            let state = (self.n.state)(self.f.engine, slot.ticket);
            self.settle(s, state);
        }
        self.slots[s].state == LOADING
    }

    fn settle(&mut self, s: usize, state: i32) {
        let slot = &mut self.slots[s];
        slot.state = state;
        if state != LOADING {
            (self.n.forget)(self.f.engine, slot.ticket);
            slot.ticket = std::ptr::null_mut();
        }
    }

    fn finish(&mut self, s: usize) {
        if !self.slots[s].ticket.is_null() {
            let state = (self.n.wait)(self.f.engine, self.slots[s].ticket);
            self.settle(s, state);
        }
    }

    fn remove(&mut self, key: i32) -> i32 {
        let s = std::mem::replace(&mut self.at[key as usize], NONE);
        self.slots[s as usize].key = NONE;
        unsafe { *self.f.here.add(key as usize) = 0 };
        s
    }

    fn put(&mut self, key: i32, s: i32) {
        self.at[key as usize] = s;
        self.slots[s as usize].key = key;
        unsafe { *self.f.here.add(key as usize) = 1 };
    }

    /// El experto menos útil que no se esté leyendo ni haga falta ahora.
    fn victim(&mut self, layer: i64, busy: &[i32]) -> i32 {
        let near = unsafe { std::slice::from_raw_parts(self.f.near.add((layer * self.f.layers) as usize), self.f.layers as usize) };
        let mut out: Vec<i32> = Vec::new();
        loop {
            let (mut best, mut least) = (NONE, f64::INFINITY);
            for slot in &self.slots {
                let k = slot.key;
                if k < 0 || busy.contains(&k) || out.contains(&k) {
                    continue;
                }
                let worth = unsafe { *self.f.score.add(k as usize) } * near[(k as i64 / self.f.experts) as usize];
                if worth < least || (worth == least && k < best) {
                    (best, least) = (k, worth);
                }
            }
            if best < 0 || !self.loading(self.at[best as usize] as usize) {
                return best;
            }
            out.push(best);
        }
    }

    /// Ranura para un experto que falta, o NONE si todas están en uso.
    fn place(&mut self, key: i32, guess: bool, busy: &[i32]) -> i32 {
        for i in (0..self.leaving.len()).rev() {
            if !self.loading(self.leaving[i] as usize) {
                let s = self.leaving.swap_remove(i);
                self.free.push(s);
            }
        }
        let s = match self.free.pop() {
            Some(s) => s,
            None => {
                let v = self.victim(key as i64 / self.f.experts, busy);
                if v < 0 {
                    return NONE;
                }
                self.remove(v)
            }
        };
        self.slots[s as usize].guess = guess;
        self.put(key, s);
        s
    }

    fn fetch(&mut self, key: i32, s: i32, priority: i32) {
        let (p, k) = (self.f.parts as usize, key as usize);
        unsafe {
            *self.f.reads.add(k) += 1.0;
            let (file, offset, size) = (self.f.file.add(k * p), self.f.offset.add(k * p), self.f.size.add(k * p));
            let slot = &mut self.slots[s as usize];
            for j in 0..p {
                slot.address[j] = slot.base[j] + *offset.add(j) % SECTOR;
            }
            slot.ticket = (self.n.load)(self.f.engine, p as i32, file, offset, size, slot.base.as_ptr(), self.f.chunk, priority);
            slot.state = LOADING;
        }
    }

    /// Pide lo que falta para esta capa. Devuelve si hay sitio para todos.
    fn ask(&mut self, l: i64, step: Ptr, board: Ptr, more: i32) -> bool {
        let (card, fixed) = (!board.is_null(), more & 1 != 0);
        let (e, top) = (self.f.experts, self.f.top as usize);
        let chosen: Vec<i32> = (0..top).map(|i| unsafe { *self.f.ids.add(i) } as i32 + (l * e) as i32).collect();
        self.places.clear();
        self.wanted.clear();
        self.order.clear();
        self.now.clear();
        for &k in &chosen {
            let place = if card { unsafe { *self.f.card.add(k as usize) } } else { 0 };
            if place != 0 {
                self.order.push(!(self.places.len() as i32));
                self.places.push(place);
            } else {
                self.order.push(self.wanted.len() as i32);
                self.wanted.push(k);
            }
        }
        let busy = card && (fixed || !self.places.is_empty());
        if more & 2 == 0 {
            unsafe { *self.field(step, &BOARD) = if busy { board } else { std::ptr::null() } };
        }
        if busy {
            (self.n.board_experts)(self.f.engine, step, self.places.len() as i32, self.places.as_ptr());
            self.counts.card_hits += self.places.len() as i64;
        }
        let mut keys = self.wanted.clone();
        keys.sort_unstable();
        for &k in &keys {
            if self.at[k as usize] < 0 {
                let s = self.place(k, false, &keys);
                if s < 0 {
                    return false;
                }
                self.counts.misses += 1;
                self.counts.hits -= 1; // al calcularlo contará como presente
                self.fetch(k, s, 0);
            }
        }
        for i in 0..self.wanted.len() {
            let s = self.at[self.wanted[i] as usize];
            if s < 0 || !(self.loading(s as usize) || self.slots[s as usize].state == DONE) {
                return false;
            }
            self.now.push(s);
        }
        true
    }

    /// Aprende de lo elegido, anula los pronósticos fallidos y adelanta la capa siguiente.
    fn plan(&mut self, l: i64, ahead: bool) {
        let (e, top) = (self.f.experts, self.f.top);
        let ids = unsafe { std::slice::from_raw_parts(self.f.ids, top as usize) };
        for (best, bins, n) in std::mem::take(&mut self.asked[l as usize]) {
            (self.n.learn)(best.as_ptr(), bins.as_ptr(), n, ids.as_ptr(), top as i32, self.f.seen, self.f.right);
        }
        unsafe {
            let (score, used) = (self.f.score.add((l * e) as usize), self.f.used.add((l * e) as usize));
            for i in 0..e as usize {
                *score.add(i) *= self.f.fade;
            }
            for &i in ids {
                *score.add(i as usize) += 1.0;
                *used.add(i as usize) += 1.0;
            }
        }
        let mut hoped = std::mem::take(&mut self.hoped[l as usize]);
        hoped.sort_unstable();
        for k in hoped {
            let s = self.at[k as usize];
            if s < 0 || !self.slots[s as usize].guess {
                continue;
            }
            self.slots[s as usize].guess = false;
            if ids.contains(&(k as i64 - l * e)) {
                self.counts.guessed_right += 1;
            } else if !self.slots[s as usize].ticket.is_null() && (self.n.cancel)(self.f.engine, self.slots[s as usize].ticket) != 0 {
                let s = self.remove(k);
                self.leaving.push(s);
            }
        }
        for i in 0..self.now.len() {
            let t = self.slots[self.now[i] as usize].ticket;
            if !t.is_null() {
                (self.n.raise)(self.f.engine, t);
            }
        }
        self.counts.hits += self.wanted.len() as i64;
        if ahead {
            self.look_ahead(l + 1);
        }
    }

    fn look_ahead(&mut self, l: i64) {
        let (e, wide) = (self.f.experts as usize, 2 * self.f.top as usize + 1);
        let row = l as usize * e;
        let here: Vec<u8> = (0..e).map(|i| unsafe { (*self.f.here.add(row + i) != 0 || *self.f.card.add(row + i) != 0) as u8 }).collect();
        let (mut best, mut bins, mut want) = (vec![0i64; wide], vec![0i64; wide], vec![0i64; wide]);
        let f = &self.f;
        let n = (self.n.guess)(
            f.logits, e as i32, f.top as i32, here.as_ptr(), f.bands as i32, f.seen, f.right, f.sure, best.as_mut_ptr(), bins.as_mut_ptr(), want.as_mut_ptr(),
        );
        if n != 0 {
            self.asked[l as usize].push((best, bins, n));
        }
        let busy = self.wanted.clone();
        for &i in want.iter().take_while(|&&i| i >= 0) {
            let k = (row + i as usize) as i32;
            if self.at[k as usize] >= 0 || unsafe { *self.f.card.add(k as usize) } != 0 {
                continue;
            }
            let s = self.place(k, true, &busy);
            if s < 0 {
                return;
            }
            self.counts.guessed += 1;
            self.hoped[l as usize].push(k);
            self.fetch(k, s, 1);
        }
    }

    /// Calcula los expertos y termina la capa. Lo que devuelve `kibo_layer_end`.
    fn close(&mut self, step: Ptr) -> i32 {
        let tickets: Vec<Ptr> = self.now.iter().map(|&s| self.slots[s as usize].ticket).collect();
        let part = |j: usize| -> Vec<*const u8> { self.now.iter().map(|&s| self.slots[s as usize].address[j] as *const u8).collect() };
        let last = self.f.parts as usize - 1;
        // Con tres partes, la del medio viaja en el propio paso: `bucle.py` deja su dirección en `third`.
        let (first, third, down) = (part(0), part(1), part(last));
        if last == 2 {
            unsafe { *self.field(step, &THIRD) = third.as_ptr() as *const c_void };
        }
        let good = (self.n.layer_end)(
            self.f.engine, step, self.now.len() as i32, tickets.as_ptr(), first.as_ptr(), down.as_ptr(), std::ptr::null(), self.order.as_ptr(), self.places.len() as i32,
        );
        for i in 0..self.now.len() {
            self.finish(self.now[i] as usize);
        }
        good
    }

    fn field(&self, step: Ptr, which: &AtomicUsize) -> *mut *const c_void {
        unsafe { (step as *mut u8).add(which.load(Ordering::Relaxed)) as *mut *const c_void }
    }
}

impl Bucle {
    /// Un viaje: `cols` números en enteros, con `extra` bytes que ya están detrás, y `floats` de vuelta en `back`.
    fn errand(&self, p: &Palabra, x: *const f32, cols: i64, extra: i64, steps: (Ptr, i64), floats: i64, source: u64) -> i32 {
        let (at, c) = (p.packet, cols as usize);
        unsafe { (self.n.brief_input)(x, cols as isize, at, at.add(2 * c), at.add(2 * c + c / 8)) };
        (self.n.errand)(p.board, p.sent, at, 3 * cols + extra, steps.0, steps.1, p.back, source, floats)
    }

    /// Hasta la elección de expertos. Devuelve el error de la tarjeta, o 0.
    fn begin(&self, c: &Comienzo, p: &Palabra) -> i32 {
        let e = self.f.engine;
        if c.kind == 1 {
            (self.n.layer_begin)(e, c.step);
            return 0;
        }
        (self.n.norm)(e, p.state, 1, p.h as isize, c.norm, p.h as isize, p.eps as f32, p.plain);
        if c.kind == 2 {
            (self.n.gates3)(e, c.mixer, p.plain, 1, unsafe { p.packet.add(3 * p.h as usize) });
            let code = self.errand(p, p.plain, p.h, c.gates, (c.first, c.firsts), p.h, p.reply);
            if code != 0 {
                return code;
            }
        } else {
            let code = self.errand(p, p.plain, p.h, 0, (c.first, c.firsts), c.stride, p.raw);
            if code != 0 {
                return code;
            }
            (self.n.blend3)(e, c.mixer, p.desk, p.plain, p.back, 1, p.mixed);
            let code = self.errand(p, p.mixed, c.wide, 0, (c.second, c.seconds), p.h, p.reply);
            if code != 0 {
                return code;
            }
        }
        (self.n.layer_choose)(e, c.step, p.back);
        0
    }
}

/// Todas las capas de una palabra desde `first`. Devuelve en cuál se paró, o el número de capas si terminó. `stage` dice por qué:
/// 1, la tarjeta falló en la atención; 2, no hay sitio para los expertos; 3, la tarjeta falló en ellos; 4, falló el disco;
/// 5, la capa se terminó pero la tarjeta ya no responde.
/// # Safety
/// `starts` tiene una fila por capa y todo lo que nombran sigue vivo.
#[no_mangle]
pub unsafe extern "C" fn bucle_palabra(b: *mut Bucle, starts: *const Comienzo, first: i64, p: *mut Palabra) -> i64 {
    let (b, p) = (&mut *b, &mut *p);
    let layers = b.f.layers;
    p.stage = 0;
    for l in first..layers {
        let c = &*starts.add(l as usize);
        if !p.vigil.is_null() {
            (b.n.vigil_touch)(p.vigil, 400);
        }
        let start = Instant::now();
        p.code = b.begin(c, p) as i64;
        if p.code == 0 && c.kind != 1 && *p.broken != 0 {
            p.code = *p.broken; // sin tarjeta, a esta capa le faltaría su experto fijo
        }
        let middle = Instant::now();
        p.attention += (middle - start).as_nanos() as i64;
        p.stage = if p.code != 0 {
            1
        } else {
            let board = if p.board.is_null() || *p.broken != 0 { std::ptr::null_mut() } else { p.board };
            if !b.ask(l, c.step, board, p.more as i32) {
                2
            } else {
                b.plan(l, l + 1 < layers);
                match b.close(c.step) {
                    1 => if p.more & 2 != 0 && !p.board.is_null() && *p.broken != 0 { 5 } else { 0 },
                    0 => 4,
                    _ => 3,
                }
            }
        };
        p.experts += middle.elapsed().as_nanos() as i64;
        if p.stage != 0 {
            b.counts.spare = b.free.len() as i64;
            return l;
        }
    }
    b.counts.spare = b.free.len() as i64;
    layers
}

/// Dónde están estos campos dentro de `Layer`: lo dice Python, que tiene la definición.
static THIRD: AtomicUsize = AtomicUsize::new(0);
static BOARD: AtomicUsize = AtomicUsize::new(0);

/// # Safety
/// Las direcciones de `n` y `f` son válidas.
#[no_mangle]
pub unsafe extern "C" fn bucle_abrir(n: *const Nucleo, f: *const Fijo, third: i64, board: i64) -> *mut Bucle {
    THIRD.store(third as usize, Ordering::Relaxed);
    BOARD.store(board as usize, Ordering::Relaxed);
    let (n, f) = (*n, *f);
    let layers = f.layers as usize;
    Box::into_raw(Box::new(Bucle {
        n,
        f,
        slots: Vec::new(),
        at: vec![NONE; layers * f.experts as usize],
        free: Vec::new(),
        leaving: Vec::new(),
        hoped: vec![Vec::new(); layers],
        asked: vec![Vec::new(); layers],
        now: Vec::new(),
        wanted: Vec::new(),
        places: Vec::new(),
        order: Vec::new(),
        counts: Cuentas::default(),
    }))
}

#[no_mangle]
pub extern "C" fn bucle_version() -> i32 {
    2
}

/// Recibe las ranuras. `kind`: 0 con un experto (`key`), 1 libre, 2 anulada a medias. `bases` y `address`: [ranuras, partes].
/// # Safety
/// Cada tabla tiene `count` filas.
#[no_mangle]
pub unsafe extern "C" fn bucle_tomar(
    b: *mut Bucle, count: i64, kind: *const u8, key: *const i32, state: *const i32, guess: *const u8, ticket: *const Ptr, bases: *const i64, address: *const i64, counts: *const Cuentas,
) {
    let b = &mut *b;
    let p = b.f.parts as usize;
    b.slots.clear();
    b.free.clear();
    b.leaving.clear();
    b.at.fill(NONE);
    b.hoped.iter_mut().for_each(Vec::clear);
    b.asked.iter_mut().for_each(Vec::clear);
    b.counts = *counts;
    for i in 0..count as usize {
        let row = |t: *const i64| std::slice::from_raw_parts(t.add(i * p), p).to_vec();
        let mut slot = Ranura { base: row(bases), address: row(address), ticket: *ticket.add(i), state: *state.add(i), guess: *guess.add(i) != 0, key: NONE };
        match *kind.add(i) {
            0 => {
                slot.key = *key.add(i);
                b.at[slot.key as usize] = i as i32;
                if slot.guess {
                    b.hoped[(slot.key as i64 / b.f.experts) as usize].push(slot.key);
                }
            }
            1 => b.free.push(i as i32),
            _ => b.leaving.push(i as i32),
        }
        b.slots.push(slot);
    }
    b.counts.spare = b.free.len() as i64;
}

/// Lo contrario de `bucle_tomar`, con las mismas tablas.
/// # Safety
/// Cada tabla tiene sitio para todas las ranuras.
#[no_mangle]
pub unsafe extern "C" fn bucle_devolver(
    b: *mut Bucle, kind: *mut u8, key: *mut i32, state: *mut i32, guess: *mut u8, ticket: *mut Ptr, address: *mut i64, counts: *mut Cuentas,
) -> i64 {
    let b = &mut *b;
    let p = b.f.parts as usize;
    for (i, slot) in b.slots.iter().enumerate() {
        *kind.add(i) = if slot.key >= 0 { 0 } else if b.leaving.contains(&(i as i32)) { 2 } else { 1 };
        *key.add(i) = slot.key;
        *state.add(i) = slot.state;
        *guess.add(i) = slot.guess as u8;
        *ticket.add(i) = slot.ticket;
        std::ptr::copy_nonoverlapping(slot.address.as_ptr(), address.add(i * p), p);
    }
    *counts = b.counts;
    let n = b.slots.len();
    b.slots.clear();
    n as i64
}

/// Primera mitad: encarga lo de la tarjeta, pide al disco lo que falta y adelanta la capa siguiente. 0 si no cabe todo.
/// `board`: la tarjeta, o nulo. `more`: 1, hay encargo aunque ningún experto elegido esté allí; 2, `step` ya sabe si la usa.
/// # Safety
/// `step` es la capa `l`, ya empezada.
#[no_mangle]
pub unsafe extern "C" fn bucle_pedir(b: *mut Bucle, l: i64, step: Ptr, board: Ptr, more: i32, ahead: i32) -> i32 {
    let b = &mut *b;
    if !b.ask(l, step, board, more) {
        return 0;
    }
    b.plan(l, ahead != 0);
    b.counts.spare = b.free.len() as i64;
    1
}

/// Segunda mitad: calcula y suma los expertos.
/// # Safety
/// Va después de un `bucle_pedir` que devolvió 1.
#[no_mangle]
pub unsafe extern "C" fn bucle_acabar(b: *mut Bucle, step: Ptr) -> i32 {
    (*b).close(step)
}

/// # Safety
/// `b` sigue abierto.
#[no_mangle]
pub unsafe extern "C" fn bucle_cuentas(b: *mut Bucle) -> *mut Cuentas {
    &mut (*b).counts
}

/// Añade una ranura vacía.
/// # Safety
/// `bases` tiene una dirección por parte.
#[no_mangle]
pub unsafe extern "C" fn bucle_crecer(b: *mut Bucle, bases: *const i64) {
    let b = &mut *b;
    let base = std::slice::from_raw_parts(bases, b.f.parts as usize).to_vec();
    b.free.push(b.slots.len() as i32);
    b.slots.push(Ranura { address: base.clone(), base, ticket: std::ptr::null_mut(), state: DONE, guess: false, key: NONE });
    b.counts.made += 1;
    b.counts.spare = b.free.len() as i64;
}

/// Qué expertos conviene pasar de la RAM a la tarjeta tras una palabra. Escribe pares (sale o -1, entra, ranura) y devuelve cuántos.
/// La ranura queda libre: hay que copiarla antes de la palabra siguiente.
/// # Safety
/// `out` tiene sitio para `3 * most` números.
#[no_mangle]
pub unsafe extern "C" fn bucle_tarjeta(b: *mut Bucle, slow: f64, room: i64, most: i64, out: *mut i64) -> i64 {
    let b = &mut *b;
    let total = (b.f.layers * b.f.experts) as usize;
    let used = std::slice::from_raw_parts_mut(b.f.used, total);
    used.iter_mut().for_each(|u| *u *= slow);
    let card = std::slice::from_raw_parts(b.f.card, total);
    let mut ready: Vec<(f64, i32)> = Vec::new();
    for s in 0..b.slots.len() {
        let k = b.slots[s].key;
        if k < 0 {
            continue;
        }
        if card[k as usize] != 0 {
            if !b.loading(s) {
                let s = b.remove(k); // calculado en la CPU por falta de sitio: sobra
                b.free.push(s);
            }
        } else if used[k as usize] >= 1.0 {
            ready.push((used[k as usize], k));
        }
    }
    ready.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut worst = (f64::INFINITY, NONE);
    if room == 0 {
        for (k, &place) in card.iter().enumerate() {
            if place != 0 && used[k] < worst.0 {
                worst = (used[k], k as i32);
            }
        }
    }
    let mut n = 0;
    for (value, k) in ready.into_iter().take(if room > 0 { most } else { 1 } as usize) {
        let s = b.at[k as usize];
        if n >= room.max(1) || (room == 0 && (worst.1 < 0 || worst.0 * 1.5 + 1.0 >= value)) {
            break;
        }
        if b.loading(s as usize) || b.slots[s as usize].state != DONE {
            continue;
        }
        *out.add(3 * n as usize) = worst.1 as i64;
        *out.add(3 * n as usize + 1) = k as i64;
        *out.add(3 * n as usize + 2) = s as i64;
        b.remove(k);
        b.free.push(s);
        n += 1;
    }
    n
}

/// # Safety
/// No se usa después.
#[no_mangle]
pub unsafe extern "C" fn bucle_cerrar(b: *mut Bucle) {
    drop(Box::from_raw(b));
}
