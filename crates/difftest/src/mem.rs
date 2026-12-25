//! Virtual memory for the candidate side: either a direct short-descriptor walk on every access,
//! written independently of `cpu::mmu`, or `cpu::mmu` itself with its TLB.
use n42_core::bus::{Ram, Size};
use n42_core::cpu::mmu::{CpuContext, Host, Vm};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use n42_core::cpu::{Access, CpuState, Fault, Maintenance, Memory, Trap};

pub struct TestMem<'a> {
    pub ram: &'a Ram,
    core: Option<Box<CpuContext>>,
    /// The case reached the runner's own pages, whose contents only the reference has.
    pub reached_runner: bool,
}

/// There are no devices and no translated code behind a test.
pub struct Nothing;
impl Host for Nothing {
    fn mmio_read(&mut self, _: u32, _: Size) -> Option<u32> { None }
    fn mmio_write(&mut self, _: u32, _: Size, _: u32) -> bool { false }
    fn is_code_page(&self, _: u32) -> bool { false }
    fn code_written(&mut self, _: u32, _: u32) {}
    fn maintain(&mut self, _: Maintenance, _: bool) {}
    fn now(&mut self) -> Result<u64, Trap> { Err(Trap::Undefined) }
}

impl<'a> TestMem<'a> {
    pub fn new(ram: &'a Ram, core_mmu: bool) -> Self { Self { ram, core: core_mmu.then(|| CpuContext::new(0)), reached_runner: false } }
    fn vm(&self) -> Option<Vm<'_, Nothing>> { self.core.as_ref().map(|c| Vm { ram: self.ram, tlb: &c.tlb, host: Nothing }) }
    fn note(&mut self, cpu: &CpuState, va: u32) { self.reached_runner |= va >> 13 == crate::layout::BASE >> 13 && cpu.privileged() }
    /// Forgets the previous case's translations.
    pub fn begin(&mut self, cpu: &mut CpuState) {
        // Never repeats, so that no candidate mistakes this case for an earlier one. The gap is
        // for the instructions of a case that bump the epoch themselves.
        static EPOCH: AtomicU32 = AtomicU32::new(0x100);
        cpu.tlb_epoch = EPOCH.fetch_add(0x100, Relaxed);
        self.reached_runner = false;
        if let Some(mut vm) = self.vm() { vm.maintain(cpu, Maintenance::TlbAll, false) }
    }
}

const SCTLR_AFE: u32 = 1 << 29;

impl TestMem<'_> {
    /// Physical address for one access inside a page, or the fault status without WnR.
    pub fn walk(&self, cpu: &CpuState, va: u32, access: Access, user: bool) -> Result<u32, u32> {
        let c = &cpu.cp15;
        if c.sctlr & 1 == 0 { return Ok(va) }
        let n = c.ttbcr & 7;
        let base = if n == 0 || va >> (32 - n) == 0 { c.ttbr0 & !(0x3fff >> n) } else { c.ttbr1 & !0x3fff };
        let l1 = self.ram.read_u32(base | va >> 20 << 2).ok_or(0xcu32)?;
        let mut domain = l1 >> 5 & 0xf;
        // PXN is bit 2 of a table descriptor and bit 0 of a section.
        let pxn = if l1 & 3 == 1 { l1 >> 2 & 1 } else { l1 & 1 };
        let (pa, ap, xn, section) = match l1 & 3 {
            0 => return Err(5),
            1 => {
                let l2 = self.ram.read_u32(l1 & !0x3ff | (va >> 12 & 0xff) << 2).ok_or(0xe | domain << 4)?;
                let ap = l2 >> 4 & 3 | l2 >> 7 & 4;
                match l2 & 3 {
                    0 => return Err(7 | domain << 4),
                    1 => (l2 & 0xffff_0000 | va & 0xffff, ap, l2 >> 15 & 1, 0),
                    _ => (l2 & 0xffff_f000 | va & 0xfff, ap, l2 & 1, 0),
                }
            }
            _ => {
                let ap = l1 >> 10 & 3 | l1 >> 13 & 4;
                let supersection = l1 >> 18 & 1 != 0;
                if supersection { domain = 0 }
                let mask = if supersection { 0x00ff_ffff } else { 0x000f_ffff };
                (l1 & !mask | va & mask, ap, l1 >> 4 & 1, 2)
            }
        };
        let status = |page: u32| Err((page - section) | domain << 4);
        let afe = c.sctlr & SCTLR_AFE != 0;
        if afe && ap & 1 == 0 { return Err(if section != 0 { 3 } else { 6 } | domain << 4) }
        match c.dacr >> (domain * 2) & 3 { 1 => {} 3 => return Ok(pa), _ => return status(0xb) }
        let (read, write) = match (ap, user) {
            (0, _) => (false, false),
            (1, _) => (!user, !user),
            (2, _) => (true, !user),
            (3, _) => (true, true),
            (5, _) => (!user, false),
            (6 | 7, _) => (true, false),
            _ => (false, false),
        };
        let ok = match access { Access::Read => read, Access::Write => write, Access::Fetch => read && xn == 0 && (user || pxn == 0) };
        if ok { Ok(pa) } else { status(0xf) }
    }

    fn page(&self, cpu: &CpuState, va: u32, access: Access, user: bool) -> Result<u32, Trap> {
        self.walk(cpu, va, access, user).map_err(|status| {
            let fsr = status | if access == Access::Write { 1 << 11 } else { 0 };
            Trap::Fault(Fault { access, fsr, far: va })
        })
    }

    /// Translates `len` bytes, both pages before anything is accessed. `align` is checked only
    /// when SCTLR.A is set; instructions that always need alignment check it themselves.
    fn pages(&self, cpu: &CpuState, va: u32, len: u32, access: Access, user: bool, align: u32) -> Result<(u32, u32), Trap> {
        if cpu.cp15.sctlr & 2 != 0 && va % align != 0 {
            let fsr = 1 | if access == Access::Write { 1 << 11 } else { 0 };
            return Err(Trap::Fault(Fault { access, fsr, far: va }));
        }
        let first = self.page(cpu, va, access, user)?;
        let left = 0x1000 - (va & 0xfff);
        let second = if left < len { self.page(cpu, va.wrapping_add(left), access, user)? } else { first.wrapping_add(left) };
        Ok((first, second))
    }

    fn load(&self, cpu: &CpuState, va: u32, len: u32, access: Access, user: bool, align: u32) -> Result<u64, Trap> {
        let (first, second) = self.pages(cpu, va, len, access, user, align)?;
        let left = (0x1000 - (va & 0xfff)).min(len) as usize;
        let mut bytes = [0; 8];
        if !self.ram.read(first, &mut bytes[..left]) { return Err(external(va, access)) }
        if left < len as usize && !self.ram.read(second, &mut bytes[left..len as usize]) { return Err(external(va, access)) }
        Ok(u64::from_le_bytes(bytes))
    }
    fn store(&self, cpu: &CpuState, va: u32, len: u32, value: u64, user: bool, align: u32) -> Result<(), Trap> {
        let (first, second) = self.pages(cpu, va, len, Access::Write, user, align)?;
        let left = (0x1000 - (va & 0xfff)).min(len) as usize;
        let bytes = value.to_le_bytes();
        if !self.ram.write(first, &bytes[..left]) { return Err(external(va, Access::Write)) }
        if left < len as usize && !self.ram.write(second, &bytes[left..len as usize]) { return Err(external(va, Access::Write)) }
        Ok(())
    }
    pub fn fetch(&self, cpu: &CpuState, va: u32, len: u32) -> Result<u32, Trap> {
        if let Some(mut vm) = self.vm() { return vm.fetch(cpu, va, if len == 2 { Size::Half } else { Size::Word }) }
        self.load(cpu, va, len, Access::Fetch, !cpu.privileged(), 1).map(|v| v as u32)
    }
}

fn external(far: u32, access: Access) -> Trap {
    Trap::Fault(Fault { access, fsr: 8 | if access == Access::Write { 1 << 11 } else { 0 }, far })
}

impl Memory for TestMem<'_> {
    fn read(&mut self, cpu: &CpuState, va: u32, size: Size, user: bool) -> Result<u32, Trap> {
        self.note(cpu, va);
        if let Some(mut vm) = self.vm() { return vm.read(cpu, va, size, user) }
        self.load(cpu, va, size as u32, Access::Read, user || !cpu.privileged(), size as u32).map(|v| v as u32)
    }
    fn write(&mut self, cpu: &CpuState, va: u32, size: Size, value: u32, user: bool) -> Result<(), Trap> {
        self.note(cpu, va);
        if let Some(mut vm) = self.vm() { return vm.write(cpu, va, size, value, user) }
        self.store(cpu, va, size as u32, value as u64, user || !cpu.privileged(), size as u32)
    }
    fn read64(&mut self, cpu: &CpuState, va: u32) -> Result<u64, Trap> {
        self.note(cpu, va);
        if let Some(mut vm) = self.vm() { return vm.read64(cpu, va) }
        self.load(cpu, va, 8, Access::Read, !cpu.privileged(), 4)
    }
    fn write64(&mut self, cpu: &CpuState, va: u32, value: u64) -> Result<(), Trap> {
        self.note(cpu, va);
        if let Some(mut vm) = self.vm() { return vm.write64(cpu, va, value) }
        self.store(cpu, va, 8, value, !cpu.privileged(), 4)
    }
    fn compare_exchange(&mut self, cpu: &CpuState, va: u32, bytes: u32, old: u64, new: u64) -> Result<bool, Trap> {
        self.note(cpu, va);
        if let Some(mut vm) = self.vm() { return vm.compare_exchange(cpu, va, bytes, old, new) }
        self.pages(cpu, va, bytes, Access::Write, !cpu.privileged(), bytes)?;
        if self.load(cpu, va, bytes, Access::Write, !cpu.privileged(), bytes)? != old { return Ok(false) }
        self.store(cpu, va, bytes, new, !cpu.privileged(), bytes)?;
        Ok(true)
    }
    fn translate(&mut self, cpu: &CpuState, va: u32, access: Access, user: bool) -> Result<u32, Trap> {
        if let Some(mut vm) = self.vm() { return vm.translate(cpu, va, access, user) }
        self.page(cpu, va, access, user)
    }
    fn maintain(&mut self, cpu: &CpuState, op: Maintenance, broadcast: bool) {
        if let Some(mut vm) = self.vm() { vm.maintain(cpu, op, broadcast) }
    }
}
