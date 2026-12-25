use super::{Error, Result, bytes, cstr, le32};
const NAME: usize = 32;
const MAX_DEPTH: usize = 16;

#[derive(Debug, Clone)]
pub struct Property {
    pub name: String,
    /// Set when the bootloader is expected to replace the value (it holds a syscfg recipe).
    pub placeholder: bool,
    pub value: Vec<u8>,
}
#[derive(Debug, Clone, Default)]
pub struct Node { pub properties: Vec<Property>, pub children: Vec<Node> }

impl Node {
    pub fn parse(d: &[u8]) -> Result<Node> { parse(d, &mut 0, 0) }
    pub fn get(&self, name: &str) -> Option<&[u8]> {
        self.properties.iter().find(|p| p.name == name).map(|p| p.value.as_slice())
    }
    pub fn name(&self) -> String { self.get("name").map(cstr).unwrap_or_default() }
    pub fn serialize(&self, out: &mut Vec<u8>) {
        out.extend((self.properties.len() as u32).to_le_bytes());
        out.extend((self.children.len() as u32).to_le_bytes());
        for p in &self.properties {
            let mut name = [0; NAME];
            let n = p.name.len().min(NAME - 1);
            name[..n].copy_from_slice(&p.name.as_bytes()[..n]);
            out.extend(name);
            out.extend((p.value.len() as u32 | (p.placeholder as u32) << 31).to_le_bytes());
            out.extend(&p.value);
            out.resize(out.len().next_multiple_of(4), 0);
        }
        for c in &self.children { c.serialize(out) }
    }
}
fn parse(d: &[u8], at: &mut usize, depth: usize) -> Result<Node> {
    if depth > MAX_DEPTH { return Err(Error("device tree too deep")) }
    let (props, children) = (le32(d, *at)?, le32(d, *at + 4)?);
    *at += 8;
    let mut node = Node::default();
    for _ in 0..props {
        let raw = le32(d, *at + NAME)?;
        let len = (raw & 0x7fff_ffff) as usize;
        let name = cstr(bytes(d, *at, NAME)?);
        let value = bytes(d, *at + NAME + 4, len)?.to_vec();
        node.properties.push(Property { name, placeholder: raw >> 31 != 0, value });
        *at += NAME + 4 + len.next_multiple_of(4);
    }
    for _ in 0..children { node.children.push(parse(d, at, depth + 1)?) }
    Ok(node)
}
