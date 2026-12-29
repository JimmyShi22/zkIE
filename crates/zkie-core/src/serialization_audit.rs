//! Research-only fixed-integer bincode byte accounting. Categories are disjoint;
//! nested Sumcheck bytes are excluded from the enclosing Range/GKR category.
use serde::ser::*;
use std::{cell::RefCell, fmt};
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Sizes {
    pub pcs_batch: u64,
    pub opening_receipt: u64,
    pub sumcheck: u64,
    pub gkr: u64,
    pub range: u64,
    pub other: u64,
}
impl Sizes {
    pub fn total(&self) -> u64 {
        self.pcs_batch + self.opening_receipt + self.sumcheck + self.gkr + self.range + self.other
    }
    fn add(&mut self, b: &Self) {
        self.pcs_batch += b.pcs_batch;
        self.opening_receipt += b.opening_receipt;
        self.sumcheck += b.sumcheck;
        self.gkr += b.gkr;
        self.range += b.range;
        self.other += b.other;
    }
    fn bytes(n: u64, c: Kind) -> Self {
        let mut s = Self::default();
        match c {
            Kind::Pcs => s.pcs_batch = n,
            Kind::Receipt => s.opening_receipt = n,
            Kind::Sumcheck => s.sumcheck = n,
            Kind::Gkr => s.gkr = n,
            Kind::Range => s.range = n,
            Kind::Other => s.other = n,
        };
        s
    }
}
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Pcs,
    Receipt,
    Sumcheck,
    Gkr,
    Range,
    Other,
}
fn named(parent: Kind, name: &str) -> Kind {
    if parent == Kind::Pcs || parent == Kind::Receipt {
        return parent;
    }
    match name {
        "zkie_pcs_batch" => Kind::Pcs,
        "zkie_opening" => Kind::Receipt,
        "zkie_sumcheck" => Kind::Sumcheck,
        "zkie_gkr" => Kind::Gkr,
        "zkie_range" => Kind::Range,
        _ => parent,
    }
}
#[derive(Debug)]
pub struct Error(String);
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}
impl std::error::Error for Error {}
impl serde::ser::Error for Error {
    fn custom<T: fmt::Display>(m: T) -> Self {
        Self(m.to_string())
    }
}
pub type Decoder<'a> = dyn Fn(&[u8]) -> Option<Sizes> + 'a;
struct Value {
    sizes: Sizes,
    byte: Option<u8>,
}
#[derive(Clone, Copy)]
struct Audit<'a> {
    kind: Kind,
    decoder: Option<&'a Decoder<'a>>,
}
struct Compound<'a> {
    audit: Audit<'a>,
    sizes: Sizes,
    bytes: Option<Vec<u8>>,
}
impl<'a> Compound<'a> {
    fn new(a: Audit<'a>, header: u64, bytes: bool) -> Self {
        Self {
            audit: a,
            sizes: Sizes::bytes(header, a.kind),
            bytes: bytes.then(Vec::new),
        }
    }
    fn field<T: serde::Serialize + ?Sized>(&mut self, v: &T) -> Result<(), Error> {
        let x = v.serialize(self.audit)?;
        self.sizes.add(&x.sizes);
        if let Some(bytes) = &mut self.bytes {
            if let Some(b) = x.byte {
                bytes.push(b)
            } else {
                self.bytes = None
            }
        };
        Ok(())
    }
    fn finish(mut self) -> Result<Value, Error> {
        if let (Some(bytes), Some(decode)) = (&self.bytes, self.audit.decoder) {
            if let Some(s) = decode(bytes) {
                if s.total() != bytes.len() as u64 {
                    return Err(Error("nested blob size mismatch".into()));
                };
                self.sizes = Sizes::bytes(8, self.audit.kind);
                self.sizes.add(&s)
            }
        }
        Ok(Value {
            sizes: self.sizes,
            byte: None,
        })
    }
}
macro_rules! primitive {
    ($name:ident,$t:ty,$n:expr) => {
        fn $name(self, _v: $t) -> Result<Value, Error> {
            Ok(Value {
                sizes: Sizes::bytes($n, self.kind),
                byte: None,
            })
        }
    };
}
impl<'a> Serializer for Audit<'a> {
    type Ok = Value;
    type Error = Error;
    type SerializeSeq = Compound<'a>;
    type SerializeTuple = Compound<'a>;
    type SerializeTupleStruct = Compound<'a>;
    type SerializeTupleVariant = Compound<'a>;
    type SerializeMap = Compound<'a>;
    type SerializeStruct = Compound<'a>;
    type SerializeStructVariant = Compound<'a>;
    primitive!(serialize_bool, bool, 1);
    primitive!(serialize_i8, i8, 1);
    primitive!(serialize_i16, i16, 2);
    primitive!(serialize_i32, i32, 4);
    primitive!(serialize_i64, i64, 8);
    primitive!(serialize_i128, i128, 16);
    primitive!(serialize_u16, u16, 2);
    primitive!(serialize_u32, u32, 4);
    primitive!(serialize_u64, u64, 8);
    primitive!(serialize_u128, u128, 16);
    primitive!(serialize_f32, f32, 4);
    primitive!(serialize_f64, f64, 8);
    fn serialize_u8(self, v: u8) -> Result<Value, Error> {
        Ok(Value {
            sizes: Sizes::bytes(1, self.kind),
            byte: Some(v),
        })
    }
    fn serialize_char(self, v: char) -> Result<Value, Error> {
        Ok(Value {
            sizes: Sizes::bytes(v.len_utf8() as u64, self.kind),
            byte: None,
        })
    }
    fn serialize_str(self, v: &str) -> Result<Value, Error> {
        Ok(Value {
            sizes: Sizes::bytes(8 + v.len() as u64, self.kind),
            byte: None,
        })
    }
    fn serialize_bytes(self, v: &[u8]) -> Result<Value, Error> {
        let mut sizes = Sizes::bytes(8, self.kind);
        if let Some(s) = self.decoder.and_then(|d| d(v)) {
            if s.total() != v.len() as u64 {
                return Err(Error("blob size mismatch".into()));
            };
            sizes.add(&s)
        } else {
            sizes.add(&Sizes::bytes(v.len() as u64, self.kind))
        };
        Ok(Value { sizes, byte: None })
    }
    fn serialize_none(self) -> Result<Value, Error> {
        Ok(Value {
            sizes: Sizes::bytes(1, self.kind),
            byte: None,
        })
    }
    fn serialize_some<T: serde::Serialize + ?Sized>(self, v: &T) -> Result<Value, Error> {
        let mut x = v.serialize(self)?;
        x.sizes.add(&Sizes::bytes(1, self.kind));
        x.byte = None;
        Ok(x)
    }
    fn serialize_unit(self) -> Result<Value, Error> {
        Ok(Value {
            sizes: Sizes::default(),
            byte: None,
        })
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<Value, Error> {
        self.serialize_unit()
    }
    fn serialize_unit_variant(
        self,
        name: &'static str,
        _: u32,
        _: &'static str,
    ) -> Result<Value, Error> {
        Ok(Value {
            sizes: Sizes::bytes(4, named(self.kind, name)),
            byte: None,
        })
    }
    fn serialize_newtype_struct<T: serde::Serialize + ?Sized>(
        self,
        name: &'static str,
        v: &T,
    ) -> Result<Value, Error> {
        v.serialize(Audit {
            kind: named(self.kind, name),
            ..self
        })
    }
    fn serialize_newtype_variant<T: serde::Serialize + ?Sized>(
        self,
        name: &'static str,
        _: u32,
        _: &'static str,
        v: &T,
    ) -> Result<Value, Error> {
        let a = Audit {
            kind: named(self.kind, name),
            ..self
        };
        let mut x = v.serialize(a)?;
        x.sizes.add(&Sizes::bytes(4, a.kind));
        x.byte = None;
        Ok(x)
    }
    fn serialize_seq(self, len: Option<usize>) -> Result<Compound<'a>, Error> {
        len.ok_or_else(|| Error("unknown sequence length".into()))?;
        Ok(Compound::new(self, 8, true))
    }
    fn serialize_tuple(self, _: usize) -> Result<Compound<'a>, Error> {
        Ok(Compound::new(self, 0, false))
    }
    fn serialize_tuple_struct(self, name: &'static str, _: usize) -> Result<Compound<'a>, Error> {
        Ok(Compound::new(
            Audit {
                kind: named(self.kind, name),
                ..self
            },
            0,
            false,
        ))
    }
    fn serialize_tuple_variant(
        self,
        name: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Compound<'a>, Error> {
        Ok(Compound::new(
            Audit {
                kind: named(self.kind, name),
                ..self
            },
            4,
            false,
        ))
    }
    fn serialize_map(self, len: Option<usize>) -> Result<Compound<'a>, Error> {
        len.ok_or_else(|| Error("unknown map length".into()))?;
        Ok(Compound::new(self, 8, false))
    }
    fn serialize_struct(self, name: &'static str, _: usize) -> Result<Compound<'a>, Error> {
        Ok(Compound::new(
            Audit {
                kind: named(self.kind, name),
                ..self
            },
            0,
            false,
        ))
    }
    fn serialize_struct_variant(
        self,
        name: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Compound<'a>, Error> {
        Ok(Compound::new(
            Audit {
                kind: named(self.kind, name),
                ..self
            },
            4,
            false,
        ))
    }
    fn is_human_readable(&self) -> bool {
        false
    }
}
macro_rules! compound {
    ($tr:ident,$field:ident) => {
        impl $tr for Compound<'_> {
            type Ok = Value;
            type Error = Error;
            fn $field<T: serde::Serialize + ?Sized>(&mut self, v: &T) -> Result<(), Error> {
                self.field(v)
            }
            fn end(self) -> Result<Value, Error> {
                self.finish()
            }
        }
    };
}
compound!(SerializeSeq, serialize_element);
compound!(SerializeTuple, serialize_element);
compound!(SerializeTupleStruct, serialize_field);
compound!(SerializeTupleVariant, serialize_field);
impl SerializeMap for Compound<'_> {
    type Ok = Value;
    type Error = Error;
    fn serialize_key<T: serde::Serialize + ?Sized>(&mut self, v: &T) -> Result<(), Error> {
        self.field(v)
    }
    fn serialize_value<T: serde::Serialize + ?Sized>(&mut self, v: &T) -> Result<(), Error> {
        self.field(v)
    }
    fn end(self) -> Result<Value, Error> {
        self.finish()
    }
}
impl SerializeStruct for Compound<'_> {
    type Ok = Value;
    type Error = Error;
    fn serialize_field<T: serde::Serialize + ?Sized>(
        &mut self,
        _: &'static str,
        v: &T,
    ) -> Result<(), Error> {
        self.field(v)
    }
    fn end(self) -> Result<Value, Error> {
        self.finish()
    }
}
impl SerializeStructVariant for Compound<'_> {
    type Ok = Value;
    type Error = Error;
    fn serialize_field<T: serde::Serialize + ?Sized>(
        &mut self,
        _: &'static str,
        v: &T,
    ) -> Result<(), Error> {
        self.field(v)
    }
    fn end(self) -> Result<Value, Error> {
        self.finish()
    }
}
thread_local! {static LEGACY:RefCell<bool>=const{RefCell::new(false)};}
pub(crate) fn legacy_receipts() -> bool {
    LEGACY.with(|x| *x.borrow())
}
pub fn with_legacy_receipts<T>(legacy: bool, f: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            LEGACY.with(|x| *x.borrow_mut() = self.0)
        }
    }
    let _reset = Reset(LEGACY.with(|x| x.replace(legacy)));
    f()
}
pub fn measure<T: serde::Serialize + ?Sized>(
    v: &T,
    decoder: Option<&Decoder<'_>>,
) -> Result<Sizes, Error> {
    Ok(v.serialize(Audit {
        kind: Kind::Other,
        decoder,
    })?
    .sizes)
}
