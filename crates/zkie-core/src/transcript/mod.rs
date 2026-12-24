/// A replaceable source of protocol challenges. Implementations must bind
/// messages before deriving each challenge according to their protocol.
pub trait Transcript {
    type Challenge;
    fn append(&mut self, label: &[u8], message: &[u8]);
    fn challenge(&mut self, label: &[u8]) -> Self::Challenge;
}
