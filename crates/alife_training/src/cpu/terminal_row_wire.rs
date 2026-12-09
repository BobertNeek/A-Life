//! Diagnostic research rows cannot masquerade as ordinary trainer inputs.
use serde::{Serialize, Serializer};

pub(super) fn serialize<T: Serialize + ?Sized, S: Serializer>(
    flat: &T,
    research: bool,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    if research {
        #[derive(Serialize)]
        struct Research<'a, T: ?Sized> {
            terminal_context2135_research_record_v1: &'a T,
        }
        Research {
            terminal_context2135_research_record_v1: flat,
        }
        .serialize(serializer)
    } else {
        flat.serialize(serializer)
    }
}
