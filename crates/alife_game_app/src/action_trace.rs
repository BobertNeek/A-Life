//! JSON Lines output shared by the graphical and headless action recorders.
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

pub(crate) struct ActionTraceWriter<W = File> {
    output: W,
    line: Vec<u8>,
}

impl ActionTraceWriter {
    pub(crate) fn create(path: impl AsRef<Path>) -> io::Result<Self> {
        Ok(Self { output: File::create_new(path)?, line: Vec::new() })
    }
}

impl<W: Write> ActionTraceWriter<W> {
    pub(crate) fn write_row(&mut self, row: &serde_json::Value) -> io::Result<()> {
        // Formatting a Value directly into a File issues a write per JSON fragment.
        // Reuse the space, but publish the whole line before the tick returns.
        self.line.clear();
        serde_json::to_writer(&mut self.line, row)?;
        self.line.push(b'\n');
        self.output.write_all(&self.line)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[derive(Default)]
    struct Writes(Vec<Vec<u8>>);

    impl Write for Writes {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.push(bytes.to_vec());
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn each_tick_writes_one_complete_line_with_the_original_bytes() {
        let mut writer = ActionTraceWriter { output: Writes::default(), line: Vec::new() };
        let rows = [
            json!({"world_tick": 42, "food": vec![json!({"position": [1.25, 2, 3]}); 3000], "utterance": "\"\u{03bb}\"\n!"}),
            json!({"world_tick": 43, "actions": [], "target": null}),
        ];
        for (i, row) in rows.iter().enumerate() {
            writer.write_row(row).unwrap();
            assert_eq!(writer.output.0.len(), i + 1);
            assert_eq!(writer.output.0[i], format!("{row}\n").as_bytes());
        }
    }

    #[test]
    fn incomplete_output_is_reported_on_the_same_tick() {
        let mut sink = [0; 3];
        let mut writer = ActionTraceWriter { output: sink.as_mut_slice(), line: Vec::new() };
        let error = writer.write_row(&json!({"world_tick": 42})).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::WriteZero);
    }
}
