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

