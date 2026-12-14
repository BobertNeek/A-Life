//! Optional motion capture for unattended rendering reviews. Screenshot delivery
//! is asynchronous and can be out of order. Record request times, never the
//! time the writer happened to finish. Playback uses the generated ffconcat.
use bevy::{
    prelude::On,
    render::{render_resource::TextureFormat, view::screenshot::ScreenshotCaptured},
};
use std::{
    fs::{self, File},
    io::{self, Write},
    path::Path,
    sync::{mpsc, Arc},
    thread,
};

// Bound the entire pipeline, including outstanding GPU requests. At 1080p
// six CPU images are 48 MiB. Never block gameplay waiting for disk space.
const CAPACITY: usize = 6;

struct Frame {
    slot: u32,
    at: f64,
    width: u32,
    height: u32,
    rgba: bool,
    pixels: Vec<u8>,
    _permit: Arc<()>,
}

pub(super) struct Motion {
    fps: f64,
    start: Option<f64>,
    slots: u32,
    limit: u32,
    permits: Arc<()>,
    tx: Option<Arc<mpsc::SyncSender<Frame>>>,
    writer: Option<thread::JoinHandle<io::Result<usize>>>,
}

impl Motion {
    pub(super) fn open(directory: &Path, fps: u32, limit: u32) -> io::Result<Self> {
        if !(1..=60).contains(&fps) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected 1–60 fps",
            ));
        }
        fs::create_dir_all(directory)?;
        let dir = directory.join("motion");
        fs::create_dir(&dir)?;
        let (tx, rx) = mpsc::sync_channel::<Frame>(CAPACITY);
        let writer = thread::Builder::new()
            .name("motion-writer".into())
            .spawn(move || {
                let mut saved = Vec::new();
                for mut frame in rx {
                    let path = dir.join(format!("frame-{:04}.bmp", frame.slot));
                    frame.write(&mut File::create_new(path)?)?;
                    saved.push((frame.slot, frame.at));
                }
                let mut list = File::create_new(dir.join("motion.ffconcat"))?;
                playlist(&mut list, &mut saved, fps)?;
                Ok(saved.len())
            })?;
        Ok(Self {
            fps: f64::from(fps),
            start: None,
            slots: 0,
            limit,
            permits: Arc::new(()),
            tx: Some(Arc::new(tx)),
            writer: Some(writer),
        })
    }

    pub(super) fn sample(
        &mut self,
        now: f64,
    ) -> Option<impl FnMut(On<ScreenshotCaptured>) + use<>> {
        if self.slots >= self.limit {
            if Arc::strong_count(&self.permits) == 1 {
                self.finish();
            }
            return None;
        }
        let at = now - *self.start.get_or_insert(now);
        // Advance on the original clock, so a single late frame doesn't
        // gradually turn a 60 Hz track into a much slower recording.
        let slot = (at * self.fps).floor() as u32;
        if slot < self.slots {
            return None;
        }
        self.slots = slot.saturating_add(1).min(self.limit);
        if slot >= self.limit || Arc::strong_count(&self.permits) > CAPACITY {
            return None;
        }
        let tx = Arc::downgrade(self.tx.as_ref()?);
        let mut permit = Some(self.permits.clone());
        Some(move |shot: On<ScreenshotCaptured>| {
            let (Some(tx), Some(permit)) = (tx.upgrade(), permit.take()) else {
                return;
            };
            let image = &shot.image;
            let rgba = match image.texture_descriptor.format {
                TextureFormat::Bgra8Unorm | TextureFormat::Bgra8UnormSrgb => false,
                TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb => true,
                other => {
                    eprintln!("Unsupported motion capture format {other:?}");
                    return;
                }
            };
            // Other observers, including F12, can share this exact screenshot.
            if let Some(data) = &image.data {
                let _ = tx.try_send(Frame {
                    slot,
                    at,
                    width: image.width(),
                    height: image.height(),
                    rgba,
                    pixels: data.clone(),
                    _permit: permit,
                });
            }
        })
    }

    fn finish(&mut self) {
        self.tx.take();
        if let Some(writer) = self.writer.take() {
            match writer.join() {
                Ok(Ok(n)) => eprintln!(
                    "Motion capture saved {n} of {} elapsed slots ({} missed)",
                    self.slots,
                    self.slots as usize - n
                ),
                Ok(Err(err)) => eprintln!("Motion capture failed: {err}"),
                Err(_) => eprintln!("Motion writer panicked"),
            }
        }
    }
}

impl Drop for Motion {
    fn drop(&mut self) {
        self.finish();
    }
}

impl Frame {
    // Top-down 32-bit BI_RGB keeps Bevy's native BGRA layout and row order.
    // The unused fourth byte can carry HDR brightness, not opacity.
    fn write(&mut self, out: &mut impl Write) -> io::Result<()> {
        let size = self
            .width
            .checked_mul(self.height)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(54))
            .filter(|&n| n > 54 && (n - 54) as usize == self.pixels.len())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid frame size"))?;
        let mut header = [0u8; 54];
        header[..2].copy_from_slice(b"BM");
        header[2..6].copy_from_slice(&size.to_le_bytes());
        header[10] = 54;
        header[14] = 40;
        header[18..22].copy_from_slice(&self.width.to_le_bytes());
        header[22..26].copy_from_slice(&(-(self.height as i32)).to_le_bytes());
        header[26] = 1;
        header[28] = 32;
        if self.rgba {
            for pixel in self.pixels.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }
        out.write_all(&header)?;
        out.write_all(&self.pixels)
    }
}

fn playlist(out: &mut impl Write, saved: &mut [(u32, f64)], fps: u32) -> io::Result<()> {
    saved.sort_unstable_by_key(|entry| entry.0);
    writeln!(out, "ffconcat version 1.0")?;
    for (i, &(slot, at)) in saved.iter().enumerate() {
        let duration = saved
            .get(i + 1)
            .map_or(1.0 / f64::from(fps), |next| next.1 - at);
        writeln!(
            out,
            "file frame-{slot:04}.bmp\noption framerate 1000\nduration {duration:.6}"
        )?;
    }
    // The concat demuxer needs the next timestamp to honour the final duration.
    if let Some(&(last, _)) = saved.last() {
        writeln!(out, "file frame-{last:04}.bmp\noption framerate 1000")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::prelude::{Image, World};

    #[test]
    fn records_request_times_and_colours_despite_late_delivery() {
        let root = std::env::temp_dir().join(format!("alife-motion-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let mut motion = Motion::open(&root, 60, 10).unwrap();
        assert!(Motion::open(&root, 60, 10).is_err());
        let mut world = World::new();
        let mut requests = Vec::new();
        for i in 0..CAPACITY {
            let observer = motion.sample(i as f64 * 0.021).unwrap();
            requests.push(world.spawn_empty().observe(observer).id());
        }
        assert!(motion.sample(0.135).is_none());
        for entity in requests.into_iter().rev() {
            let mut image = Image::default();
            image.texture_descriptor.format = TextureFormat::Rgba8UnormSrgb;
            image.data = Some(vec![37, 14, 93, 255]);
            world.trigger(ScreenshotCaptured { entity, image });
        }
        drop(motion);
        let dir = root.join("motion");
        let bytes = fs::read(dir.join("frame-0000.bmp")).unwrap();
        assert_eq!(&bytes[54..], &[93, 14, 37, 255]);
        let list = fs::read_to_string(dir.join("motion.ffconcat")).unwrap();
        assert!(list.starts_with(
            "ffconcat version 1.0\nfile frame-0000.bmp\noption framerate 1000\nduration 0.021000\nfile frame-0001.bmp"
        ));
        assert_eq!(list.matches("duration ").count(), CAPACITY);
        fs::remove_dir_all(root).unwrap();
    }
}
