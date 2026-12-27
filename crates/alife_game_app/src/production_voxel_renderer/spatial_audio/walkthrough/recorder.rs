//! Mirror Bevy's play_queued_audio_system at an in-memory Rodio mixer.
//! There is no AudioPlugin, audio device, window plugin, or real-time thread.
use super::*;
use bevy::audio::{GlobalVolume, PlaybackMode};
use bevy::prelude::{GlobalTransform, Without};
use rodio::{
    mixer::{mixer, Mixer, MixerSource},
    Player, SpatialPlayer,
};

pub(super) const RATE: usize = 44_100;

#[derive(Debug)]
pub(super) struct Start {
    pub frame: usize,
    pub sound: Option<Sound>,
    pub cue: Option<AudioCue>,
    pub bus: Option<AudioBus>,
    pub position: Option<Vec3>,
    pub speed: f32,
    pub gain: f32,
    pub spatial: bool,
}

pub(super) struct Recorder {
    mixer: Mixer,
    output: MixerSource,
    pub pcm: Vec<f32>,
    pub starts: Vec<Start>,
}

impl Recorder {
    pub fn new() -> Self {
        let (mixer, output) = mixer(2.try_into().unwrap(), (RATE as u32).try_into().unwrap());
        Self { mixer, output, pcm: Vec::new(), starts: Vec::new() }
    }

    pub fn capture(&mut self, app: &mut App, millis: usize) {
        assert!(!app.is_plugin_added::<AudioPlugin>());
        let world = app.world_mut();
        let (tf, listener) = world.query::<(&GlobalTransform, &SpatialListener)>().single(world).unwrap();
        let ears = [listener.left_ear_offset, listener.right_ear_offset].map(|p| tf.transform_point(p));
        assert_ne!(ears[0], ears[1], "Rodio cannot update active players with coincident ears");
        self.attach::<Samples>(world, ears);
        self.attach::<ProceduralSound>(world, ears);
        for (sink, settings) in world.query::<(&SpatialAudioSink, &PlaybackSettings)>().iter(world) {
            let scale = settings.spatial_scale.unwrap().0;
            sink.set_ears_position(ears[0] * scale, ears[1] * scale);
        }
        assert_eq!(millis * RATE % 1000, 0);
        self.pcm.extend((0..millis * RATE / 1000 * 2).map(|_| self.output.next().unwrap_or(0.0)));
        let ended: Vec<_> = world
            .query::<(Entity, &PlaybackSettings, Option<&AudioSink>, Option<&SpatialAudioSink>)>()
            .iter(world)
            .filter(|(_, settings, plain, spatial)| {
                matches!(settings.mode, PlaybackMode::Despawn)
                    && (plain.is_some_and(AudioSinkPlayback::empty) || spatial.is_some_and(AudioSinkPlayback::empty))
            })
            .map(|(e, ..)| e)
            .collect();
        for entity in ended {
            world.despawn(entity);
        }
    }

    fn attach<T: Asset + Decodable>(&mut self, world: &mut World, ears: [Vec3; 2]) {
        let global = world.resource::<GlobalVolume>().volume;
        let mut query = world.query_filtered::<(
            Entity,
            &AudioPlayer<T>,
            &PlaybackSettings,
            Option<&GlobalTransform>,
            Option<&Track>,
            Option<&AudioBus>,
            Option<&AudioCue>,
            Option<&sanctuary_audio::ProceduralGain>,
        ), (Without<AudioSink>, Without<SpatialAudioSink>)>();
        let sources = world.resource::<Assets<T>>();
        let queued: Vec<_> = query
            .iter(world)
            .map(|(e, player, settings, transform, track, bus, cue, level)| {
                let source = sources.get(&player.0).expect("player asset must exist at playback");
                let position = transform.map(GlobalTransform::translation);
                if matches!(settings.mode, PlaybackMode::Despawn) {
                    self.starts.push(Start {
                        frame: self.pcm.len() / 2,
                        sound: track.map(|t| t.sound),
                        cue: cue.copied(),
                        bus: bus.copied(),
                        position,
                        speed: settings.speed,
                        gain: (settings.volume * global).to_linear() * level.map_or(1., |v| v.get()),
                        spatial: settings.spatial,
                    });
                }
                (e, *settings, source.decoder(), position)
            })
            .collect();
        for (e, settings, decoder, position) in queued {
            assert!(!settings.paused && !settings.muted);
            assert!(settings.start_position.is_none() && settings.duration.is_none());
            let volume = settings.volume * global;
            if settings.spatial {
                let scale = settings.spatial_scale.unwrap().0;
                let player = SpatialPlayer::connect_new(
                    &self.mixer,
                    (position.unwrap() * scale).into(),
                    (ears[0] * scale).into(),
                    (ears[1] * scale).into(),
                );
                assert!(matches!(settings.mode, PlaybackMode::Despawn));
                player.append(decoder);
                let mut sink = SpatialAudioSink::new(player);
                sink.set_speed(settings.speed);
                sink.set_volume(volume);
                world.entity_mut(e).insert(sink);
            } else {
                let player = Player::connect_new(&self.mixer);
                if matches!(settings.mode, PlaybackMode::Loop) {
                    assert!(decoder.total_duration().is_some(), "never buffer an infinite decoder for repeat");
                    player.append(decoder.repeat_infinite());
                } else {
                    player.append(decoder);
                }
                let mut sink = AudioSink::new(player);
                sink.set_speed(settings.speed);
                sink.set_volume(volume);
                world.entity_mut(e).insert(sink);
            }
        }
    }

    pub fn finish(&self, name: &str) {
        let invalid = self.pcm.iter().filter(|x| !x.is_finite()).count();
        let clipped = self.pcm.iter().filter(|x| x.abs() >= 1.).count();
        let peak = self.pcm.iter().map(|v| v.abs()).fold(0., f32::max);
        let rms = rms(&self.pcm);
        let frames = self.pcm.len() / 2;
        let starts = self.starts.len();
        eprintln!("{name}: {frames} stereo frames, {starts} starts, peak={peak:.6}, rms={rms:.6?}, clipped={clipped}, nonfinite={invalid}");
        if let Some(dir) = std::env::var_os("ALIFE_TEST_AUDIO_OUTPUT") {
            let dir = std::path::Path::new(&dir);
            let trace: Vec<_> = self
                .starts
                .iter()
                .map(|s| {
                    serde_json::json!({
                        "frame": s.frame, "sound": s.sound.map(|v| format!("{v:?}")),
                        "cue": s.cue.map(|v| format!("{v:?}")),
                        "bus": s.bus.map(|v| format!("{v:?}")), "position": s.position.map(|v| v.to_array()),
                        "speed": s.speed, "gain": s.gain, "spatial": s.spatial,
                    })
                })
                .collect();
            let report = serde_json::json!({
                "rate": RATE, "frames": frames, "peak": peak, "rms": rms, "nonfinite": invalid, "clipped": clipped,
                "starts": trace,
            });
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(dir.join(format!("{name}.json")), serde_json::to_vec_pretty(&report).unwrap()).unwrap();
            // Raw IEEE float samples preserve over-range values for independent checks.
            let pcm: Vec<_> = self.pcm.iter().flat_map(|s| s.to_le_bytes()).collect();
            std::fs::write(dir.join(format!("{name}.f32le")), pcm).unwrap();
        }
        assert_eq!((invalid, clipped), (0, 0));
        assert!(peak > 0.01);
    }
}

pub(super) fn rms(pcm: &[f32]) -> [f64; 2] {
    assert!(!pcm.is_empty() && pcm.len().is_multiple_of(2));
    [0, 1].map(|channel| {
        let energy: f64 = pcm.iter().skip(channel).step_by(2).map(|x| f64::from(*x).powi(2)).sum();
        (energy / (pcm.len() / 2) as f64).sqrt()
    })
}
