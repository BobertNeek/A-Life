"""Refresh approved art receipts without replacing provenance or unrelated entries."""
import json
from pathlib import Path

from build_island_prop_catalog import CARE, FLORA, FOOD, GARDEN, TOYS, WILDLIFE

ROOT = Path(__file__).resolve().parents[1]
manifest = ROOT / 'crates/alife_game_app/assets/production_voxel_v1/production_asset_manifest.json'
data = json.loads(manifest.read_text())
# The island is the only playable map. Retain the reusable Highlands prop library.
retired = {'approved-terrain-chunks', 'approved-props'}
data['entries'] = [e for e in data['entries'] if e['asset_id'] not in retired]
entries = {e['local_path']: e for e in data['entries']}
paths = [ROOT / 'crates/alife_game_app/assets/creatures/hearthling/hearthling.glb']
paths += sorted((ROOT / 'crates/alife_game_app/assets/landscape').glob('*.glb'))
paths += [ROOT / 'crates/alife_game_app/assets/landscape/ground-detail.png']
paths += sorted((ROOT / 'crates/alife_game_app/assets/landscape/island').glob('*.glb'))
paths += [ROOT / 'crates/alife_game_app/assets/landscape/island/props.json']
paths += [ROOT / 'crates/alife_game_app/assets/landscape/island/geology' / name
          for name in ('pigment.png', 'relief.png', 'close-pigment.png', 'close-normal.png', 'close-roughness.png')]
paths += [ROOT / 'crates/alife_game_app/assets/hand/wizard-god-hand.glb']
island_v2 = ROOT / 'crates/alife_game_app/assets/landscape/island-v2'

for name in FOOD + GARDEN + FLORA + TOYS + CARE + ['props-v2']:
    layout = name == 'props-v2'
    path = island_v2 / ('props-v2.json' if layout else f'props/{name}.glb')
    local_path = path.relative_to(ROOT).as_posix()
    if local_path not in entries:
        entry = {
            'asset_id': 'approved-island-' + name.replace('_', '-'),
            'author': 'A-Life island art', 'external': False, 'final_art': False,
            'generated': True, 'generator': {
                'config_path': 'scripts/build_island_dressing.py' if layout else 'scripts/build_island_props.py',
                'date': '2026-12-08', 'seed': '43159' if layout else name,
                'tool': 'terrain-sampled biome placement' if layout else 'authored botanical and handcraft meshes',
            },
            'license': 'A-Life-Generated-Source', 'license_ref': 'README.md',
            'local_path': local_path, 'placeholder': False,
            'replacement_policy': 'regenerate-from-authored-island-source',
            'source': 'generated:island-v2-placement' if layout else 'generated:island-v2-handcraft',
            'usage_category': 'environment-dressing',
        }
        data['entries'].append(entry)
        entries[local_path] = entry
    paths.append(path)
paths.append(island_v2 / 'surface-detail.glb')
creatures = ROOT / 'crates/alife_game_app/assets/creatures'
for folder, names, generator in [
    ('wildlife', WILDLIFE, 'scripts/build_island_wildlife.py'),
    ('hearthling', ('hearthling_lod1', 'hearthling_lod2', 'hearthling_elder'), 'scripts/build_hearthling_distance.py'),
]:
    for name in names:
        path = creatures / folder / (name + '.glb')
        local_path = path.relative_to(ROOT).as_posix()
        if local_path not in entries:
            entry = dict(entries[paths[0].relative_to(ROOT).as_posix()])
            entry.update(asset_id='approved-' + name.replace('_','-'), local_path=local_path,
                         generator=dict(config_path=generator, date='2026-12-08', seed=name,
                                        tool='authored wildlife mesh' if folder == 'wildlife' else 'skinned Hearthling coat and mesh bake'),
                         source='generated:island-wildlife' if folder == 'wildlife' else 'generated:approved-hearthling-derivative',
                         replacement_policy='regenerate-from-authored-creature-source')
            entries[local_path] = entry
            data['entries'].append(entry)
        paths.append(path)
# The PBR pass finishes the existing geometry and supplies shared runtime images.
# Keep geometry-authoring provenance on existing receipts.
pbr_assets = [island_v2 / 'terrain-chunks.glb', *sorted((island_v2 / 'sanctuary').glob('*.glb')),
              *sorted((island_v2 / 'geology').glob('*.png'))]
paths.extend(pbr_assets)
surfaces = sorted((island_v2 / 'materials').glob('*'))
studies = sorted((island_v2 / 'source').glob('pbr-*-study.jpg'))
for path in surfaces + studies:
    local_path = path.relative_to(ROOT).as_posix()
    if local_path not in entries:
        study = path in studies
        entry = dict(entries[(island_v2 / 'terrain-chunks.glb').relative_to(ROOT).as_posix()])
        entry.update(asset_id='island-v2-pbr-' + path.stem, local_path=local_path,
                     author='A-Life island art',
                     generator=dict(config_path='scripts/build_island_pbr.py',
                                    date='2026-12-08', seed=path.stem,
                                    tool='Image 2 material study' if study else 'paint, tangent normal and material bake'),
                     source='generated:image2-material-study' if study else 'generated:island-v2-pbr',
                     replacement_policy='regenerate-from-authored-island-source')
        entries[local_path] = entry
        data['entries'].append(entry)
    paths.append(path)
hero = creatures / 'hearthling'
template = entries[(hero / 'hearthling.glb').relative_to(ROOT).as_posix()]
for path in [hero / 'hearthling.blend', hero / 'life-stages.json',
             *sorted((hero / 'groom').glob('*')), *sorted(hero.glob('hearthling*.glb'))]:
    local_path = path.relative_to(ROOT).as_posix()
    entry = entries.get(local_path)
    if entry is None:
        entry = dict(template)
        entry.update(asset_id='approved-hearthling-' + ('artist-mesh' if path.suffix == '.blend' else path.stem),
                     local_path=local_path)
        entries[local_path] = entry
        data['entries'].append(entry)
    study = path.suffix == '.jpg'
    groom = path.parent.name == 'groom'
    generator = ('build_hearthling_groom' if groom else 'render_hearthling_hero'
                 if path.suffix in {'.blend', '.json'} else 'build_hearthling_hero')
    entry.update(generator=dict(config_path=f'scripts/{generator}.py', date='2026-12-08', seed=path.stem,
                                tool='Image 2 material study' if study else 'Hearthling sculpt and groom bake'),
                 source='generated:image2-material-study' if study else 'generated:hearthling-fur-sculpt')
    if path not in paths:
        paths.append(path)
for path in paths:
    local_path = path.relative_to(ROOT).as_posix()
    entry = entries[local_path]
    if not (entry['asset_id'].startswith('approved-') or
            (entry['asset_id'].startswith('island-v2-') and path.is_relative_to(island_v2))):
        raise ValueError(f'Expected an approved registration for {local_path}')
    payload = path.read_bytes()
    # PortableAssetDigest canonicalizes text across Windows/Git line endings.
    digest_payload = payload.replace(b'\r\n', b'\n').replace(b'\r', b'\n') if path.suffix == '.json' else payload
    digest = 0xcbf29ce484222325
    for byte in digest_payload:
        digest = ((digest ^ byte) * 0x100000001b3) & 0xffffffffffffffff
    entry.update(digest=f'fnv1a64:{digest:016x}', size_bytes=len(payload))
manifest.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8', newline='\n')
print('Refreshed', len(paths), 'approved production assets; preserved registration metadata')
