"""Discover and validate paired CAD inspection inputs."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import tempfile
import zipfile


@dataclass(frozen=True)
class ComponentSpec:
    stencil_id: int
    name: str
    node_id: int


@dataclass(frozen=True)
class Assembly:
    assembly_id: str
    cad: Path
    mask: Path
    mapping: Path
    real_images: tuple[Path, ...]
    specs: tuple[ComponentSpec, ...]
    warnings: tuple[str, ...] = ()


@contextmanager
def dataset_root(source: Path):
    """Use a directory directly or safely extract a ZIP into a temporary folder."""
    if source.is_dir():
        yield source.resolve()
        return
    if not source.is_file() or not zipfile.is_zipfile(source):
        raise ValueError(f'Expected a dataset directory or ZIP: {source}')
    with tempfile.TemporaryDirectory(prefix='cadinspect-') as tmp:
        root = Path(tmp)
        with zipfile.ZipFile(source) as archive:
            if sum(x.file_size for x in archive.infolist()) > 2 * 1024**3:
                raise ValueError('ZIP exceeds 2 GiB uncompressed limit')
            seen = set()
            for member in archive.infolist():
                name = member.filename.replace('\\', '/')
                rel = PurePosixPath(name)
                if rel.is_absolute() or PureWindowsPath(name).drive or '..' in rel.parts or not rel.parts:
                    raise ValueError(f'Unsafe ZIP member: {name}')
                if any(':' in p for p in rel.parts):
                    raise ValueError(f'Unsafe ZIP member: {name}')
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError(f'ZIP symlink not supported: {name}')
                target = root.joinpath(*rel.parts)
                if not target.resolve().is_relative_to(root.resolve()):
                    raise ValueError(f'Unsafe ZIP member: {name}')
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    key = str(rel).casefold()
                    if key in seen:
                        raise ValueError(f'Duplicate ZIP member: {name}')
                    seen.add(key)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(member) as src, target.open('xb') as dst:
                        shutil.copyfileobj(src, dst)
        yield root


def parse_mapping(path: Path) -> tuple[str, tuple[ComponentSpec, ...]]:
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(data, dict) or len(data) != 1:
        raise ValueError(f'{path}: expected one mask-name mapping')
    mask_name, entries = next(iter(data.items()))
    if not isinstance(entries, list) or not entries:
        raise ValueError(f'{path}: expected a nonempty component list')
    specs = []
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f'{path}: invalid component record')
        sid, name, node = entry.get('StencilValue'), entry.get('Name'), entry.get('NodeId')
        if type(sid) is not int or not 1 <= sid <= 255 or sid in seen:
            raise ValueError(f'{path}: duplicate or invalid stencil ID {sid!r}')
        if not isinstance(name, str) or not name.strip() or type(node) is not int:
            raise ValueError(f'{path}: invalid name or NodeId for {sid}')
        seen.add(sid)
        specs.append(ComponentSpec(sid, name, node))
    return mask_name, tuple(sorted(specs, key=lambda s: s.stencil_id))


def discover(root: Path) -> list[Assembly]:
    mappings = sorted(p for p in root.rglob('*.json') if p.name.casefold() == '0000.json' or p.stem.casefold().endswith('_partnamestopixelmap'))
    if not mappings:
        raise ValueError(f'No supported mapping JSON found in {root}')
    result = []
    assembly_ids = set()
    for mapping in mappings:
        folder = mapping.parent
        named_mask, specs = parse_mapping(mapping)
        files = {}
        for path in folder.iterdir():
            if path.is_file():
                key = path.name.casefold()
                if key in files:
                    raise ValueError(f'{folder}: ambiguous case-insensitive filename {path.name}')
                files[key] = path
        if mapping.name.casefold() == '0000.json':
            cad = files.get('fg_00.png')
            real = sorted(p for k, p in files.items() if k.startswith('bg_00') and p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
            candidates = [p for k,p in files.items() if k.startswith('mask_') and p.suffix.lower() in ('.png','.bmp')]
            assembly_id = folder.relative_to(root).as_posix()
        else:
            prefix = mapping.stem[:-len('_PartNamesToPixelMap')].casefold()
            cad = files.get(prefix + '_cad.png')
            real = sorted(p for k,p in files.items() if p.stem.casefold() == prefix + '_real' and p.suffix.lower() in ('.png','.jpg','.jpeg'))
            candidates = [p for k,p in files.items() if p.stem.casefold() == prefix + '_mask' and p.suffix.lower() in ('.png','.bmp')]
            assembly_id = (folder.relative_to(root) / prefix).as_posix()
        mask = files.get(named_mask.casefold())
        warnings = []
        if mask is None:
            if len(candidates) != 1:
                raise ValueError(f'{mapping}: cannot uniquely resolve mask {named_mask!r}')
            mask = candidates[0]
            warnings.append(f'Mapping references {named_mask}; resolved to {mask.name}')
        if cad is None or not real:
            raise ValueError(f'{mapping}: missing CAD or physical image')
        if len({p.stem.casefold() for p in real}) != len(real):
            raise ValueError(f'{mapping}: physical image stems must be unique per assembly')
        key = assembly_id.casefold()
        if key in assembly_ids:
            raise ValueError(f'{mapping}: duplicate assembly identifier {assembly_id}')
        assembly_ids.add(key)
        result.append(Assembly(assembly_id, cad, mask, mapping, tuple(real), specs, tuple(warnings)))
    return result
