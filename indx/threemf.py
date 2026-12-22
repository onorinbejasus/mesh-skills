"""Write a 3MF that PrusaSlicer opens with multi-material painting already applied.

PrusaSlicer stores painted triangles in a `slic3rpe:mmu_segmentation` attribute:
a hex-encoded, nibble-reversed bitstream (TriangleSelector::serialize). For an
unsplit triangle painted with extruder n that is:
    n = 1 -> "4", n = 2 -> "8", n >= 3 -> f"{n-3:X}C"
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from xml.sax.saxutils import escape as _xml_escape

import numpy as np


def _xattr(s: str) -> str:
    return _xml_escape(str(s), {'"': "&quot;", "'": "&apos;"})


def mmu_code(extruder: int) -> str:
    if extruder <= 0:
        return ""
    if extruder > 18:
        raise ValueError(f"PrusaSlicer mmu_segmentation supports extruders 1..18, got {extruder}")
    if extruder == 1:
        return "4"
    if extruder == 2:
        return "8"
    return f"{extruder - 3:X}C"


CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>"""

RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>"""


def write_painted_3mf(path: Path, vertices: np.ndarray, faces: np.ndarray, face_extruder: np.ndarray,
                      name: str = "model", base_extruder: int = 1,
                      bed_center: tuple[float, float] = (124.0, 102.5),
                      config: dict[str, str] | None = None,
                      face_codes: dict[int, str] | None = None,
                      place_rot_deg: float = 0.0,
                      layer_ranges: list[tuple[float, float, float]] | None = None) -> Path:
    """vertices in mm (Z-up, grounded, centered at origin); face_extruder: 1-based slot per face.

    `place_rot_deg` turns the object about Z in the build item's transform only (the mesh and its paint
    coordinates stay as they are) and re-centers the turned footprint on the bed.

    If `config` (a flat PrusaSlicer config) is given it is embedded as
    Metadata/Slic3r_PE.config, so opening the file loads printer + filaments.

    `layer_ranges` [(z_min, z_max, layer_height), ...] become PrusaSlicer height-range modifiers
    (shown under the object as "Layers"), e.g. finer layers on a figurine's head.
    """
    v_lines = "\n".join(f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in vertices)
    th = np.radians(place_rot_deg)
    c, s_ = float(np.cos(th)), float(np.sin(th))
    rxy = np.asarray(vertices)[:, :2] @ np.array([[c, s_], [-s_, c]])
    off = ((rxy.max(0) + rxy.min(0)) / 2) if place_rot_deg else np.zeros(2)
    item_tf = f"{c:.6f} {s_:.6f} 0 {-s_:.6f} {c:.6f} 0 0 0 1 {bed_center[0] - off[0]:.4f} {bed_center[1] - off[1]:.4f} 0"
    codes = {e: mmu_code(e) for e in np.unique(face_extruder)}
    # Faces matching the object's base extruder need no paint attribute.
    face_codes = face_codes or {}

    def attr(i: int, e: int) -> str:
        if i in face_codes:                      # hand paint kept verbatim (may be sub-triangle detail)
            return f' slic3rpe:mmu_segmentation="{face_codes[i]}"' if face_codes[i] else ""
        return f' slic3rpe:mmu_segmentation="{codes[e]}"' if e != base_extruder else ""

    t_lines = "\n".join(
        f'<triangle v1="{a}" v2="{b}" v3="{c}"' + attr(i, e) + "/>"
        for i, ((a, b, c), e) in enumerate(zip(faces.tolist(), face_extruder.tolist())))

    xname = _xattr(name)
    model = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:slic3rpe="http://schemas.slic3r.org/3mf/2017/06">
 <metadata name="slic3rpe:Version3mf">1</metadata>
 <metadata name="slic3rpe:MmPaintingVersion">1</metadata>
 <metadata name="Title">{_xml_escape(str(name))}</metadata>
 <metadata name="Application">PrusaSlicer-2.9.7</metadata>
 <resources>
  <object id="1" type="model">
   <mesh>
    <vertices>
{v_lines}
    </vertices>
    <triangles>
{t_lines}
    </triangles>
   </mesh>
  </object>
 </resources>
 <build>
  <item objectid="1" transform="{item_tf}" printable="1"/>
 </build>
</model>"""

    obj_config = f"""<?xml version="1.0" encoding="UTF-8"?>
<config>
 <object id="1" instances_count="1">
  <metadata type="object" key="name" value="{xname}"/>
  <metadata type="object" key="extruder" value="{base_extruder}"/>
  <volume firstid="0" lastid="{len(faces) - 1}">
   <metadata type="volume" key="name" value="{xname}"/>
   <metadata type="volume" key="volume_type" value="ModelPart"/>
   <metadata type="volume" key="extruder" value="0"/>
  </volume>
 </object>
</config>"""

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", RELS)
        z.writestr("3D/3dmodel.model", model)
        z.writestr("Metadata/Slic3r_PE_model.config", obj_config)
        if layer_ranges:
            z.writestr("Metadata/Prusa_Slicer_layer_config_ranges.xml", layer_ranges_xml(layer_ranges))
        if config:
            from indx.prusa_profiles import config_text
            z.writestr("Metadata/Slic3r_PE.config", config_text(config))
    return path


def layer_ranges_xml(ranges: list[tuple[float, float, float]], object_id: int = 1) -> str:
    rows = "".join(f'  <range min_z="{lo:.3f}" max_z="{hi:.3f}">\n'
                   f'   <option opt_key="extruder">0</option>\n'
                   f'   <option opt_key="layer_height">{h:g}</option>\n  </range>\n'
                   for lo, hi, h in sorted(ranges))
    return (f'<?xml version="1.0" encoding="utf-8"?>\n<objects>\n <object id="{object_id}">\n'
            f'{rows} </object>\n</objects>\n')


def read_project(path: Path) -> dict:
    """Geometry, per-triangle paint codes ('' = object default) and base extruder of a single-object
    project (this pipeline's 3MF, or the user's save of it)."""
    import re
    import xml.etree.ElementTree as ET
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        model = z.read("3D/3dmodel.model")
        config = z.read("Metadata/Slic3r_PE.config").decode() if "Metadata/Slic3r_PE.config" in names else ""
        model_cfg = z.read("Metadata/Slic3r_PE_model.config").decode() if "Metadata/Slic3r_PE_model.config" in names else ""
        from indx.userpaint import saved_base_extruder
        base = saved_base_extruder(z)
    # count meshes, not <object>s: PrusaSlicer 3.0 wraps the one mesh in component objects
    if model.count(b"<mesh>") != 1:
        raise ValueError(f"{path} holds {model.count(b'<mesh>')} meshes; cut works on a single-object job")
    vtx = re.findall(rb'<vertex x="([-\d.eE+]+)" y="([-\d.eE+]+)" z="([-\d.eE+]+)"\s*/>', model)
    tri = re.findall(rb'<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"([^/]*)/>', model)
    seg = re.compile(rb'mmu_segmentation="([0-9A-Fa-f]*)"')
    codes = []
    for *_, rest in tri:
        s = seg.search(rest)
        codes.append(s.group(1).decode() if s else "")
    verts = np.array(vtx, float)
    faces = np.array([t[:3] for t in tri], np.int64)
    codes_arr = np.array(codes, dtype=object)

    # Filter out NegativeVolume / ParameterModifier triangles when Slic3r_PE_model.config lists volumes.
    if model_cfg:
        try:
            root = ET.fromstring(model_cfg)
            obj = root.find("object")
            vols = obj.findall("volume") if obj is not None else []
            keep_ranges = []
            has_non_part = False
            for v in vols:
                vtype = next((m.get("value") for m in v.findall("metadata") if m.get("key") == "volume_type"), "ModelPart")
                if vtype == "ModelPart":
                    keep_ranges.append((int(v.get("firstid")), int(v.get("lastid"))))
                else:
                    has_non_part = True
            if has_non_part and keep_ranges:
                mask = np.zeros(len(faces), bool)
                for lo, hi in keep_ranges:
                    mask[lo:hi + 1] = True
                faces = faces[mask]
                codes_arr = codes_arr[mask]
                used, inv = np.unique(faces, return_inverse=True)
                verts = verts[used]
                faces = inv.reshape(-1, 3)
        except ET.ParseError:
            pass

    # Apply non-unit scaling from <item transform> and ground PrusaSlicer's z-centered saves to z >= 0.
    tf = None
    m_item = re.search(rb'<item [^>]*transform="([^"]+)"', model)
    if m_item:
        t = [float(x) for x in m_item.group(1).split()]
        if len(t) == 12:
            tf = np.array(t, float)
            M = tf[:9].reshape(3, 3)
            scales = np.linalg.norm(M, axis=1)
            if np.max(np.abs(scales - 1.0)) > 1e-4:
                verts = verts * scales[None, :]
    if len(verts) and verts[:, 2].min() < -0.5:
        verts = verts.copy()
        verts[:, 2] -= verts[:, 2].min()

    conf = {}
    for line in config.splitlines():
        if line.startswith("; ") and " = " in line:
            k, v = line[2:].split(" = ", 1)
            conf[k.strip()] = v
    return {"vertices": verts, "faces": faces, "codes": codes_arr, "base": base, "config": conf,
            "transform": tf}


def write_parts_3mf(path: Path, objects: list[dict], base_extruder: int, config: dict[str, str] | None = None,
                    title: str = "model") -> Path:
    """Several painted objects in one project. Each object: {name, vertices, faces, face_slot, face_codes
    (per-face str, '' = use face_slot), offset (x, y), negatives: [(name, vertices, faces)]}.
    Negative volumes (pin holes) stay editable in PrusaSlicer."""
    res, items, cfg_objs = [], [], []
    for oid, ob in enumerate(objects, start=1):
        V = [ob["vertices"]]
        Fs = [ob["faces"]]
        nv = len(ob["vertices"])
        ranges = [("part", ob["name"], 0, len(ob["faces"]) - 1)]
        start = len(ob["faces"])
        for nname, nV_, nF_ in ob.get("negatives", []):
            V.append(nV_)
            Fs.append(nF_ + nv)
            nv += len(nV_)
            ranges.append(("neg", nname, start, start + len(nF_) - 1))
            start += len(nF_)
        Vall = np.vstack(V)
        Fall = np.vstack(Fs)
        n_paint = len(ob["faces"])
        slot = ob["face_slot"]
        codes = ob.get("face_codes")
        obase = int(ob.get("base", base_extruder))
        v_lines = "\n".join(f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in Vall)

        def attr(i: int) -> str:
            if i >= n_paint:
                return ""
            if codes is not None and codes[i]:
                return f' slic3rpe:mmu_segmentation="{codes[i]}"'
            e = int(slot[i])
            return f' slic3rpe:mmu_segmentation="{mmu_code(e)}"' if e != obase else ""
        t_lines = "\n".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"{attr(i)}/>' for i, (a, b, c) in enumerate(Fall.tolist()))
        res.append(f'  <object id="{oid}" type="model">\n   <mesh>\n    <vertices>\n{v_lines}\n    </vertices>\n'
                   f'    <triangles>\n{t_lines}\n    </triangles>\n   </mesh>\n  </object>')
        ox, oy = ob.get("offset", (0.0, 0.0))
        items.append(f'  <item objectid="{oid}" transform="1 0 0 0 1 0 0 0 1 {ox:.3f} {oy:.3f} 0" printable="1"/>')
        vols = "".join(
            f'  <volume firstid="{a}" lastid="{b}">\n'
            f'   <metadata type="volume" key="name" value="{_xattr(nm)}"/>\n'
            f'   <metadata type="volume" key="volume_type" value="{"ModelPart" if kind == "part" else "NegativeVolume"}"/>\n'
            + (f'   <metadata type="volume" key="extruder" value="0"/>\n' if kind == "part" else "")
            + '  </volume>\n' for kind, nm, a, b in ranges)
        cfg_objs.append(f' <object id="{oid}" instances_count="1">\n'
                        f'  <metadata type="object" key="name" value="{_xattr(ob["name"])}"/>\n'
                        f'  <metadata type="object" key="extruder" value="{obase}"/>\n{vols} </object>')
    model = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:slic3rpe="http://schemas.slic3r.org/3mf/2017/06">
 <metadata name="slic3rpe:Version3mf">1</metadata>
 <metadata name="slic3rpe:MmPaintingVersion">1</metadata>
 <metadata name="Title">{_xml_escape(str(title))}</metadata>
 <metadata name="Application">PrusaSlicer-2.9.7</metadata>
 <resources>
{chr(10).join(res)}
 </resources>
 <build>
{chr(10).join(items)}
 </build>
</model>"""
    obj_config = '<?xml version="1.0" encoding="UTF-8"?>\n<config>\n' + "\n".join(cfg_objs) + "\n</config>"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", RELS)
        z.writestr("3D/3dmodel.model", model)
        z.writestr("Metadata/Slic3r_PE_model.config", obj_config)
        if config:
            from indx.prusa_profiles import config_text
            z.writestr("Metadata/Slic3r_PE.config", config_text(config))
    return path
