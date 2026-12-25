"""
Pure-Python Binary FBX 7.4 Exporter for Img-3D Studio.
Converts .glb/.gltf meshes (via trimesh) into compact, zlib-compressed
FBX 7.4 Binary files compatible with Blender, Unity, Unreal Engine, and Maya,
including smooth normals, UVs, materials, and embedded PNG albedo textures.
"""
from __future__ import annotations

import io
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

FBX_MAGIC = b"Kaydara FBX Binary  \x00\x1a\x00"
FBX_VERSION = 7400
FBX_FOOTER_MAGIC = bytes.fromhex("f85a8c6adef5d97eece90ce3758f290b")
FBX_FOOTER_ID = bytes.fromhex("fa bc ab 09 d0 c8 d4 66 b1 76 fb 83 1c f7 26 7e")


def _fbx_name(name: str, cls: str) -> bytes:
    """Encode FBX binary object name as '<name>\\x00\\x01<class>'."""
    return name.encode("utf-8") + b"\x00\x01" + cls.encode("utf-8")


def _encode_prop(ptype: str, val: Any) -> bytes:
    if ptype == "Y":
        return b"Y" + struct.pack("<h", int(val))
    if ptype == "C":
        return b"C" + struct.pack("<B", 1 if val else 0)
    if ptype == "I":
        return b"I" + struct.pack("<i", int(val))
    if ptype == "F":
        return b"F" + struct.pack("<f", float(val))
    if ptype == "D":
        return b"D" + struct.pack("<d", float(val))
    if ptype == "L":
        return b"L" + struct.pack("<q", int(val))
    if ptype == "S":
        raw = val if isinstance(val, bytes) else str(val).encode("utf-8")
        return b"S" + struct.pack("<I", len(raw)) + raw
    if ptype == "R":
        raw = bytes(val)
        return b"R" + struct.pack("<I", len(raw)) + raw
    if ptype in ("d", "f", "i", "l"):
        dtype_map = {"d": "<f8", "f": "<f4", "i": "<i4", "l": "<i8"}
        arr = np.ascontiguousarray(val, dtype=dtype_map[ptype])
        raw = arr.tobytes()
        if len(raw) >= 128:
            comp = zlib.compress(raw, level=1)
            return ptype.encode("ascii") + struct.pack("<III", arr.size, 1, len(comp)) + comp
        return ptype.encode("ascii") + struct.pack("<III", arr.size, 0, len(raw)) + raw
    raise ValueError(f"Unsupported FBX property type: {ptype}")


class _Node:
    __slots__ = ("name", "props", "children", "force_nested")

    def __init__(
        self,
        name: str,
        props: list[tuple[str, Any]] | None = None,
        children: list[_Node] | None = None,
        force_nested: bool = False,
    ) -> None:
        self.name = name
        self.props = props or []
        self.children = children or []
        self.force_nested = force_nested

    def write(self, buf: bytearray) -> None:
        name_b = self.name.encode("ascii")
        props_b = b"".join(_encode_prop(t, v) for t, v in self.props)

        header_pos = len(buf)
        # Placeholder for EndOffset, NumProperties, PropertyListLen, NameLen
        buf.extend(struct.pack("<IIIB", 0, len(self.props), len(props_b), len(name_b)))
        buf.extend(name_b)
        buf.extend(props_b)

        if self.children or self.force_nested:
            for ch in self.children:
                ch.write(buf)
            buf.extend(b"\x00" * 13)

        end_offset = len(buf)
        struct.pack_into("<I", buf, header_pos, end_offset)


def _p70(name: str, dtype: str, subtype: str, flags: str, *vals: tuple[str, Any]) -> _Node:
    return _Node("P", [("S", name), ("S", dtype), ("S", subtype), ("S", flags), *vals])


def convert_glb_to_fbx(glb_path: Path, out_fbx: Path) -> None:
    """Convert a .glb/.gltf file into a Binary FBX 7.4 file with normals, UVs, and embedded texture."""
    mesh = trimesh.load(str(glb_path), force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("Empty or invalid 3D mesh")

    stem = glb_path.stem
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)

    # Fast pure-NumPy area-weighted smooth vertex normals (avoids scipy dependency)
    tri = verts[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    v_normals = np.zeros_like(verts)
    np.add.at(v_normals, faces[:, 0], fn)
    np.add.at(v_normals, faces[:, 1], fn)
    np.add.at(v_normals, faces[:, 2], fn)
    nlen = np.linalg.norm(v_normals, axis=1, keepdims=True)
    v_normals = np.divide(v_normals, np.maximum(nlen, 1e-12))

    # PolygonVertexIndex: last vertex index of each triangle is bitwise-inverted (~idx)
    pvi = faces.copy()
    pvi[:, 2] = ~pvi[:, 2]
    pvi_flat = pvi.ravel()

    # Optional UVs & baseColorTexture
    uvs: np.ndarray | None = None
    tex_png_bytes: bytes | None = None
    try:
        vis = mesh.visual
        raw_uv = getattr(vis, "uv", None)
        if raw_uv is not None and len(raw_uv) == len(verts):
            uvs = np.asarray(raw_uv[:, :2], dtype=np.float64)
        mat = getattr(vis, "material", None)
        base_tex = getattr(mat, "baseColorTexture", None) if mat is not None else None
        if base_tex is not None:
            bio = io.BytesIO()
            base_tex.convert("RGB").save(bio, format="PNG", optimize=False)
            tex_png_bytes = bio.getvalue()
    except Exception:
        uvs = None
        tex_png_bytes = None

    # Unique 64-bit FBX object IDs
    GEOM_ID = 1000001
    MODEL_ID = 1000002
    MAT_ID = 1000003
    TEX_ID = 1000004
    VID_ID = 1000005

    # Geometry children
    geom_children: list[_Node] = [
        _Node("Vertices", [("d", verts.ravel())]),
        _Node("PolygonVertexIndex", [("i", pvi_flat)]),
        _Node("GeometryVersion", [("I", 124)]),
        _Node(
            "LayerElementNormal",
            [("I", 0)],
            [
                _Node("Version", [("I", 101)]),
                _Node("Name", [("S", "")]),
                _Node("MappingInformationType", [("S", "ByVertice")]),
                _Node("ReferenceInformationType", [("S", "Direct")]),
                _Node("Normals", [("d", v_normals.ravel())]),
            ],
        ),
        _Node(
            "LayerElementMaterial",
            [("I", 0)],
            [
                _Node("Version", [("I", 101)]),
                _Node("Name", [("S", "")]),
                _Node("MappingInformationType", [("S", "AllSame")]),
                _Node("ReferenceInformationType", [("S", "IndexToDirect")]),
                _Node("Materials", [("i", np.array([0], dtype=np.int32))]),
            ],
        ),
    ]

    layer_children: list[_Node] = [
        _Node("Version", [("I", 100)]),
        _Node(
            "LayerElement",
            [],
            [
                _Node("Type", [("S", "LayerElementNormal")]),
                _Node("TypedIndex", [("I", 0)]),
            ],
        ),
        _Node(
            "LayerElement",
            [],
            [
                _Node("Type", [("S", "LayerElementMaterial")]),
                _Node("TypedIndex", [("I", 0)]),
            ],
        ),
    ]

    if uvs is not None:
        geom_children.append(
            _Node(
                "LayerElementUV",
                [("I", 0)],
                [
                    _Node("Version", [("I", 101)]),
                    _Node("Name", [("S", "UVMap")]),
                    _Node("MappingInformationType", [("S", "ByPolygonVertex")]),
                    _Node("ReferenceInformationType", [("S", "IndexToDirect")]),
                    _Node("UV", [("d", uvs.ravel())]),
                    _Node("UVIndex", [("i", faces.ravel())]),
                ],
            )
        )
        layer_children.append(
            _Node(
                "LayerElement",
                [],
                [
                    _Node("Type", [("S", "LayerElementUV")]),
                    _Node("TypedIndex", [("I", 0)]),
                ],
            )
        )

    geom_children.append(_Node("Layer", [("I", 0)], layer_children))

    # Objects list
    objects_children: list[_Node] = [
        _Node(
            "Geometry",
            [("L", GEOM_ID), ("S", _fbx_name(stem, "Geometry")), ("S", "Mesh")],
            geom_children,
        ),
        _Node(
            "Model",
            [("L", MODEL_ID), ("S", _fbx_name(stem, "Model")), ("S", "Mesh")],
            [
                _Node("Version", [("I", 232)]),
                _Node(
                    "Properties70",
                    [],
                    [
                        _p70("ScalingMax", "Vector3D", "Vector", "", ("D", 0.0), ("D", 0.0), ("D", 0.0)),
                        _p70("DefaultAttributeIndex", "int", "Integer", "", ("I", 0)),
                        _p70("Lcl Translation", "Lcl Translation", "", "A", ("D", 0.0), ("D", 0.0), ("D", 0.0)),
                        _p70("Lcl Rotation", "Lcl Rotation", "", "A", ("D", 0.0), ("D", 0.0), ("D", 0.0)),
                        _p70("Lcl Scaling", "Lcl Scaling", "", "A", ("D", 1.0), ("D", 1.0), ("D", 1.0)),
                    ],
                ),
                _Node("Shading", [("C", True)]),
                _Node("Culling", [("S", "CullingOff")]),
            ],
        ),
        _Node(
            "Material",
            [("L", MAT_ID), ("S", _fbx_name(f"{stem}_mat", "Material")), ("S", "")],
            [
                _Node("Version", [("I", 102)]),
                _Node("ShadingModel", [("S", "Phong")]),
                _Node("MultiLayer", [("I", 0)]),
                _Node(
                    "Properties70",
                    [],
                    [
                        _p70("AmbientColor", "Color", "", "A", ("D", 0.05), ("D", 0.05), ("D", 0.05)),
                        _p70("DiffuseColor", "Color", "", "A", ("D", 0.8), ("D", 0.8), ("D", 0.8)),
                        _p70("SpecularColor", "Color", "", "A", ("D", 0.2), ("D", 0.2), ("D", 0.2)),
                        _p70("SpecularFactor", "Number", "", "A", ("D", 0.25)),
                        _p70("Shininess", "Number", "", "A", ("D", 16.0)),
                        _p70("EmissiveColor", "Color", "", "A", ("D", 0.0), ("D", 0.0), ("D", 0.0)),
                        _p70("TransparencyFactor", "Number", "", "A", ("D", 0.0)),
                    ],
                ),
            ],
        ),
    ]

    connections_children: list[_Node] = [
        _Node("C", [("S", "OO"), ("L", MODEL_ID), ("L", 0)]),
        _Node("C", [("S", "OO"), ("L", GEOM_ID), ("L", MODEL_ID)]),
        _Node("C", [("S", "OO"), ("L", MAT_ID), ("L", MODEL_ID)]),
    ]

    obj_defs: list[_Node] = [
        _Node("Version", [("I", 100)]),
        _Node("Count", [("I", 5 if tex_png_bytes else 3)]),
        _Node("ObjectType", [("S", "GlobalSettings")], [_Node("Count", [("I", 1)])]),
        _Node("ObjectType", [("S", "Geometry")], [_Node("Count", [("I", 1)])]),
        _Node("ObjectType", [("S", "Model")], [_Node("Count", [("I", 1)])]),
        _Node("ObjectType", [("S", "Material")], [_Node("Count", [("I", 1)])]),
    ]

    if tex_png_bytes is not None:
        tex_filename = f"{stem}_albedo.png"
        objects_children.append(
            _Node(
                "Video",
                [("L", VID_ID), ("S", _fbx_name(tex_filename, "Video")), ("S", "Clip")],
                [
                    _Node("Type", [("S", "Clip")]),
                    _Node("Properties70", [], [_p70("Path", "KString", "XRefUrl", "", ("S", tex_filename))]),
                    _Node("UseMipMap", [("I", 0)]),
                    _Node("Filename", [("S", tex_filename)]),
                    _Node("RelativeFilename", [("S", tex_filename)]),
                    _Node("Content", [("R", tex_png_bytes)]),
                ],
            )
        )
        objects_children.append(
            _Node(
                "Texture",
                [("L", TEX_ID), ("S", _fbx_name(f"{stem}_tex", "Texture")), ("S", "")],
                [
                    _Node("Type", [("S", "TextureVideoClip")]),
                    _Node("Version", [("I", 202)]),
                    _Node("TextureName", [("S", _fbx_name(f"{stem}_tex", "Texture"))]),
                    _Node(
                        "Properties70",
                        [],
                        [
                            _p70("UVSet", "KString", "", "", ("S", "UVMap")),
                            _p70("UseMaterial", "bool", "", "", ("I", 1)),
                        ],
                    ),
                    _Node("Media", [("S", _fbx_name(tex_filename, "Video"))]),
                    _Node("FileName", [("S", tex_filename)]),
                    _Node("RelativeFilename", [("S", tex_filename)]),
                    _Node("ModelUVTranslation", [("D", 0.0), ("D", 0.0)]),
                    _Node("ModelUVScaling", [("D", 1.0), ("D", 1.0)]),
                    _Node("Texture_Alpha_Source", [("S", "None")]),
                    _Node("Cropping", [("I", 0), ("I", 0), ("I", 0), ("I", 0)]),
                ],
            )
        )
        connections_children.append(_Node("C", [("S", "OP"), ("L", TEX_ID), ("L", MAT_ID), ("S", "DiffuseColor")]))
        connections_children.append(_Node("C", [("S", "OO"), ("L", VID_ID), ("L", TEX_ID)]))
        obj_defs.append(_Node("ObjectType", [("S", "Texture")], [_Node("Count", [("I", 1)])]))
        obj_defs.append(_Node("ObjectType", [("S", "Video")], [_Node("Count", [("I", 1)])]))

    top_nodes: list[_Node] = [
        _Node(
            "FBXHeaderExtension",
            [],
            [
                _Node("FBXHeaderVersion", [("I", 1003)]),
                _Node("FBXVersion", [("I", FBX_VERSION)]),
                _Node("EncryptionType", [("I", 0)]),
                _Node("Creator", [("S", "Img-3D Studio FBX Exporter")]),
            ],
        ),
        _Node(
            "GlobalSettings",
            [],
            [
                _Node("Version", [("I", 1000)]),
                _Node(
                    "Properties70",
                    [],
                    [
                        _p70("UpAxis", "int", "Integer", "", ("I", 1)),
                        _p70("UpAxisSign", "int", "Integer", "", ("I", 1)),
                        _p70("FrontAxis", "int", "Integer", "", ("I", 2)),
                        _p70("FrontAxisSign", "int", "Integer", "", ("I", 1)),
                        _p70("CoordAxis", "int", "Integer", "", ("I", 0)),
                        _p70("CoordAxisSign", "int", "Integer", "", ("I", 1)),
                        _p70("OriginalUpAxis", "int", "Integer", "", ("I", 1)),
                        _p70("OriginalUpAxisSign", "int", "Integer", "", ("I", 1)),
                        _p70("UnitScaleFactor", "double", "Number", "", ("D", 100.0)),
                        _p70("OriginalUnitScaleFactor", "double", "Number", "", ("D", 100.0)),
                    ],
                ),
            ],
        ),
        _Node("Definitions", [], obj_defs),
        _Node("Objects", [], objects_children, force_nested=True),
        _Node("Connections", [], connections_children, force_nested=True),
        _Node("Takes", [], [_Node("Current", [("S", "")])]),
    ]

    buf = bytearray()
    buf.extend(FBX_MAGIC)
    buf.extend(struct.pack("<I", FBX_VERSION))
    for node in top_nodes:
        node.write(buf)
    # Top-level null record
    buf.extend(b"\x00" * 13)

    # Standard FBX 7.4 binary footer
    buf.extend(FBX_FOOTER_ID)
    pad = ((len(buf) + 15) & ~15) - len(buf)
    if pad == 0:
        pad = 16
    buf.extend(b"\x00" * pad)
    buf.extend(struct.pack("<II", 0, FBX_VERSION))
    buf.extend(b"\x00" * 120)
    buf.extend(FBX_FOOTER_MAGIC)

    out_fbx.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_fbx.with_suffix(".fbx.part")
    tmp.write_bytes(buf)
    tmp.replace(out_fbx)
