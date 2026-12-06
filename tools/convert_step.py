"""Convert UFACTORY's xArm 5 STEP model into one mesh per link for the panel.

    python tools/convert_step.py "xArm5(XF1300).STEP" --gripper-dir bio_gripper/

Needs the ``convert`` extra (``cadquery-ocp``, ``trimesh``). Run once; the
output in ``xarm5/web/models`` is what the control panel loads.

The STEP file is a SolidWorks assembly of six parts (``J1`` ... ``J5`` and
``Tool head``) drawn at the arm's zero pose, Y-up, somewhere off the origin.
The panel needs each part expressed in the frame of the link it belongs to,
so that posing the arm is just rotating each link frame about its Z axis.
This script finds the robot's base frame from the model's own joint
cylinders, moves every part into its link frame using the same joint
origins as ``xarm5.kinematics``, and refuses to write anything if a joint
axis in the CAD does not line up with the kinematics.

``--gripper-dir`` takes UFACTORY's BIO gripper meshes from
``xarm_ros/xarm_description/meshes/gripper/bio`` (``link_base.stl``,
``left_finger.stl``, ``right_finger.stl``). The finger geometry below is
from ``bio_gripper.urdf.xacro`` in the same repository.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepGProp import BRepGProp, BRepGProp_Face
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.collections import Sequence_TDF_Label
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.gp import gp_Pnt, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from xarm5 import kinematics as kin  # noqa: E402

#: STEP part name -> link it belongs to (the CAD names parts after the joint
#: they carry, so "J1" is the base and "Tool head" is the last link).
PARTS = {"J1": "base", "J2": "link1", "J3": "link2", "J4": "link3", "J5": "link4",
         "Tool head": "link5"}
LINKS = ["base", "link1", "link2", "link3", "link4", "link5"]

AXIS_TOL_MM = 1.0      # the CAD and the published kinematics differ by ~0.6 mm
AXIS_TOL_DEG = 0.5

# BIO gripper, from UFACTORY's bio_gripper.urdf.xacro (metres, flange frame).
GRIPPER = {
    "attach": {"xyz": [0.0, 0.0, 0.0], "rpy": [0.0, 0.0, 0.0]},
    "finger_origin": [0.059, 0.0, 0.027],
    "finger_axis": [0.0, 1.0, 0.0],
    "travel": 0.04,           # each finger moves this far outward when open
    "tcp": [0.1595, 0.0, 0.0595],
}
GRIPPER_FILES = {"base": "link_base.stl", "left": "left_finger.stl", "right": "right_finger.stl"}


# --------------------------------------------------------------------- STEP

def read_parts(path: Path) -> dict[str, object]:
    """Named top-level parts of the assembly, each placed as in the assembly."""
    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise SystemExit(f"could not read {path}")
    reader.Transfer(doc)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    free = Sequence_TDF_Label()
    tool.GetFreeShapes(free)
    components = Sequence_TDF_Label()
    XCAFDoc_ShapeTool.GetComponents_s(free.Value(1), components, False)
    parts = {}
    for i in range(1, components.Length() + 1):
        label = components.Value(i)
        product = TDF_Label()
        XCAFDoc_ShapeTool.GetReferredShape_s(label, product)
        name = TDataStd_Name()
        if product.FindAttribute(TDataStd_Name.GetID_s(), name):
            parts[name.Get().ToExtString()] = XCAFDoc_ShapeTool.GetShape_s(label)
    missing = set(PARTS) - set(parts)
    if missing:
        raise SystemExit(f"STEP file lacks expected parts: {sorted(missing)} (found {sorted(parts)})")
    return parts


def faces_of(shape):
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        yield TopoDS.Face(explorer.Current())
        explorer.Next()


def tessellate(shape, deflection_mm: float, angle_rad: float):
    """Triangles with exact surface normals: smooth within a face, crisp between."""
    BRepMesh_IncrementalMesh(shape, deflection_mm, False, angle_rad, True)
    vertices, normals, triangles = [], [], []
    for face in faces_of(shape):
        location = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, location)
        if tri is None:
            continue
        trsf = location.Transformation()
        flipped = face.Orientation() == TopAbs_REVERSED
        surface = BRepGProp_Face(face)
        offset = len(vertices)
        count = tri.NbNodes()
        face_points = []
        for n in range(1, count + 1):
            p = tri.Node(n).Transformed(trsf)
            face_points.append((p.X(), p.Y(), p.Z()))
        face_normals = [None] * count
        if tri.HasUVNodes():
            for n in range(1, count + 1):
                uv = tri.UVNode(n)
                pnt, vec = gp_Pnt(), gp_Vec()
                surface.Normal(uv.X(), uv.Y(), pnt, vec)
                if vec.Magnitude() > 1e-9:
                    vec.Normalize()
                    face_normals[n - 1] = (vec.X(), vec.Y(), vec.Z())
        face_triangles = []
        for t in range(1, tri.NbTriangles() + 1):
            a, b, c = tri.Triangle(t).Get()
            if flipped:
                b, c = c, b
            face_triangles.append((a - 1, b - 1, c - 1))
        if any(n is None for n in face_normals):
            # Singular points (a cone's tip): fall back to the triangle normals.
            pts = np.array(face_points)
            accum = np.zeros_like(pts)
            for a, b, c in face_triangles:
                accum[[a, b, c]] += np.cross(pts[b] - pts[a], pts[c] - pts[a])
            for n in range(count):
                if face_normals[n] is None:
                    length = np.linalg.norm(accum[n])
                    face_normals[n] = tuple(accum[n] / length) if length > 0 else (0.0, 0.0, 1.0)
        vertices.extend(face_points)
        normals.extend(face_normals)
        triangles.extend((a + offset, b + offset, c + offset) for a, b, c in face_triangles)
    return np.array(vertices, float), np.array(normals, float), np.array(triangles, np.int64)


def cylinders_of(shape, min_radius: float = 15.0):
    """(area, radius, point on axis, unit direction) for each cylindrical face."""
    found = []
    for face in faces_of(shape):
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() != GeomAbs_Cylinder:
            continue
        cylinder = surface.Cylinder()
        if cylinder.Radius() < min_radius:
            continue
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        axis = cylinder.Axis()
        p, d = axis.Location(), axis.Direction()
        found.append((props.Mass(), cylinder.Radius(),
                      np.array([p.X(), p.Y(), p.Z()]), np.array([d.X(), d.Y(), d.Z()])))
    found.sort(key=lambda c: -c[0])
    return found


# ---------------------------------------------------------------- base frame

def find_base_frame(parts, meshes):
    """Rotation (columns = base X, Y, Z in STEP axes) and origin (STEP mm)."""
    # Base Z: the axis of the base's biggest cylinder, pointing towards link 1.
    _area, _r, axis_point, z = cylinders_of(parts["J1"])[0]
    z = z / np.linalg.norm(z)
    if np.dot(meshes["J2"][0].mean(axis=0) - axis_point, z) < 0:
        z = -z
    # Origin: where that axis meets the bottom of the base.
    bottom = np.min((meshes["J1"][0] - axis_point) @ z)
    origin = axis_point + z * bottom

    def horizontal_axis(part, height_mm):
        """The big cylinder in ``part`` that is level and ``height_mm`` above the floor."""
        for _a, _r, point, direction in cylinders_of(parts[part]):
            if abs(np.dot(direction, z)) < 0.01 and abs(np.dot(point - origin, z) - height_mm) < 2.0:
                return point, direction / np.linalg.norm(direction)
        raise SystemExit(f"no joint cylinder found in {part} at height {height_mm} mm")

    frames = kin.link_transforms([0.0] * kin.NUM_JOINTS)
    shoulder_h = frames[2][2, 3] * 1000.0
    elbow_h = frames[3][2, 3] * 1000.0
    shoulder, y = horizontal_axis("J2", shoulder_h)
    elbow, _ = horizontal_axis("J3", elbow_h)
    # Base X: the horizontal direction in which the elbow is offset from the shoulder.
    reach = elbow - shoulder
    reach = reach - z * np.dot(reach, z) - y * np.dot(reach, y)
    x = reach / np.linalg.norm(reach)
    if frames[3][0, 3] < 0:
        x = -x
    y = np.cross(z, x)
    return np.column_stack([x, y, z]), origin


def to_link_frame(points_mm, normals, rotation, origin, link_frame):
    """STEP millimetres -> metres in the given link's frame."""
    base_pts = (points_mm - origin) @ rotation / 1000.0
    base_nrm = normals @ rotation
    inv = np.linalg.inv(link_frame)
    return base_pts @ inv[:3, :3].T + inv[:3, 3], base_nrm @ inv[:3, :3].T


def check_joint_axes(parts, rotation, origin):
    """Every joint axis in the kinematics must coincide with a cylinder in the CAD.

    The CAD is one rigid assembly, so if all five joint axes sit where the
    kinematics puts them at the zero pose, every part is where its link frame
    expects it. A joint's cylinder is modelled in only one of the two parts it
    connects, so one match per joint is enough.
    """
    frames = kin.link_transforms([0.0] * kin.NUM_JOINTS)
    names = list(PARTS)
    failed = []
    print(f"\n{'joint':<6}{'part':<11}{'radius':>8}{'offset mm':>11}{'tilt deg':>10}")
    for joint in range(1, kin.NUM_JOINTS + 1):
        axis_origin = frames[joint][:3, 3] * 1000.0
        axis_dir = frames[joint][:3, 2]
        matched = False
        for part in (names[joint - 1], names[joint]):
            best = None
            for _area, radius, point, direction in cylinders_of(parts[part]):
                p = (point - origin) @ rotation
                d = direction @ rotation
                tilt = math.degrees(math.acos(min(1.0, abs(float(np.dot(d, axis_dir))))))
                delta = p - axis_origin
                offset = float(np.linalg.norm(delta - axis_dir * np.dot(delta, axis_dir)))
                if tilt <= AXIS_TOL_DEG and (best is None or offset < best[1]):
                    best = (radius, offset, tilt)
            good = best is not None and best[1] <= AXIS_TOL_MM
            matched = matched or good
            if good:
                print(f"J{joint:<5}{part:<11}{best[0]:8.1f}{best[1]:11.3f}{best[2]:10.3f}  ok")
            else:
                print(f"J{joint:<5}{part:<11}{'(no cylinder on this axis)':>29}")
        if not matched:
            failed.append(f"J{joint}")
    if failed:
        raise SystemExit(f"CAD joint axes do not match the kinematics for {failed}; nothing written.")


# ------------------------------------------------------------------- output

def write_glb(path: Path, vertices, normals, triangles) -> int:
    mesh = trimesh.Trimesh(vertices=vertices, faces=triangles, vertex_normals=normals,
                           process=False)
    path.write_bytes(mesh.export(file_type="glb", include_normals=True))
    return len(triangles)


def smooth_normals(vertices, faces, crease_rad: float):
    """Shading normals for a plain triangle soup: smooth below the crease angle."""
    cross = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                     vertices[faces[:, 2]] - vertices[faces[:, 0]])
    lengths = np.linalg.norm(cross, axis=1, keepdims=True)
    unit = cross / np.where(lengths > 0, lengths, 1.0)
    around: dict[int, list[int]] = {}
    for index, face in enumerate(faces):
        for vertex in face:
            around.setdefault(int(vertex), []).append(index)
    limit = math.cos(crease_rad)
    out_v, out_n, out_f, seen = [], [], [], {}
    for index, face in enumerate(faces):
        corner_ids = []
        for vertex in face:
            group = [g for g in around[int(vertex)] if float(unit[g] @ unit[index]) >= limit]
            normal = cross[group].sum(axis=0)       # area-weighted
            normal = normal / (np.linalg.norm(normal) or 1.0)
            key = (int(vertex), tuple(np.round(normal, 3)))
            if key not in seen:
                seen[key] = len(out_v)
                out_v.append(vertices[vertex])
                out_n.append(normal)
            corner_ids.append(seen[key])
        out_f.append(corner_ids)
    return np.array(out_v), np.array(out_n), np.array(out_f, np.int64)


def convert_gripper(source: Path, out: Path) -> dict:
    """UFACTORY's BIO gripper STLs -> GLB with shading normals."""
    info = dict(GRIPPER)
    for key, filename in GRIPPER_FILES.items():
        mesh = trimesh.load_mesh(source / filename, file_type="stl")
        mesh.merge_vertices()
        extent = float(np.max(mesh.extents))
        if not 0.02 < extent < 0.4:
            raise SystemExit(f"{filename}: unexpected size {extent:.3f} (expected metres)")
        vertices, normals, triangles = smooth_normals(
            np.asarray(mesh.vertices), np.asarray(mesh.faces), math.radians(35))
        name = f"gripper_{key}.glb"
        count = write_glb(out / name, vertices, normals, triangles)
        info[key] = name
        lo, hi = np.round(vertices.min(axis=0) * 1000, 1), np.round(vertices.max(axis=0) * 1000, 1)
        print(f"{name:<20}{count:>8} triangles  frame bbox {lo} .. {hi} mm")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", type=Path, help="xArm5(XF1300).STEP")
    parser.add_argument("--gripper-dir", type=Path, help="folder with the BIO gripper STLs")
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parent.parent / "xarm5" / "web" / "models")
    parser.add_argument("--deflection", type=float, default=0.1, help="chord error in mm")
    parser.add_argument("--angle", type=float, default=0.3, help="angular step in radians")
    args = parser.parse_args()

    parts = read_parts(args.step)
    meshes = {name: tessellate(parts[name], args.deflection, args.angle) for name in PARTS}
    rotation, origin = find_base_frame(parts, meshes)
    print("base origin in the STEP file (mm):", np.round(origin, 3))
    print("base axes in the STEP file (columns X Y Z):\n", np.round(rotation, 4))
    check_joint_axes(parts, rotation, origin)

    args.out.mkdir(parents=True, exist_ok=True)
    frames = kin.link_transforms([0.0] * kin.NUM_JOINTS)
    manifest = {"units": "m", "source": args.step.name, "links": [], "triangles": {}}
    print()
    for name, link in PARTS.items():
        vertices, normals, triangles = meshes[name]
        v, n = to_link_frame(vertices, normals, rotation, origin, frames[LINKS.index(link)])
        count = write_glb(args.out / f"{link}.glb", v, n, triangles)
        manifest["links"].append(f"{link}.glb")
        manifest["triangles"][link] = count
        lo, hi = np.round(v.min(axis=0) * 1000, 1), np.round(v.max(axis=0) * 1000, 1)
        print(f"{link + '.glb':<20}{count:>8} triangles  frame bbox {lo} .. {hi} mm")
    if args.gripper_dir:
        manifest["gripper"] = convert_gripper(args.gripper_dir, args.out)
    (args.out / "models.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
