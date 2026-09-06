"""write portable Slicer scenes without starting Slicer or an X server."""

import csv
import gzip
import json
import shutil
import xml.etree.ElementTree as ET
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

import nibabel as nib
import numpy as np

_TEMPLATES = json.loads(
    Path(__file__).with_name("slicer_node_templates.json").read_text()
)


def _numbers(values):
    return " ".join(str(float(value)) for value in np.asarray(values).ravel())


def _archive(directory, output):
    # nifti, nrrd and nested bundles are already compressed.
    with ZipFile(output, "w", compression=ZIP_STORED) as archive:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(directory.parent))


class _Scene:
    def __init__(self, directory, version):
        self.directory = directory
        self.data = directory / "Data"
        self.data.mkdir(parents=True)
        self.root = ET.Element("MRML", version=f"Slicer {version}")
        self.count = 0

    def node(self, tag, name, **attributes):
        template = deepcopy(_TEMPLATES[tag])
        self.count += 1
        template.update(id=f"DeepMI{self.count}", name=name)
        for key in ("references", "attributes", "singletonTag", "indexValues"):
            template.pop(key, None)
        for key in list(template):
            if key.startswith("SynchronizationPropertiesMap"):
                del template[key]
        template.update({key: str(value) for key, value in attributes.items()})
        return ET.SubElement(self.root, tag.split("_")[0], template)

    def storage(self, tag, filename):
        return self.node(tag, filename, fileName=f"Data/{filename}", references="")

    def save(self):
        ET.indent(self.root)
        ET.ElementTree(self.root).write(
            self.directory / f"{self.directory.name}.mrml",
            encoding="utf-8",
            xml_declaration=True,
        )


def _references(node, **references):
    node.set(
        "references",
        "".join(f"{key}:{value.get('id')};" for key, value in references.items()),
    )


def _geometry(path):
    image = nib.load(path)
    corners = nib.affines.apply_affine(
        image.affine, list(product(*[(-0.5, size - 0.5) for size in image.shape]))
    )
    return corners.min(axis=0), corners.max(axis=0)


def _volume(scene, source, name, color=None):
    filename = f"volume_{scene.count}.nii.gz"
    shutil.copyfile(source, scene.data / filename)
    storage = scene.storage("VolumeArchetypeStorage", filename)
    image = nib.load(source)
    spacing = np.linalg.norm(image.affine[:3, :3], axis=0)
    node = scene.node(
        "Volume",
        name,
        spacing=_numbers(spacing),
        origin=_numbers(image.affine[:3, 3]),
        ijkToRASDirections=_numbers(image.affine[:3, :3] / spacing),
    )
    _references(node, storage=storage)
    if color is not None:
        display = scene.node(
            "VolumeDisplay", f"{name} display", colorNodeID=color, visibility2D="true"
        )
        _references(node, storage=storage, display=display)
    return node


def _segmentation(scene, source, name, color, opacity, display=True):
    image = nib.load(source)
    labels = np.asanyarray(image.dataobj).astype("<i2")
    affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ image.affine
    vector = lambda values: "(" + ",".join(str(float(value)) for value in values) + ")"
    header = [
        "NRRD0004",
        "type: short",
        "dimension: 3",
        "space: left-posterior-superior",
        f"sizes: {' '.join(map(str, labels.shape))}",
        "space directions: "
        + " ".join(vector(affine[:3, index]) for index in range(3)),
        "kinds: domain domain domain",
        "endian: little",
        "encoding: gzip",
        f"space origin: {vector(affine[:3, 3])}",
        "Segmentation_ContainedRepresentationNames:=Binary labelmap|Closed surface|",
        "Segmentation_MasterRepresentation:=Binary labelmap",
        "Segmentation_ReferenceImageExtentOffset:=0 0 0",
    ]
    for index, label in enumerate(np.unique(labels[labels != 0])):
        coordinates = np.where(labels == label)
        extent = " ".join(f"{axis.min()} {axis.max()}" for axis in coordinates)
        for key, value in {
            "ID": f"label_{label}",
            "Name": str(label),
            "Color": _numbers(color),
            "LabelValue": str(label),
            "Layer": "0",
            "Extent": extent,
        }.items():
            header.append(f"Segment{index}_{key}:={value}")
    filename = f"segmentation_{scene.count}.seg.nrrd"
    with (scene.data / filename).open("wb") as stream:
        stream.write(("\n".join(header) + "\n\n").encode())
        with gzip.GzipFile(fileobj=stream, mode="wb", compresslevel=1) as compressed:
            compressed.write(labels.tobytes(order="F"))
    storage = scene.storage("SegmentationStorage", filename)
    node = scene.node("Segmentation", name)
    _references(node, storage=storage)
    if display:
        display_node = scene.node(
            "SegmentationDisplay",
            f"{name} display",
            Opacity3D=opacity,
            SegmentationDisplayProperties="",
        )
        _references(node, storage=storage, display=display_node)
    return node


def _markups(scene, name, points, color, interface, line=False, display=True, tre=None):
    payload = deepcopy(_TEMPLATES["line_json" if line else "fiducial_json"])
    markup = payload["markups"][0]
    prototype = deepcopy(markup["controlPoints"][0])
    markup["coordinateSystem"] = "RAS"
    markup["controlPoints"] = []
    markup["lastUsedControlPointNumber"] = len(points)
    for index, point in enumerate(points):
        control = deepcopy(prototype)
        label = "" if line else f"L{index + 1:02d}"
        if tre is not None:
            label += f" | {tre[index]:.2f} mm"
        control.update(
            id=str(index + 1),
            label=label,
            position=list(point),
            orientation=np.eye(3).ravel().tolist(),
        )
        markup["controlPoints"].append(control)
    settings = markup["display"]
    settings.update(
        color=color,
        selectedColor=color,
        textScale=interface["landmark_label_scale"],
        glyphType=interface["landmark_glyph_type"],
        glyphScale=interface["landmark_glyph_scale_mm"],
    )
    attributes = dict(
        color=_numbers(color),
        selectedColor=_numbers(color),
        textScale=interface["landmark_label_scale"],
        glyphScale=interface["landmark_glyph_scale_mm"],
        glyphType=interface["landmark_glyph_type"],
        occludedVisibility="true",
        occludedOpacity=interface["landmark_occluded_opacity"],
    )
    if line:
        overlay = interface["connector_overlay"]
        settings.update(glyphScale=0.0, textScale=0.0, opacity=overlay["opacity"])
        attributes.update(
            glyphScale=0,
            textScale=0,
            opacity=overlay["opacity"],
            occludedOpacity=overlay["occluded_opacity"],
            visibility2D="false",
            curveLineSizeMode="UseLineDiameter",
            lineDiameter=overlay["line_diameter_mm"],
        )
    filename = f"markups_{scene.count}.mrk.json"
    (scene.data / filename).write_text(json.dumps(payload))
    storage = scene.storage("MarkupsJsonStorage", filename)
    node = scene.node(
        "MarkupsLine" if line else "MarkupsFiducial",
        name,
        interactionHandleToWorldMatrix=_numbers(np.eye(4)),
    )
    _references(node, storage=storage)
    if display:
        display_node = scene.node(
            "MarkupsDisplay" if line else "MarkupsFiducialDisplay",
            f"{name} display",
            **attributes,
        )
        _references(node, storage=storage, display=display_node)
    return node


def _connectors(scene, name, landmarks, interface, display=True):
    points, faces, colors = [], [], []
    for fixed, moving, tre in zip(
        landmarks["fixed_ras_mm"], landmarks["moving_ras_mm"], landmarks["tre_mm"]
    ):
        start, end = np.asarray(fixed), np.asarray(moving)
        direction = end - start
        length = np.linalg.norm(direction)
        if length == 0:
            continue
        direction /= length
        axis = np.eye(3)[np.argmin(np.abs(direction))]
        u = np.cross(direction, axis)
        u /= np.linalg.norm(u)
        v = np.cross(direction, u)
        offset = len(points)
        ratio = np.clip(tre / interface["tre_color_range_mm"], 0.0, 1.0)
        color = [2 * ratio, 1.0, 0.1] if ratio <= 0.5 else [1.0, 2 * (1 - ratio), 0.1]
        for center in (start, end):
            for angle in np.arange(12) * (2 * np.pi / 12):
                points.append(
                    center
                    + interface["connector_radius_mm"]
                    * (np.cos(angle) * u + np.sin(angle) * v)
                )
                colors.append(color)
        for index in range(12):
            nxt = (index + 1) % 12
            faces.append(
                [offset + index, offset + nxt, offset + nxt + 12, offset + index + 12]
            )
        faces.extend(
            [
                list(range(offset + 11, offset - 1, -1)),
                list(range(offset + 12, offset + 24)),
            ]
        )
    filename = f"connectors_{scene.count}.vtk"
    with (scene.data / filename).open("w") as stream:
        stream.write(
            f"# vtk DataFile Version 3.0\nTRE connectors\nASCII\nDATASET POLYDATA\nPOINTS {len(points)} float\n"
        )
        for point in points:
            stream.write(_numbers(point) + "\n")
        stream.write(f"POLYGONS {len(faces)} {sum(len(face) + 1 for face in faces)}\n")
        for face in faces:
            stream.write(f"{len(face)} {' '.join(map(str, face))}\n")
        stream.write(f"POINT_DATA {len(points)}\nCOLOR_SCALARS TRE_color 3\n")
        for color in colors:
            stream.write(_numbers(color) + "\n")
    storage = scene.storage("ModelStorage", filename)
    storage.set("coordinateSystem", "RAS")
    node = scene.node("Model", name)
    _references(node, storage=storage)
    if display:
        display_node = scene.node(
            "ModelDisplay", f"{name} display", activeScalarName="TRE_color"
        )
        _references(node, storage=storage, display=display_node)
    return node


def _sequence(scene, name, states, create, version):
    filename = f"sequence_{scene.count}.seq.mrb"
    with TemporaryDirectory(dir=scene.directory.parent) as temporary:
        nested = _Scene(Path(temporary) / "sequence", version)
        nodes = [create(nested, state, False) for state in states]
        index_values = ";".join(
            f"{node.get('id')}:{state['name']}" for node, state in zip(nodes, states)
        )
        nested.node(
            "Sequence",
            "Sequence",
            id="vtkMRMLSequenceNodeSequenceIndex",
            singletonTag="SequenceIndex",
            indexValues=index_values,
        )
        nested.save()
        _archive(nested.directory, scene.data / filename)
    storage = scene.storage("SequenceStorage", filename)
    node_class = {
        "Volume": "vtkMRMLScalarVolumeNode",
        "Segmentation": "vtkMRMLSegmentationNode",
        "MarkupsFiducial": "vtkMRMLMarkupsFiducialNode",
        "MarkupsLine": "vtkMRMLMarkupsLineNode",
        "Model": "vtkMRMLModelNode",
    }[nodes[0].tag]
    sequence = scene.node(
        "Sequence",
        name,
        indexValues=index_values,
        attributes=f"DataNodeClassName:{node_class}",
    )
    _references(sequence, storage=storage)
    proxy = create(scene, states[-1], True)
    proxy.set("name", f"{name.replace(' by registration stage', '')} | selected stage")
    return sequence, proxy


def _table(scene, name, headers, rows):
    filename = f"table_{scene.count}.tsv"
    with (scene.data / filename).open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)
    schema = filename.replace(".tsv", ".schema.tsv")
    with (scene.data / schema).open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["columnName", "type", "componentNames"])
        writer.writerows(
            (name, "string" if index == 0 else "double", "")
            for index, name in enumerate(headers)
        )
    storage = scene.storage("TableStorage", filename)
    storage.set("fileListMember0", f"Data/{schema}")
    node = scene.node("Table", name)
    _references(node, storage=storage)
    return node


def _rendering(scene, node, source, kind, interface):
    settings = interface["volume_rendering"]
    preset = settings[f"{kind}_preset"]
    assert (
        preset == {"fixed": "MR-T2-Brain", "moving": "US-Fetal"}[kind]
    ), f"unserialized volume rendering preset: {preset}"
    payload = deepcopy(_TEMPLATES[f"{kind}_volume_property"])
    image = nib.load(source)
    array = np.asanyarray(image.dataobj)
    low, high = float(array.min()), float(array.max())
    properties = payload["volumeProperties"][0]
    component = properties["components"][0]
    old_low = component["rgbTransferFunction"]["points"][0]["x"]
    old_high = component["rgbTransferFunction"]["points"][-1]["x"]
    for key in ("rgbTransferFunction", "scalarOpacity", "gradientOpacity"):
        for point in component[key]["points"]:
            point["x"] = low + (point["x"] - old_low) / (old_high - old_low) * (
                high - low
            )
    # the reference scene uses opacity_scale=2; the unsaturated ramp is 0 -> 1.
    component["scalarOpacity"]["points"][2]["y"] = min(settings["opacity_scale"], 1.0)
    filename = f"rendering_{scene.count}.vp.json"
    (scene.data / filename).write_text(json.dumps(payload))
    storage = scene.storage("VolumePropertyJsonStorage", filename)
    prop = scene.node("VolumeProperty", preset)
    _references(prop, storage=storage)
    display = scene.node(
        "GPURayCastVolumeRendering",
        f"{node.get('name')} | 3D rendering",
        visibility=str(settings[f"{kind}_visible"]).lower(),
    )
    _references(display, volumeProperty=prop)
    references = node.get("references").split(";")
    node.set(
        "references",
        ";".join(
            (
                f"{reference} {display.get('id')}"
                if reference.startswith("display:")
                else reference
            )
            for reference in references
        ),
    )


def _layout(scene, fixed, moving, table, source, interface):
    minimum, maximum = _geometry(source)
    center = (minimum + maximum) / 2
    size = maximum - minimum
    for tag in ("Crosshair", "Interaction", "View", "Layout", "TableView", "Camera"):
        attrs = deepcopy(_TEMPLATES[tag])
        if tag == "Camera":
            distance = (
                np.linalg.norm(size)
                / (2 * np.sin(np.pi / 12))
                / interface["camera_dolly"]
            )
            attrs.update(
                position=_numbers(center + [0, distance, 0]),
                focalPoint=_numbers(center),
                parallelScale=str(np.linalg.norm(size) / 2),
            )
        if tag == "TableView":
            attrs["references"] = f"table:{table.get('id')};"
        ET.SubElement(scene.root, tag, attrs)
    for color in ("Red", "Green", "Yellow"):
        attrs = deepcopy(_TEMPLATES[f"Slice_{color}"])
        transform = np.fromstring(attrs["sliceToRAS"], sep=" ").reshape(4, 4)
        transform[:3, 3] = center
        attrs["sliceToRAS"] = _numbers(transform)
        field = np.fromstring(attrs["fieldOfView"], sep=" ")
        field[:2] *= max(size) / 7
        attrs["fieldOfView"] = _numbers(field)
        ET.SubElement(scene.root, "Slice", attrs)
        attrs = deepcopy(_TEMPLATES[f"SliceComposite_{color}"])
        attrs.update(
            references=f"backgroundVolume:{fixed.get('id')};foregroundVolume:{moving.get('id')};",
            foregroundOpacity=str(interface["foreground_opacity"]),
        )
        ET.SubElement(scene.root, "SliceComposite", attrs)
    selection = deepcopy(_TEMPLATES["Selection"])
    selection["references"] = f"ActiveTable:{table.get('id')};"
    ET.SubElement(scene.root, "Selection", selection)


def _hierarchy(scene, sample_id):
    hierarchy = ET.SubElement(
        scene.root,
        "SubjectHierarchy",
        id="vtkMRMLSubjectHierarchyNode1",
        name="SubjectHierarchy",
        attributes="SubjectHierarchyVersion:2",
    )
    root = ET.SubElement(
        hierarchy,
        "SubjectHierarchyItem",
        id="1",
        name="Scene",
        parent="0",
        type="",
        expanded="true",
        attributes="Level^Scene|",
    )
    review = ET.SubElement(
        root,
        "SubjectHierarchyItem",
        id="2",
        name=f"Registration review | {sample_id}",
        parent="1",
        type="Folder",
        expanded="true",
        attributes="Level^Folder|",
    )
    folders = {}
    for index, name in enumerate(
        ("Images", "Segmentations", "Landmarks and TRE connectors", "Review controls"),
        start=3,
    ):
        folders[name] = ET.SubElement(
            review,
            "SubjectHierarchyItem",
            id=str(index),
            name=name,
            parent="2",
            type="Folder",
            expanded="true",
            attributes="Level^Folder|",
        )
    for index, node in enumerate(scene.root, start=10):
        tag = node.tag
        if tag not in (
            "Volume",
            "Segmentation",
            "MarkupsFiducial",
            "MarkupsLine",
            "Model",
            "Table",
            "Text",
            "SequenceBrowser",
            "Sequence",
        ):
            continue
        name = node.get("name")
        if tag == "Volume" or name.startswith("Moving image by"):
            folder, plugin = "Images", "Volumes"
        elif tag == "Segmentation" or name.startswith("Moving segmentation by"):
            folder, plugin = "Segmentations", "Segmentations"
        elif tag in ("MarkupsFiducial", "MarkupsLine", "Model", "Sequence"):
            folder, plugin = "Landmarks and TRE connectors", (
                "Markups" if tag.startswith("Markups") else "Models"
            )
        else:
            folder, plugin = "Review controls", "Tables" if tag == "Table" else ""
        if tag == "Sequence":
            plugin = "Sequences"
        parent = folders[folder]
        ET.SubElement(
            parent,
            "SubjectHierarchyItem",
            id=str(index),
            dataNode=node.get("id"),
            parent=parent.get("id"),
            type=plugin,
            expanded="false",
            attributes="",
        )


def write_slicer_bundle(manifest_path, output_path):
    """serialize the stage browser and review assets into a self-contained mrb."""
    manifest_path, output_path = Path(manifest_path), Path(output_path)
    manifest = json.loads(manifest_path.read_text())
    assert manifest["schema_version"] == 1
    source = manifest_path.parent
    states, interface = manifest["states"], manifest["interface"]
    version = manifest["required_slicer_version"]
    assert version == "5.12.3", f"unsupported MRML serialization version: {version}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix="slicer_bundle_", dir=output_path.parent
    ) as temporary:
        scene = _Scene(Path(temporary) / "registration", version)
        fixed = _volume(
            scene,
            source / manifest["fixed_volume"],
            "Fixed image",
            "vtkMRMLColorTableNodeGrey",
        )
        pairs = [
            _sequence(
                scene,
                "Moving image by registration stage",
                states,
                lambda target, state, display: _volume(
                    target,
                    source / state["moving_volume"],
                    state["name"],
                    (
                        f"vtkMRMLColorTableNode{interface['moving_slice_color_node']}"
                        if display
                        else None
                    ),
                ),
                version,
            )
        ]
        if "fixed_segmentation" in manifest:
            _segmentation(
                scene,
                source / manifest["fixed_segmentation"],
                "Fixed segmentation | cyan",
                [0.0, 0.9, 1.0],
                interface["segmentation_opacity_3d"],
            )
            pairs.append(
                _sequence(
                    scene,
                    "Moving segmentation by registration stage",
                    states,
                    lambda target, state, display: _segmentation(
                        target,
                        source / state["moving_segmentation"],
                        state["name"],
                        [1.0, 0.15, 0.85],
                        interface["segmentation_opacity_3d"],
                        display,
                    ),
                    version,
                )
            )
        if "landmarks" in states[0]:
            _markups(
                scene,
                "Fixed / GT landmarks | cyan",
                states[0]["landmarks"]["fixed_ras_mm"],
                [0.0, 0.9, 1.0],
                interface,
            )
            pairs.append(
                _sequence(
                    scene,
                    "Moving landmarks by registration stage",
                    states,
                    lambda target, state, display: _markups(
                        target,
                        state["name"],
                        state["landmarks"]["moving_ras_mm"],
                        [1.0, 0.15, 0.85],
                        interface,
                        display=display,
                        tre=state["landmarks"]["tre_mm"],
                    ),
                    version,
                )
            )
            pairs.append(
                _sequence(
                    scene,
                    "TRE connectors by registration stage",
                    states,
                    lambda target, state, display: _connectors(
                        target, state["name"], state["landmarks"], interface, display
                    ),
                    version,
                )
            )
            if interface["connector_overlay"]["enabled"]:
                for index in range(len(states[0]["landmarks"]["tre_mm"])):
                    pairs.append(
                        _sequence(
                            scene,
                            f"Visible connector L{index + 1:02d} by registration stage",
                            states,
                            lambda target, state, display: _markups(
                                target,
                                state["name"],
                                [
                                    state["landmarks"]["fixed_ras_mm"][index],
                                    state["landmarks"]["moving_ras_mm"][index],
                                ],
                                interface["connector_overlay"]["color"],
                                interface,
                                line=True,
                                display=display,
                            ),
                            version,
                        )
                    )
        browser = scene.node(
            "SequenceBrowser",
            "Registration stages",
            selectedItemNumber=len(states) - 1,
            virtualNodePostfixes=" ".join(str(index) for index in range(len(pairs))),
        )
        browser.set(
            "references",
            "".join(
                f"dataNodeRef{index}:{proxy.get('id')};sequenceNodeRef{index}:{sequence.get('id')};"
                for index, (sequence, proxy) in enumerate(pairs)
            ),
        )
        for index in range(len(pairs)):
            browser.set(
                f"SynchronizationPropertiesMap{index}",
                _TEMPLATES["SequenceBrowser"]["SynchronizationPropertiesMap0"],
            )
        rows = []
        for state in states:
            tre = (
                [state["landmarks"][key] for key in ("tre_mean_mm", "tre_median_mm")]
                if "landmarks" in state
                else [float("nan")] * 2
            )
            dice = (
                state["segmentation_metrics"]["dice_mean"]
                if "segmentation_metrics" in state
                else float("nan")
            )
            rows.append([state["name"], *tre, dice])
        table = _table(
            scene,
            "Registration summary",
            ["State", "Mean TRE (mm)", "Median TRE (mm)", "Mean Dice"],
            rows,
        )
        if "landmarks" in states[0]:
            table = _table(
                scene,
                "Per-landmark TRE",
                ["Landmark", *[f"{state['name']} TRE (mm)" for state in states]],
                [
                    [
                        f"L{index + 1:02d}",
                        *[state["landmarks"]["tre_mm"][index] for state in states],
                    ]
                    for index in range(len(states[0]["landmarks"]["tre_mm"]))
                ],
            )
        moving = pairs[0][1]
        if interface["volume_rendering"]["enabled"]:
            _rendering(
                scene, fixed, source / manifest["fixed_volume"], "fixed", interface
            )
            _rendering(
                scene, moving, source / states[-1]["moving_volume"], "moving", interface
            )
        _layout(
            scene, fixed, moving, table, source / manifest["fixed_volume"], interface
        )
        (scene.data / "manifest.json").write_text(json.dumps(manifest, indent=2))
        (scene.data / "readme.txt").write_text(
            "Use the Sequences toolbar and Registration stages browser to select the unregistered, optimizer-step, and final images. Fixed is cyan, moving is magenta. Tables contain all stage metrics.\n"
        )
        storage = scene.storage("TextStorage", "readme.txt")
        node = scene.node(
            "Text", f"Registration review | {manifest['sample_id']} | START HERE"
        )
        _references(node, storage=storage)
        _hierarchy(scene, manifest["sample_id"])
        scene.save()
        bundle = Path(temporary) / "review.mrb"
        _archive(scene.directory, bundle)
        bundle.replace(output_path)
