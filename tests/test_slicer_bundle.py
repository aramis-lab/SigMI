import gzip
import json
import xml.etree.ElementTree as ET
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import pytest

import eval.registration.slicer_export as exporter
from eval.registration.slicer_bundle import write_slicer_bundle
from eval.registration.slicer_export import export_slicer_project
from tests.test_registration_slicer_export import _slicer_cfg


@pytest.fixture
def bundle_manifest(tmp_path):
    """use asymmetric shapes and oblique physical geometry to expose axis flips."""
    affine = np.array(
        [
            [0.0, -2.0, 0.0, 11.0],
            [1.5, 0.0, 0.0, -8.0],
            [0.0, 0.0, 3.0, 4.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    array = np.arange(5 * 7 * 9, dtype=np.float32).reshape(5, 7, 9)
    labels = np.zeros(array.shape, dtype=np.int16)
    labels[1:4, 2:6, 3:8] = 7
    labels[0, 0, 0] = 2
    for name, data in [
        ("fixed", array),
        ("moving0", array),
        ("moving1", array + 3),
        ("labels", labels),
    ]:
        nib.save(nib.Nifti1Image(data, affine), tmp_path / f"{name}.nii.gz")
    cfg = _slicer_cfg()
    interface = vars(cfg).copy()
    interface["connector_overlay"] = vars(cfg.connector_overlay)
    interface["volume_rendering"] = vars(cfg.volume_rendering)
    states = []
    for index in range(2):
        states.append(
            dict(
                id=str(index),
                name=f"{index:02d} Stage",
                moving_volume=f"moving{index}.nii.gz",
                moving_segmentation="labels.nii.gz",
                segmentation_metrics={"dice_mean": 0.5 + index * 0.25},
                landmarks=dict(
                    fixed_ras_mm=[[11.0, -8.0, 4.0]],
                    moving_ras_mm=[[12.0 + index, -8.0, 4.0]],
                    tre_mm=[1.0 + index],
                    tre_mean_mm=1.0 + index,
                    tre_median_mm=1.0 + index,
                ),
            )
        )
    manifest = dict(
        schema_version=1,
        sample_id="asymmetric",
        required_slicer_version="5.12.3",
        fixed_volume="fixed.nii.gz",
        fixed_segmentation="labels.nii.gz",
        interface=interface,
        states=states,
    )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def _scene(archive):
    path = next(name for name in archive.namelist() if name.endswith(".mrml"))
    return ET.fromstring(archive.read(path)), Path(path).parent


def test_direct_bundle_preserves_geometry_and_synchronized_assets(
    bundle_manifest, tmp_path
):
    output = tmp_path / "review.mrb"
    write_slicer_bundle(bundle_manifest, output)
    with ZipFile(output) as bundle:
        assert bundle.testzip() is None
        scene, root = _scene(bundle)
        browser = scene.find("SequenceBrowser")
        assert browser.attrib["selectedItemNumber"] == "1"
        assert browser.attrib["virtualNodePostfixes"] == "0 1 2 3 4"
        sequences = scene.findall("Sequence")
        assert len(sequences) == 5
        for sequence in sequences:
            assert "00 Stage" in sequence.attrib["indexValues"]
            assert "01 Stage" in sequence.attrib["indexValues"]
        for storage in scene.findall("SequenceStorage"):
            with ZipFile(
                BytesIO(bundle.read(str(root / storage.attrib["fileName"])))
            ) as nested:
                nested_scene, nested_root = _scene(nested)
                assert (
                    nested_scene.find("Sequence").attrib["singletonTag"]
                    == "SequenceIndex"
                )
                assert (
                    len(nested_scene.find("Sequence").attrib["indexValues"].split(";"))
                    == 2
                )
                for volume in nested_scene.findall("VolumeArchetypeStorage"):
                    image = nib.Nifti1Image.from_bytes(
                        gzip.decompress(
                            nested.read(str(nested_root / volume.attrib["fileName"]))
                        )
                    )
                    np.testing.assert_allclose(
                        image.affine, nib.load(tmp_path / "fixed.nii.gz").affine
                    )
                    assert image.shape == (5, 7, 9)
                for markups in nested_scene.findall("MarkupsJsonStorage"):
                    markup = json.loads(
                        nested.read(str(nested_root / markups.attrib["fileName"]))
                    )["markups"][0]
                    assert markup["coordinateSystem"] == "RAS"
                    assert markup["controlPoints"][0]["position"][1:] == [-8.0, 4.0]
        for storage in scene.findall("SegmentationStorage"):
            header, data = bundle.read(str(root / storage.attrib["fileName"])).split(
                b"\n\n", 1
            )
            assert b"sizes: 5 7 9" in header
            assert b"Segment0_LabelValue:=2" in header
            assert b"Segment1_LabelValue:=7" in header
            assert b"space origin: (-11.0,8.0,4.0)" in header
            array = np.frombuffer(gzip.decompress(data), dtype="<i2").reshape(
                (5, 7, 9), order="F"
            )
            np.testing.assert_array_equal(
                array, np.asanyarray(nib.load(tmp_path / "labels.nii.gz").dataobj)
            )
        for storage in scene.findall("TableStorage"):
            assert str(root / storage.attrib["fileListMember0"]) in bundle.namelist()
        assert scene.find("SubjectHierarchy") is not None
        nodes = {node.attrib["id"]: node for node in scene}
        for volume in scene.findall("Volume"):
            display_reference = next(
                ref
                for ref in volume.attrib["references"].split(";")
                if ref.startswith("display:")
            )
            first_display = display_reference.split(":")[1].split()[0]
            assert nodes[first_display].tag == "VolumeDisplay"
        assert all(
            node.attrib["coordinateSystem"] == "RAS"
            for node in scene.findall("ModelStorage")
        )
    assert not list(tmp_path.glob("slicer_bundle_*"))


def test_direct_bundle_supports_images_without_annotations(bundle_manifest, tmp_path):
    manifest = json.loads(bundle_manifest.read_text())
    del manifest["fixed_segmentation"]
    manifest["interface"]["volume_rendering"]["enabled"] = False
    for state in manifest["states"]:
        for key in ["moving_segmentation", "segmentation_metrics", "landmarks"]:
            del state[key]
    bundle_manifest.write_text(json.dumps(manifest))
    output = tmp_path / "review.mrb"
    write_slicer_bundle(bundle_manifest, output)
    with ZipFile(output) as archive:
        scene, _ = _scene(archive)
        assert len(scene.findall("Sequence")) == 1
        assert len(scene.findall("Table")) == 1
        assert not scene.findall("Segmentation")
        assert not scene.findall("MarkupsFiducial")
        assert not scene.findall("GPURayCastVolumeRendering")


def test_export_uses_direct_writer_and_removes_staging(
    bundle_manifest, tmp_path, monkeypatch
):

    monkeypatch.setattr(exporter, "_write_manifest", lambda **kwargs: bundle_manifest)
    cfg = _slicer_cfg()
    cfg.enabled = True
    cfg.package_project = True
    cfg.keep_staging = False
    cfg.project_filename = "review.mrb"
    visualization = tmp_path / "viz"
    (visualization / "slicer_staging").mkdir(parents=True)
    export_slicer_project(
        visualization,
        {"sample_id": "asymmetric"},
        None,
        None,
        None,
        None,
        None,
        None,
        cfg,
    )
    assert (visualization / "review.mrb").is_file()
    assert not (visualization / "slicer_staging").exists()
