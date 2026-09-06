# local Slicer format-reference generator; evaluation uses slicer_bundle.py.
import json
import sys
from pathlib import Path

import slicer
import vtk


def _add_to_folder(node, folder_item_id):
    hierarchy = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(slicer.mrmlScene)
    item_id = hierarchy.GetItemByDataNode(node)
    hierarchy.SetItemParent(item_id, folder_item_id)


def _new_folder(name, parent_item_id):
    hierarchy = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(slicer.mrmlScene)
    return hierarchy.CreateFolderItem(parent_item_id, name)


def _load_volume(path, name):
    node = slicer.util.loadVolume(str(path))
    node.SetName(name)
    node.GetDisplayNode().AutoWindowLevelOn()
    return node


def _load_segmentation(path, name, reference_volume, color, opacity_3d):
    label_node = slicer.util.loadLabelVolume(str(path))
    segmentation_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", name)
    segmentation_node.CreateDefaultDisplayNodes()
    segmentation_node.SetReferenceImageGeometryParameterFromVolumeNode(reference_volume)
    slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(label_node, segmentation_node)
    slicer.mrmlScene.RemoveNode(label_node)
    segmentation_node.CreateClosedSurfaceRepresentation()
    display = segmentation_node.GetDisplayNode()
    display.SetOpacity3D(opacity_3d)
    display.SetOpacity2DFill(0.15)
    display.SetOpacity2DOutline(1.0)
    segmentation = segmentation_node.GetSegmentation()
    segment_ids = vtk.vtkStringArray()
    segmentation.GetSegmentIDs(segment_ids)
    for index in range(segment_ids.GetNumberOfValues()):
        segmentation.GetSegment(segment_ids.GetValue(index)).SetColor(*color)
    return segmentation_node


def _create_landmarks(
    name,
    points,
    color,
    glyph_type,
    glyph_scale_mm,
    label_scale,
    occluded_opacity,
    tre_values=None,
):
    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", name)
    node.CreateDefaultDisplayNodes()
    display = node.GetDisplayNode()
    display.SetSelectedColor(*color)
    display.SetColor(*color)
    display.SetGlyphTypeFromString(glyph_type)
    display.SetUseGlyphScale(True)
    display.SetGlyphScale(glyph_scale_mm)
    display.SetTextScale(label_scale)
    display.SetOccludedVisibility(True)
    display.SetOccludedOpacity(occluded_opacity)
    for index, point in enumerate(points, start=1):
        label = f"L{index:02d}"
        if tre_values is not None:
            label = f"{label} | {float(tre_values[index - 1]):.2f} mm"
        node.AddControlPoint(vtk.vtkVector3d(*point), label)
    return node


def _tre_color(tre_mm, color_range_mm):
    ratio = min(max(float(tre_mm) / color_range_mm, 0.0), 1.0)
    if ratio <= 0.5:
        return (2.0 * ratio, 1.0, 0.1)
    return (1.0, 2.0 * (1.0 - ratio), 0.1)


def _create_connectors(name, fixed_points, moving_points, tre_values, radius_mm, color_range_mm):
    append = vtk.vtkAppendPolyData()
    for fixed_point, moving_point, tre_mm in zip(fixed_points, moving_points, tre_values):
        line = vtk.vtkLineSource()
        line.SetPoint1(*fixed_point)
        line.SetPoint2(*moving_point)
        tube = vtk.vtkTubeFilter()
        tube.SetInputConnection(line.GetOutputPort())
        tube.SetRadius(radius_mm)
        tube.SetNumberOfSides(12)
        tube.CappingOn()
        tube.Update()
        polydata = vtk.vtkPolyData()
        polydata.DeepCopy(tube.GetOutput())
        color = _tre_color(tre_mm, color_range_mm)
        colors = vtk.vtkUnsignedCharArray()
        colors.SetName("TRE color")
        colors.SetNumberOfComponents(3)
        colors.SetNumberOfTuples(polydata.GetNumberOfPoints())
        for point_index in range(polydata.GetNumberOfPoints()):
            colors.SetTuple3(
                point_index,
                round(255.0 * color[0]),
                round(255.0 * color[1]),
                round(255.0 * color[2]),
            )
        polydata.GetPointData().SetScalars(colors)
        append.AddInputData(polydata)
    append.Update()
    model = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", name)
    model.SetAndObservePolyData(append.GetOutput())
    model.CreateDefaultDisplayNodes()
    display = model.GetDisplayNode()
    display.SetScalarVisibility(True)
    display.SetActiveScalarName("TRE color")
    display.SetScalarRangeFlag(slicer.vtkMRMLDisplayNode.UseDirectMapping)
    display.SetOpacity(0.95)
    return model


def _create_connector_overlay(name, fixed_point, moving_point):
    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", name)
    node.GetMeasurement("length").SetEnabled(False)
    node.AddControlPoint(vtk.vtkVector3d(*fixed_point), "")
    node.AddControlPoint(vtk.vtkVector3d(*moving_point), "")
    return node


def _create_sequence(name):
    sequence = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSequenceNode", name)
    sequence.SetIndexName("Registration stage")
    sequence.SetIndexUnit("")
    sequence.SetIndexType(slicer.vtkMRMLSequenceNode.TextIndex)
    return sequence


def _insert_sequence_item(sequence, node, index_value):
    sequence.SetDataNodeAtValue(node, index_value)
    slicer.mrmlScene.RemoveNode(node)


def _create_summary_table(manifest, folder_item_id):
    table_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTableNode", "Registration summary")
    state_column = vtk.vtkStringArray()
    state_column.SetName("State")
    mean_tre_column = vtk.vtkDoubleArray()
    mean_tre_column.SetName("Mean TRE (mm)")
    median_tre_column = vtk.vtkDoubleArray()
    median_tre_column.SetName("Median TRE (mm)")
    dice_column = vtk.vtkDoubleArray()
    dice_column.SetName("Mean Dice")
    for state in manifest["states"]:
        state_column.InsertNextValue(state["name"])
        mean_tre_column.InsertNextValue(float(state["landmarks"]["tre_mean_mm"]) if "landmarks" in state else float("nan"))
        median_tre_column.InsertNextValue(float(state["landmarks"]["tre_median_mm"]) if "landmarks" in state else float("nan"))
        dice_column.InsertNextValue(float(state["segmentation_metrics"]["dice_mean"]) if "segmentation_metrics" in state else float("nan"))
    table_node.AddColumn(state_column)
    table_node.AddColumn(mean_tre_column)
    table_node.AddColumn(median_tre_column)
    table_node.AddColumn(dice_column)
    _add_to_folder(table_node, folder_item_id)
    return table_node


def _create_landmark_table(manifest, folder_item_id):
    landmark_states = [state for state in manifest["states"] if "landmarks" in state]
    if len(landmark_states) == 0:
        return None
    table_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTableNode", "Per-landmark TRE")
    landmark_count = len(landmark_states[0]["landmarks"]["tre_mm"])
    label_column = vtk.vtkStringArray()
    label_column.SetName("Landmark")
    for index in range(landmark_count):
        label_column.InsertNextValue(f"L{index + 1:02d}")
    table_node.AddColumn(label_column)
    for state in landmark_states:
        column = vtk.vtkDoubleArray()
        column.SetName(f"{state['name']} TRE (mm)")
        for value in state["landmarks"]["tre_mm"]:
            column.InsertNextValue(float(value))
        table_node.AddColumn(column)
    _add_to_folder(table_node, folder_item_id)
    return table_node


def _create_readme(manifest, folder_item_id):
    instructions = (
        f"Registration review for {manifest['sample_id']}\n\n"
        "The top Registration stage slider controls the single moving-image proxy. Stage 0 is the original unregistered image; later stages are configured optimizer steps and the final result. The fixed image is the grayscale slice background and the subtly tinted moving image is the foreground; drag foreground opacity in a slice controller to blink between them.\n\n"
        "The small 3D crosses are fixed/GT (cyan) and moving (magenta). Landmark text is hidden to keep the volumes and slices readable. The retained thick tubes run green to red with the selected stage's TRE, while a thick yellow overlay keeps every corresponding pair visible through the opaque volumes.\n\n"
        "The saved fixed volume itself is cropped to the union of every exported moving-image stage plus the configured margin, so the crop applies in the 3D and slice views and reduces project size. Toggle the eye icons in the Images folder to isolate either image.\n\n"
        "The tables contain summary metrics and per-landmark TRE for all stages. When labels exist, fixed segmentation is cyan and moving is magenta."
    )
    node = slicer.mrmlScene.AddNewNodeByClass(
        "vtkMRMLTextNode",
        "START HERE - top slider: stage 0 is unregistered",
    )
    node.SetText(instructions)
    _add_to_folder(node, folder_item_id)


def _configure_moving_landmark_proxy(
    proxy,
    glyph_type,
    glyph_scale_mm,
    label_scale,
    occluded_opacity,
):
    proxy.SetName("Moving landmarks | selected stage")
    proxy.CreateDefaultDisplayNodes()
    display = proxy.GetDisplayNode()
    display.SetSelectedColor(1.0, 0.15, 0.85)
    display.SetColor(1.0, 0.15, 0.85)
    display.SetGlyphTypeFromString(glyph_type)
    display.SetUseGlyphScale(True)
    display.SetGlyphScale(glyph_scale_mm)
    display.SetTextScale(label_scale)
    display.SetOccludedVisibility(True)
    display.SetOccludedOpacity(occluded_opacity)


def _configure_connector_proxy(proxy):
    proxy.SetName("TRE connectors | selected stage")
    proxy.CreateDefaultDisplayNodes()
    display = proxy.GetDisplayNode()
    display.SetScalarVisibility(True)
    display.SetActiveScalarName("TRE color")
    display.SetScalarRangeFlag(slicer.vtkMRMLDisplayNode.UseDirectMapping)
    display.SetOpacity(0.95)


def _configure_connector_overlay_proxy(proxy, landmark_index, overlay):
    proxy.SetName(f"Visible connector L{landmark_index + 1:02d} | selected stage")
    proxy.CreateDefaultDisplayNodes()
    display = proxy.GetDisplayNode()
    display.SetSelectedColor(*overlay["color"])
    display.SetColor(*overlay["color"])
    display.SetUseGlyphScale(True)
    display.SetGlyphScale(0.0)
    display.SetTextScale(0.0)
    display.SetCurveLineSizeMode(slicer.vtkMRMLMarkupsDisplayNode.UseLineDiameter)
    display.SetLineDiameter(overlay["line_diameter_mm"])
    display.SetOpacity(overlay["opacity"])
    display.SetVisibility2D(False)
    display.SetOccludedVisibility(True)
    display.SetOccludedOpacity(overlay["occluded_opacity"])


def _scale_volume_opacity(volume_property_node, opacity_scale):
    opacity = volume_property_node.GetVolumeProperty().GetScalarOpacity()
    node_value = [0.0, 0.0, 0.0, 0.0]
    for index in range(opacity.GetSize()):
        opacity.GetNodeValue(index, node_value)
        node_value[1] = min(node_value[1] * opacity_scale, 1.0)
        opacity.SetNodeValue(index, node_value)


def _create_volume_rendering(
    volume_node,
    name,
    preset_name,
    visible,
    opacity_scale,
):
    logic = slicer.modules.volumerendering.logic()
    display = logic.CreateDefaultVolumeRenderingNodes(volume_node)
    display.SetName(name)
    preset = logic.GetPresetByName(preset_name)
    assert preset is not None, f"unknown volume rendering preset: {preset_name}"
    volume_property_node = display.GetVolumePropertyNode()
    volume_property_node.Copy(preset)
    logic.UpdateDisplayNodeFromVolumeNode(display, volume_node)
    _scale_volume_opacity(volume_property_node, opacity_scale)
    display.GetROINode().SetDisplayVisibility(False)
    display.SetVisibility(visible)
    return display


def _fit_camera_to_volume(volume_node, dolly):
    layout_manager = slicer.app.layoutManager()
    renderer = (
        layout_manager.threeDWidget(0)
        .threeDView()
        .renderWindow()
        .GetRenderers()
        .GetFirstRenderer()
    )
    bounds = [0.0] * 6
    volume_node.GetRASBounds(bounds)
    renderer.ResetCamera(bounds)
    renderer.GetActiveCamera().Dolly(dolly)
    renderer.ResetCameraClippingRange()


def build_scene(manifest_path, output_path):
    """build the portable registration-review scene in Slicer."""
    manifest_path = Path(manifest_path).resolve()
    output_path = Path(output_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    assert slicer.app.applicationVersion == manifest["required_slicer_version"], (
        f"Slicer version mismatch: required={manifest['required_slicer_version']} actual={slicer.app.applicationVersion}"
    )
    source_dir = manifest_path.parent
    hierarchy = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(slicer.mrmlScene)
    root_folder = _new_folder(f"Registration review | {manifest['sample_id']}", hierarchy.GetSceneItemID())
    image_folder = _new_folder("Images", root_folder)
    segmentation_folder = _new_folder("Segmentations", root_folder)
    landmark_folder = _new_folder("Landmarks and TRE connectors", root_folder)
    review_folder = _new_folder("Review controls", root_folder)
    _create_readme(manifest, review_folder)

    fixed_volume = _load_volume(source_dir / manifest["fixed_volume"], "Fixed image")
    _add_to_folder(fixed_volume, image_folder)
    if "fixed_segmentation" in manifest:
        fixed_segmentation = _load_segmentation(
            source_dir / manifest["fixed_segmentation"],
            "Fixed segmentation | cyan",
            fixed_volume,
            (0.0, 0.9, 1.0),
            manifest["interface"]["segmentation_opacity_3d"],
        )
        _add_to_folder(fixed_segmentation, segmentation_folder)

    moving_sequence = _create_sequence("Moving image by registration stage")
    landmark_sequence = None
    connector_sequence = None
    connector_overlay_sequences = None
    connector_overlay_folder = None
    segmentation_sequence = None
    fixed_landmarks = None
    for state in manifest["states"]:
        index_value = state["name"]
        state_image = _load_volume(source_dir / state["moving_volume"], f"Moving | {index_value}")
        _insert_sequence_item(moving_sequence, state_image, index_value)
        if "moving_segmentation" in state:
            if segmentation_sequence is None:
                segmentation_sequence = _create_sequence("Moving segmentation by registration stage")
            state_segmentation = _load_segmentation(
                source_dir / state["moving_segmentation"],
                f"Moving segmentation | {index_value}",
                fixed_volume,
                (1.0, 0.15, 0.85),
                manifest["interface"]["segmentation_opacity_3d"],
            )
            _insert_sequence_item(segmentation_sequence, state_segmentation, index_value)
        if "landmarks" in state:
            if fixed_landmarks is None:
                fixed_landmarks = _create_landmarks(
                    "Fixed / GT landmarks | cyan",
                    state["landmarks"]["fixed_ras_mm"],
                    (0.0, 0.9, 1.0),
                    manifest["interface"]["landmark_glyph_type"],
                    manifest["interface"]["landmark_glyph_scale_mm"],
                    manifest["interface"]["landmark_label_scale"],
                    manifest["interface"]["landmark_occluded_opacity"],
                )
                _add_to_folder(fixed_landmarks, landmark_folder)
                landmark_sequence = _create_sequence("Moving landmarks by registration stage")
                connector_sequence = _create_sequence("TRE connectors by registration stage")
                if manifest["interface"]["connector_overlay"]["enabled"]:
                    connector_overlay_sequences = [
                        _create_sequence(
                            f"Visible connector L{index + 1:02d} by registration stage"
                        )
                        for index in range(len(state["landmarks"]["tre_mm"]))
                    ]
            moving_color = (1.0, 0.8, 0.0) if state["id"] == "unregistered" else (1.0, 0.15, 0.85)
            state_landmarks = _create_landmarks(
                f"Moving landmarks | {index_value}",
                state["landmarks"]["moving_ras_mm"],
                moving_color,
                manifest["interface"]["landmark_glyph_type"],
                manifest["interface"]["landmark_glyph_scale_mm"],
                manifest["interface"]["landmark_label_scale"],
                manifest["interface"]["landmark_occluded_opacity"],
                state["landmarks"]["tre_mm"],
            )
            _insert_sequence_item(landmark_sequence, state_landmarks, index_value)
            connectors = _create_connectors(
                f"TRE connectors | {index_value}",
                state["landmarks"]["fixed_ras_mm"],
                state["landmarks"]["moving_ras_mm"],
                state["landmarks"]["tre_mm"],
                manifest["interface"]["connector_radius_mm"],
                manifest["interface"]["tre_color_range_mm"],
            )
            _insert_sequence_item(connector_sequence, connectors, index_value)
            if connector_overlay_sequences is not None:
                assert len(connector_overlay_sequences) == len(
                    state["landmarks"]["tre_mm"]
                )
                for landmark_index, overlay_sequence in enumerate(
                    connector_overlay_sequences
                ):
                    overlay = _create_connector_overlay(
                        f"Visible connector L{landmark_index + 1:02d} | {index_value}",
                        state["landmarks"]["fixed_ras_mm"][landmark_index],
                        state["landmarks"]["moving_ras_mm"][landmark_index],
                    )
                    _insert_sequence_item(overlay_sequence, overlay, index_value)

    _add_to_folder(moving_sequence, image_folder)
    if segmentation_sequence is not None:
        _add_to_folder(segmentation_sequence, segmentation_folder)
    if landmark_sequence is not None:
        _add_to_folder(landmark_sequence, landmark_folder)
        _add_to_folder(connector_sequence, landmark_folder)
        if connector_overlay_sequences is not None:
            connector_overlay_folder = _new_folder(
                "Connectors visible through volumes",
                landmark_folder,
            )

    browser = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSequenceBrowserNode", "Registration stages")
    browser.SetAndObserveMasterSequenceNodeID(moving_sequence.GetID())
    if segmentation_sequence is not None:
        browser.AddSynchronizedSequenceNode(segmentation_sequence)
    if landmark_sequence is not None:
        browser.AddSynchronizedSequenceNode(landmark_sequence)
        browser.AddSynchronizedSequenceNode(connector_sequence)
        if connector_overlay_sequences is not None:
            for overlay_sequence in connector_overlay_sequences:
                browser.AddSynchronizedSequenceNode(overlay_sequence)
    browser.SetSelectedItemNumber(len(manifest["states"]) - 1)
    _add_to_folder(browser, review_folder)

    moving_proxy = browser.GetProxyNode(moving_sequence)
    moving_proxy.SetName("Moving image | selected stage")
    moving_proxy.GetDisplayNode().AutoWindowLevelOn()
    moving_slice_color = slicer.util.getNode(
        manifest["interface"]["moving_slice_color_node"]
    )
    moving_proxy.GetDisplayNode().SetAndObserveColorNodeID(
        moving_slice_color.GetID()
    )
    _add_to_folder(moving_proxy, image_folder)
    rendering = manifest["interface"]["volume_rendering"]
    if rendering["enabled"]:
        _create_volume_rendering(
            fixed_volume,
            "Fixed image | opaque 3D rendering",
            rendering["fixed_preset"],
            rendering["fixed_visible"],
            rendering["opacity_scale"],
        )
        _create_volume_rendering(
            moving_proxy,
            "Moving image | selected stage | opaque 3D rendering",
            rendering["moving_preset"],
            rendering["moving_visible"],
            rendering["opacity_scale"],
        )
    if segmentation_sequence is not None:
        segmentation_proxy = browser.GetProxyNode(segmentation_sequence)
        segmentation_proxy.SetName("Moving segmentation | selected stage")
        segmentation_proxy.CreateDefaultDisplayNodes()
        display = segmentation_proxy.GetDisplayNode()
        display.SetOpacity3D(manifest["interface"]["segmentation_opacity_3d"])
        display.SetOpacity2DFill(0.15)
        display.SetOpacity2DOutline(1.0)
        _add_to_folder(segmentation_proxy, segmentation_folder)
    if landmark_sequence is not None:
        landmark_proxy = browser.GetProxyNode(landmark_sequence)
        _configure_moving_landmark_proxy(
            landmark_proxy,
            manifest["interface"]["landmark_glyph_type"],
            manifest["interface"]["landmark_glyph_scale_mm"],
            manifest["interface"]["landmark_label_scale"],
            manifest["interface"]["landmark_occluded_opacity"],
        )
        _add_to_folder(landmark_proxy, landmark_folder)
        connector_proxy = browser.GetProxyNode(connector_sequence)
        _configure_connector_proxy(connector_proxy)
        _add_to_folder(connector_proxy, landmark_folder)
        if connector_overlay_sequences is not None:
            for landmark_index, overlay_sequence in enumerate(
                connector_overlay_sequences
            ):
                overlay_proxy = browser.GetProxyNode(overlay_sequence)
                _configure_connector_overlay_proxy(
                    overlay_proxy,
                    landmark_index,
                    manifest["interface"]["connector_overlay"],
                )
                _add_to_folder(overlay_proxy, connector_overlay_folder)
            hierarchy.SetItemExpanded(connector_overlay_folder, False)

    summary_table = _create_summary_table(manifest, review_folder)
    landmark_table = _create_landmark_table(manifest, review_folder)
    active_table = landmark_table if landmark_table is not None else summary_table
    selection = slicer.app.applicationLogic().GetSelectionNode()
    if selection is not None:
        selection.SetReferenceActiveTableID(active_table.GetID())
        slicer.app.applicationLogic().PropagateTableSelection()
    for composite in slicer.util.getNodesByClass("vtkMRMLSliceCompositeNode"):
        composite.SetBackgroundVolumeID(fixed_volume.GetID())
        composite.SetForegroundVolumeID(moving_proxy.GetID())
        composite.SetForegroundOpacity(manifest["interface"]["foreground_opacity"])
    layout_manager = slicer.app.layoutManager()
    if layout_manager is not None:
        layout_manager.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpTableView)
        slicer.util.resetSliceViews()
        slicer.util.setSliceViewerLayers(
            background=fixed_volume,
            foreground=moving_proxy,
            foregroundOpacity=manifest["interface"]["foreground_opacity"],
            fit=True,
        )
        slicer.modules.sequences.setToolBarActiveBrowserNode(browser)
        slicer.modules.sequences.showSequenceBrowser(browser)
        _fit_camera_to_volume(
            fixed_volume,
            manifest["interface"]["camera_dolly"],
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    assert slicer.util.saveScene(str(output_path)), f"failed to save Slicer project: {output_path}"
    print(f"Saved Slicer registration project: {output_path}")


build_scene(sys.argv[-2], sys.argv[-1])
sys.exit(0)
