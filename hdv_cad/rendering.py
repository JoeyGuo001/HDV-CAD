"""PythonOCC step-wise rendering and STEP export."""
from __future__ import annotations
import os
import sys
from pathlib import Path
from .io import read_json

_QT_APP = None
_DISPLAY = None


def _new_display():
    # Cocoa needs a process application even for OpenCASCADE offscreen buffers.
    global _QT_APP, _DISPLAY
    if _DISPLAY is not None:
        _DISPLAY.EraseAll()
        _DISPLAY.View_Iso()
        return _DISPLAY
    if sys.platform == "darwin" and _QT_APP is None:
        from OCC.Display.backend import get_qt_modules, load_backend
        load_backend("pyside6")
        _, _, widgets, _ = get_qt_modules()
        _QT_APP = widgets.QApplication.instance() or widgets.QApplication([])
    from OCC.Display.OCCViewer import Viewer3d
    display = Viewer3d()
    # Create already allocates a 640x480 offscreen window. Calling SetSize again
    # recreates its Cocoa window and crashes with pythonocc-core 7.9.3 on macOS.
    display.Create(display_glinfo=False)
    display.SetModeShaded()
    display.set_bg_gradient_color([206, 215, 222], [128, 128, 128])
    display.display_triedron()
    display.View_Iso()
    # Reuse one context through all candidates. Destroying/recreating Cocoa
    # offscreen windows can invalidate the current OpenGL context.
    _DISPLAY = display
    return display

def render(
    json_path: Path,
    image_dir: Path,
    prefix: str,
    export_step: bool,
) -> dict[str, object]:
    """Highlight each SSR unit over transparent history and render one final MU."""
    os.environ.setdefault("PYTHONOCC_OFFSCREEN_RENDERER", "1")
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Extend.DataExchange import write_step_file
    from hdv_cad.cad.sequence import CADSequence
    from hdv_cad.cad.utils.occ_utils import set_light

    data = read_json(json_path)
    cad_seq = CADSequence.from_dict(data, _clean_shape=True, validate=True, strict=False, debug=False)
    final_shape = cad_seq.create_CAD()

    image_dir.mkdir(parents=True, exist_ok=True)
    step_images: list[str] = []
    ssr_shapes = [wrapper.build() for wrapper in cad_seq.triple_wrappers]

    for index, shape in enumerate(ssr_shapes):
        display = _new_display()
        set_light(display)
        for previous_shape in ssr_shapes[:index]:
            BRepMesh_IncrementalMesh(previous_shape, 0.0001, True, 0.1, True)
            display.DisplayShape(previous_shape, transparency=0.7, update=True)
        BRepMesh_IncrementalMesh(shape, 0.0001, True, 0.1, True)
        display.DisplayShape(shape, transparency=0.0, update=True)
        display.FitAll()
        display.ZoomFactor(0.9)
        output_path = image_dir / f"{prefix}_step{index}_MI.png"
        display.View.Dump(str(output_path))
        step_images.append(str(output_path))

    display = _new_display()
    set_light(display)
    BRepMesh_IncrementalMesh(final_shape, 0.0001, True, 0.1, True)
    display.DisplayShape(final_shape, transparency=0.5, update=True)
    display.FitAll()
    display.ZoomFactor(0.9)
    final_image = image_dir / f"{prefix}_final_MU.png"
    display.View.Dump(str(final_image))

    step_path = None
    if export_step:
        step_path = image_dir / f"{prefix}.step"
        write_step_file(final_shape, str(step_path))

    return {
        "final_image": str(final_image),
        "step_images": step_images,
        "step_file": str(step_path) if step_path else None,
        "num_ssr_steps": len(step_images),
    }


def sorted_step_images(image_dir: Path, prefix: str) -> list[Path]:
    def step_index(path: Path) -> int:
        name = path.name
        try:
            return int(name.split("_step", 1)[1].split("_", 1)[0])
        except Exception:
            return 10**9

    return sorted(image_dir.glob(f"{prefix}_step*_MI.png"), key=step_index)
