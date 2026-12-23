"""Interactive manual selection and persistence of film masks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as PolygonPath
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.widgets import Button, RadioButtons


@dataclass
class ROISelection:
    """A selected 2D mask with the geometry used to create it."""

    mask: np.ndarray
    shapes: list[dict]
    center_xy: tuple[float, float]
    area_pixels: int
    reference_image: np.ndarray
    source: str
    path: Path | None = None
    radius: float | None = None
    threshold: float | None = None


def mask_from_shapes(image_shape, shapes):
    """Rasterize circles, rectangles, and freehand polygons into a bool mask."""
    height, width = map(int, image_shape[:2])
    if height <= 0 or width <= 0:
        raise ValueError("image_shape must have positive height and width")
    rows, cols = np.mgrid[:height, :width]
    mask = np.zeros((height, width), dtype=bool)
    for shape in shapes:
        kind = shape.get("type")
        if kind == "circle":
            cx, cy = map(float, shape["center"])
            radius = float(shape["radius"])
            if radius <= 0:
                continue
            mask |= (cols-cx)**2 + (rows-cy)**2 <= radius**2
        elif kind == "rectangle":
            x0, y0, x1, y1 = map(float, shape["bounds"])
            left, right = sorted((x0, x1))
            top, bottom = sorted((y0, y1))
            mask |= (cols >= left) & (cols <= right) & (rows >= top) & (rows <= bottom)
        elif kind == "freeform":
            vertices = np.asarray(shape["vertices"], dtype=float)
            if vertices.ndim != 2 or vertices.shape[0] < 3 or vertices.shape[1] != 2:
                continue
            points = np.column_stack((cols.ravel(), rows.ravel()))
            if not np.allclose(vertices[0], vertices[-1]):
                vertices = np.vstack((vertices, vertices[0]))
            mask |= PolygonPath(vertices, closed=True).contains_points(points).reshape(mask.shape)
        else:
            raise ValueError(f"Unsupported ROI shape type: {kind!r}")
    return mask


def save_roi_mask(mask, path, *, shapes=None, source_id=None):
    """Save a mask and editable shape geometry as a compressed NPZ file."""
    path = Path(path)
    data = np.asarray(mask, dtype=bool)
    if data.ndim != 2 or not data.any():
        raise ValueError("Only non-empty 2D ROI masks can be saved")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "shapes": shapes or [],
        "source_id": str(source_id) if source_id is not None else None,
    }
    np.savez_compressed(path, mask=data, metadata=np.asarray(json.dumps(payload)))
    return path


def load_roi_mask(path, *, expected_shape=None):
    """Load a saved mask, rejecting files that do not match the image size."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as stored:
        if "mask" not in stored:
            raise ValueError(f"Saved ROI file has no mask: {path}")
        mask = np.asarray(stored["mask"], dtype=bool)
        metadata = json.loads(str(stored["metadata"].item())) if "metadata" in stored else {}
    if mask.ndim != 2 or not mask.any():
        raise ValueError(f"Saved ROI mask is empty or malformed: {path}")
    if expected_shape is not None and tuple(mask.shape) != tuple(expected_shape[:2]):
        raise ValueError(
            f"Saved ROI size {mask.shape} does not match image size {tuple(expected_shape[:2])}"
        )
    return mask, metadata


def _mask_center(mask):
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        raise ValueError("Draw at least one shape before using the ROI")
    return float(cols.mean()), float(rows.mean())


class _ROISelector:
    def __init__(self, rgb_image, save_path, force_new, source_id, title):
        self.image = np.asarray(rgb_image, dtype=float)
        if self.image.ndim != 3 or self.image.shape[2] != 3:
            raise ValueError("rgb_image must have shape (rows, columns, 3)")
        if min(self.image.shape[:2]) < 2:
            raise ValueError("rgb_image is too small for ROI selection")
        self.save_path = Path(save_path) if save_path is not None else None
        self.force_new = bool(force_new)
        self.source_id = str(source_id) if source_id is not None else None
        self.title = title
        self.shapes: list[dict] = []
        self.active_mask: np.ndarray | None = None
        self.active_source = "drawn"
        self.selected_mask: np.ndarray | None = None
        self.completed = False
        self.drawing = False
        self.points: list[tuple[float, float]] = []
        self.temp_artist = None

        self.fig = plt.figure(figsize=(12, 8))
        self.ax = self.fig.add_axes((0.05, 0.20, 0.90, 0.75))
        self.ax.imshow(self.image, origin="upper", interpolation="nearest")
        self.ax.set_xlim(-0.5, self.image.shape[1]-0.5)
        self.ax.set_ylim(self.image.shape[0]-0.5, -0.5)
        self.ax.set_aspect("equal")
        self.ax.set_title(title)
        self.ax.set_xlabel("Column / pixel")
        self.ax.set_ylabel("Row / pixel")
        self.overlay = self.ax.imshow(
            np.zeros((*self.image.shape[:2], 4)), origin="upper", interpolation="nearest"
        )
        self.patch_artists = []
        self.status_artist = self.fig.text(0.05, 0.165, "Choose a tool and draw the included film area.")

        tool_ax = self.fig.add_axes((0.05, 0.035, 0.20, 0.11))
        self.tools = RadioButtons(tool_ax, ("Circle", "Rectangle", "Freeform"), active=0)
        self.tool = "Circle"
        self.tools.on_clicked(self._select_tool)

        self.buttons = {}
        button_specs = [
            ("Undo", 0.28, self._undo),
            ("Reset", 0.39, self._reset),
            ("Load saved", 0.50, self._load_saved),
            ("Save ROI", 0.61, self._save),
            ("Use ROI", 0.72, self._finish),
            ("Cancel", 0.83, self._cancel),
        ]
        for label, x, callback in button_specs:
            button_ax = self.fig.add_axes((x, 0.065, 0.095, 0.055))
            button = Button(button_ax, label)
            button.on_clicked(callback)
            self.buttons[label] = button
        if self.force_new or self.save_path is None or not self.save_path.exists():
            self.buttons["Load saved"].ax.set_facecolor("0.88")

        self.fig.canvas.mpl_connect("button_press_event", self._press)
        self.fig.canvas.mpl_connect("motion_notify_event", self._move)
        self.fig.canvas.mpl_connect("button_release_event", self._release)
        self.fig.canvas.mpl_connect("key_press_event", self._key)
        self.fig.canvas.mpl_connect("close_event", self._closed)
        self._redraw()

    def _set_status(self, message, *, error=False):
        self.status_artist.set_text(message)
        self.status_artist.set_color("firebrick" if error else "black")
        self.fig.canvas.draw_idle()

    def _select_tool(self, label):
        self.tool = label
        self._set_status(f"{label} selected. Drag on the image to draw.")

    def _press(self, event):
        if event.inaxes is not self.ax or event.button != 1:
            return
        if event.xdata is None or event.ydata is None:
            return
        self.drawing = True
        self.points = [(float(event.xdata), float(event.ydata))]
        self._clear_loaded_mask()
        if self.tool == "Freeform":
            (self.temp_artist,) = self.ax.plot(
                [event.xdata], [event.ydata], color="yellow", linewidth=2
            )
        elif self.tool == "Circle":
            self.temp_artist = Circle(
                self.points[0], 0, fill=False, edgecolor="yellow", linewidth=2
            )
            self.ax.add_patch(self.temp_artist)
        else:
            self.temp_artist = Rectangle(
                self.points[0], 0, 0, fill=False, edgecolor="yellow", linewidth=2
            )
            self.ax.add_patch(self.temp_artist)
        self.fig.canvas.draw_idle()

    def _move(self, event):
        if not self.drawing or event.inaxes is not self.ax:
            return
        if event.xdata is None or event.ydata is None:
            return
        point = (float(event.xdata), float(event.ydata))
        if self.tool == "Freeform":
            if np.hypot(point[0]-self.points[-1][0], point[1]-self.points[-1][1]) >= 1.0:
                self.points.append(point)
            xs, ys = zip(*self.points)
            self.temp_artist.set_data(xs, ys)
        elif self.tool == "Circle":
            self.temp_artist.set_radius(np.hypot(
                point[0]-self.points[0][0], point[1]-self.points[0][1]
            ))
        else:
            x0, y0 = self.points[0]
            self.temp_artist.set_xy((min(x0, point[0]), min(y0, point[1])))
            self.temp_artist.set_width(abs(point[0]-x0))
            self.temp_artist.set_height(abs(point[1]-y0))
        self.fig.canvas.draw_idle()

    def _release(self, event):
        if not self.drawing:
            return
        if event.inaxes is self.ax and event.xdata is not None and event.ydata is not None:
            point = (float(event.xdata), float(event.ydata))
            if self.tool == "Freeform" and np.hypot(
                    point[0]-self.points[-1][0], point[1]-self.points[-1][1]) >= 0.5:
                self.points.append(point)
            if self.tool == "Circle":
                radius = float(np.hypot(point[0]-self.points[0][0], point[1]-self.points[0][1]))
                if radius >= 1:
                    self.shapes.append({"type": "circle", "center": self.points[0], "radius": radius})
            elif self.tool == "Rectangle":
                x0, y0 = self.points[0]
                if np.hypot(point[0]-x0, point[1]-y0) >= 1:
                    self.shapes.append({"type": "rectangle", "bounds": (x0, y0, *point)})
            elif len(self.points) >= 3:
                self.shapes.append({"type": "freeform", "vertices": self.points.copy()})
        if self.temp_artist is not None:
            self.temp_artist.remove()
        self.temp_artist = None
        self.points = []
        self.drawing = False
        self.active_mask = None
        self._redraw()

    def _clear_loaded_mask(self):
        if self.active_source == "saved":
            self.active_mask = None
            self.active_source = "drawn"

    def _undo(self, _event=None):
        if self.shapes:
            self.shapes.pop()
        else:
            self.active_mask = None
        self._redraw(status="Removed the last shape.")

    def _reset(self, _event=None):
        self.shapes.clear()
        self.active_mask = None
        self.active_source = "drawn"
        self._redraw(status="ROI cleared. Draw a new area.")

    def _load_saved(self, _event=None):
        if self.force_new or self.save_path is None or not self.save_path.exists():
            self._set_status("No saved ROI is available (or new selection was forced).", error=True)
            return
        try:
            mask, metadata = load_roi_mask(self.save_path, expected_shape=self.image.shape[:2])
        except (OSError, ValueError, KeyError) as exc:
            self._set_status(f"Could not load saved ROI: {exc}", error=True)
            return
        self.shapes = list(metadata.get("shapes", []))
        self.active_mask = mask
        self.active_source = "saved"
        saved_source = metadata.get("source_id")
        source_note = ""
        if saved_source and self.source_id and saved_source != self.source_id:
            source_note = " Source differs from the current dataset; verify alignment."
        self._redraw(status=(f"Loaded saved ROI ({int(mask.sum()):,} pixels). "
                             f"Review it, then use ROI or draw new.{source_note}"))

    def _save(self, _event=None):
        if self.save_path is None:
            self._set_status("No save path was provided.", error=True)
            return
        try:
            mask = self._current_mask()
            save_roi_mask(mask, self.save_path, shapes=self.shapes, source_id=self.source_id)
        except (OSError, ValueError) as exc:
            self._set_status(f"Could not save ROI: {exc}", error=True)
            return
        self.active_mask = mask
        self.active_source = "saved"
        self._set_status(f"Saved {int(mask.sum()):,} pixels to {self.save_path}")

    def _current_mask(self):
        if self.active_mask is not None:
            return self.active_mask.copy()
        return mask_from_shapes(self.image.shape[:2], self.shapes)

    def _finish(self, _event=None):
        try:
            mask = self._current_mask()
            center = _mask_center(mask)
        except ValueError as exc:
            self._set_status(str(exc), error=True)
            return
        self.selected_mask = mask
        self.selected_center = center
        self.completed = True
        plt.close(self.fig)

    def _cancel(self, _event=None):
        self.selected_mask = None
        self.completed = True
        plt.close(self.fig)

    def _closed(self, _event=None):
        if not self.completed:
            self.selected_mask = None
            self.completed = True

    def _key(self, event):
        if event.key == "escape":
            self._cancel()
        elif event.key == "ctrl+z":
            self._undo()
        elif event.key == "enter":
            self._finish()

    def _redraw(self, status=None):
        for artist in self.patch_artists:
            artist.remove()
        self.patch_artists.clear()
        mask = self.active_mask if self.active_mask is not None else mask_from_shapes(
            self.image.shape[:2], self.shapes
        )
        rgba = np.zeros((*mask.shape, 4), dtype=float)
        rgba[mask] = (0.1, 1.0, 0.2, 0.30)
        self.overlay.set_data(rgba)
        for shape in self.shapes:
            if shape["type"] == "circle":
                patch = Circle(shape["center"], shape["radius"], fill=False,
                               edgecolor="yellow", linewidth=2)
            elif shape["type"] == "rectangle":
                x0, y0, x1, y1 = shape["bounds"]
                patch = Rectangle((min(x0, x1), min(y0, y1)), abs(x1-x0), abs(y1-y0),
                                  fill=False, edgecolor="yellow", linewidth=2)
            else:
                patch = Polygon(shape["vertices"], closed=True, fill=False,
                                edgecolor="yellow", linewidth=2)
            self.ax.add_patch(patch)
            self.patch_artists.append(patch)
        if status is not None:
            self._set_status(status)
        else:
            self.fig.canvas.draw_idle()


def select_roi_mask(rgb_image, *, save_path, force_new=False, source_id=None,
                    title="Select film area to include"):
    """Open a small Matplotlib GUI to load, draw, save, reset, or use a mask.

    The saved ROI is offered only when ``force_new`` is false. Drawn shapes are
    unioned. Circle and rectangle tools use click-drag; Freeform uses a stroke.
    Returns :class:`ROISelection`, or ``None`` if the user cancels/closes the GUI.
    """
    selector = _ROISelector(rgb_image, save_path, force_new, source_id, title)
    plt.show(block=True)
    if not selector.completed:
        plt.close(selector.fig)
        raise RuntimeError(
            "ROI selection needs an interactive Matplotlib backend. "
            "Select a Qt/Tk backend and rerun the script."
        )
    if selector.selected_mask is None:
        return None
    return ROISelection(
        mask=selector.selected_mask,
        shapes=selector.shapes.copy(),
        center_xy=selector.selected_center,
        area_pixels=int(selector.selected_mask.sum()),
        reference_image=selector.image,
        source=selector.active_source,
        path=selector.save_path,
    )
