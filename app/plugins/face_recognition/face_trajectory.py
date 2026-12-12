"""Bounded geometry metadata for measured Face trajectories."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FrameGeometry:
    profile_id: str
    source_size: tuple[int, int]
    frame_size: tuple[int, int]
    content_rect: tuple[int, int, int, int]

    def center(self, bbox):
        left, top, width, height = self.content_rect
        x = (bbox.x + bbox.width / 2 - left) / width
        y = (bbox.y + bbox.height / 2 - top) / height
        if bbox.width > 0 and bbox.height > 0 and 0 <= x <= 1 and 0 <= y <= 1:
            return x, y
        return None


@dataclass
class TrackTrajectory:
    geometry: FrameGeometry | None = None
    points: list[tuple[float, float, int]] = field(default_factory=list)
    last: tuple[float, float, int] | None = None
    invalid: bool = False

    def observe(self, geometry, bbox, timestamp_ms):
        if self.invalid:
            return
        if self.geometry is not None and geometry != self.geometry:
            self.invalid = True
            self.points.clear()
            return
        if geometry is None or (center := geometry.center(bbox)) is None:
            return
        if self.last is not None and timestamp_ms <= self.last[2]:
            return
        self.geometry = geometry
        self.last = (*center, timestamp_ms)
        if not self.points or timestamp_ms - self.points[-1][2] >= 250:
            self.points.append(self.last)
            if len(self.points) > 64:
                self.points = [self.points[0], *self.points[2:-1:2], self.points[-1]]

    def metadata(self):
        if self.invalid or not self.points:
            return None
        points = self.points.copy()
        # A sub-250ms track has only one admissible sample. Otherwise retain
        # its endpoints, and deterministically discard nearby interior samples.
        if self.last != points[-1] and len(points) > 1:
            points[-1] = self.last
        geometry = self.geometry
        width, height = geometry.source_size
        return {"track_points": [list(point) for point in points],
                "coordinate_space": "normalized_content_v1", "content_aspect": width / height,
                "reference_profile_id": geometry.profile_id, "fov": "capture-profile-only",
                "orientation": "decoded-image", "source_size": list(geometry.source_size),
                "frame_size": list(geometry.frame_size), "content_rect": list(geometry.content_rect)}
