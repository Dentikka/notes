"""Motion and pressure of one sweep across a standard guitar, low E first."""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Stroke:
    spread: Fraction
    bend: Fraction
    pressure_db: tuple[float, ...]
    bloom_db: float
    edge_db: float
    late_db: float

    def offset(self, position):
        """A monotone movement with fixed first and last contacts."""
        return position + self.bend * position * (1 - position)


# Regular and quick strokes at the 100 BPM calibration reference.
# Positive bend means the time between adjacent contacts decreases.
STROKES = {
    "brush_down": Stroke(Fraction(3, 40), Fraction(4, 25), (0.3, 2.9, -0.6, 2.6, -1.45, -2.8), 8.0, 2.8, -1.2),
    "brush_up": Stroke(Fraction(3, 40), Fraction(-1, 2), (1.6, 3.8, -1.9, -0.4, -0.3, -1.0), 6.0, -0.5, -4.8),
    "quick_down": Stroke(Fraction(1, 19), Fraction(4, 25), (0.2, 2.3, -0.1, 3.1, -3.3, -3.8), 6.5, 3.8, 0.4),
    "quick_up": Stroke(Fraction(1, 17), Fraction(-1, 2), (-2.9, 0.5, 0.5, 0.4, -0.4, -0.2), 1.0, 1.9, -1.2),
}
