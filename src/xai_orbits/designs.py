"""Experimental designs: orbit size, snapshot count, and the data sets that go with them.

``base`` is the upstream setting used by round one, the exploratory runs and
the round-two pilot: semi-major axis 0.5 to 2, 100 snapshots per orbit.

``big`` is round three (PREREGISTRATION_ROUND3.md): every orbit twice the size
(semi-major axis 1 to 4) and 200 snapshots at the same nominal spacing, so each
orbit is followed for twice as long. At a fixed snapshot spacing the
finite-difference error of the readout falls as 1/r^3, so doubling the orbits
cuts it about eightfold. The acceleration signal in the positions falls with
it (as 1/r^2), which is why round three also trains for longer.

This module imports nothing heavy, so every stage can use it.
"""

from __future__ import annotations

from dataclasses import dataclass

from xai_orbits.constants import DT_NOMINAL, NUM_POINTS, effective_dt


@dataclass(frozen=True)
class Design:
    name: str
    num_points: int                      # snapshots per orbit
    dt_nominal: float                    # upstream's nominal step; see constants.effective_dt
    a_range: tuple[float, float]         # semi-major axis of the training orbits
    e_range: tuple[float, float]         # eccentricity of the training orbits
    train_set: str                       # directory under data/
    in_range: str                        # in-range test set
    ood: tuple[str, ...]                 # out-of-range test sets
    grid_r_range: tuple[float, float]    # radii of the in-range correctness grid

    @property
    def dt(self) -> float:
        """Spacing between saved snapshots."""
        return effective_dt(self.dt_nominal, self.num_points)

    @property
    def sets(self) -> tuple[str, ...]:
        return (self.in_range, *self.ood)


BASE = Design(
    name="base", num_points=NUM_POINTS, dt_nominal=DT_NOMINAL,
    a_range=(0.5, 2.0), e_range=(0.0, 0.8), train_set="train",
    in_range="in_range_test", ood=("ood_wide", "ood_tight", "ood_ecc"),
    grid_r_range=(0.2, 3.0),
)

# Everything about ``base`` that is a length is doubled; times are not.
BIG = Design(
    name="big", num_points=200, dt_nominal=DT_NOMINAL,
    a_range=(1.0, 4.0), e_range=(0.0, 0.8), train_set="big_train",
    in_range="big_in_range", ood=("big_ood_wide", "big_ood_tight", "big_ood_ecc"),
    grid_r_range=(0.4, 6.0),
)

DESIGNS: dict[str, Design] = {d.name: d for d in (BASE, BIG)}


def design_of_set(dataset: str) -> Design:
    """The design a test set belongs to."""
    for design in DESIGNS.values():
        if dataset in design.sets:
            return design
    raise KeyError(f"{dataset!r} is not a test set of any design")
