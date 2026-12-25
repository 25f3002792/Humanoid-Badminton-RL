"""Training-only stage selection, with fixed counter-indexed validation feeds."""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib

import numpy as np

from .demo import contact_feed
from .reachability import ARRIVAL, launch

STAGES = ("nominal", "central", "timing_velocity", "expanded", "full")
CENTER = np.array([-.774, .862, -1.8, 0., -1., 2.60])
HALF_WIDTHS = {
    "nominal": (.005, .005, 0., 0., 0., .005),
    "central": (.05, .045, .12, .08, .12, .035),
    "timing_velocity": (.05, .045, .5, .35, .45, .12),
    "expanded": (.10, .09, .5, .35, .45, .12),
}


def split_of(feed):
    """Partition new launches by physical state, independently of stage and RNG seed."""
    if feed == contact_feed("nominal"):
        return "train"
    values = np.array([feed.release, *feed.position, *feed.velocity], dtype="<f8")
    bucket = hashlib.sha256(values.tobytes()).digest()[0] % 10
    return "train" if bucket < 7 else "validation" if bucket < 9 else "reserved"


@dataclass(frozen=True)
class Advancement:
    window: int = 40
    minimum: int = 20
    legal_rates: tuple = (.9, .8, .65, .45)
    min_recovery: float = .95
    max_fall: float = 0.

    def __post_init__(self):
        if not (isinstance(self.minimum, int) and isinstance(self.window, int)
                and 1 <= self.minimum <= self.window):
            raise ValueError("Require 1 <= minimum <= window")
        if len(self.legal_rates) != len(STAGES)-1 or not all(
                0 <= x <= 1 for x in (*self.legal_rates, self.min_recovery, self.max_fall)):
            raise ValueError("Expected four promotion thresholds and rates in [0, 1]")


class Curriculum:
    """No automatic advancement from training episodes or shaped scores."""

    def __init__(self, *, start="nominal", rule=Advancement(), validation_seed=51, ranges=None):
        if start not in STAGES or validation_seed < 0:
            raise ValueError("Invalid stage or validation seed")
        self._index = STAGES.index(start)
        self.rule = rule
        self.validation_seed = validation_seed
        self._window = OrderedDict()
        self._bounds = {name: np.array([CENTER-width, CENTER+width])
                        for name, width in HALF_WIDTHS.items()}
        self._bounds["full"] = np.array(list(ARRIVAL.values())).T
        for stage, overrides in (ranges or {}).items():
            if stage not in ("central", "timing_velocity", "expanded"):
                raise ValueError("Only intermediate training stages can be customized")
            for key, (lo, hi) in overrides.items():
                if key not in ARRIVAL or not ARRIVAL[key][0] <= lo <= hi <= ARRIVAL[key][1]:
                    raise ValueError(f"Invalid range for {key}")
                self._bounds[stage][:, list(ARRIVAL).index(key)] = lo, hi

    @property
    def stage(self):
        return STAGES[self._index]

    @staticmethod
    def _draw(rng, bounds, split):
        for _ in range(100):
            state = rng.uniform(*bounds)
            state[-1] = round(state[-1], 3)
            feed = launch(state)
            if split_of(feed) == split:
                return feed
        raise ValueError("No compatible feeds in this split. Widen the configured ranges.")

    def sample(self, rng):
        if self.stage == "nominal":
            return contact_feed("nominal")
        return self._draw(rng, self._bounds[self.stage], "train")

    def validation_feed(self, stage, index):
        """The same panel for every policy, unaffected by training ranges or advancement."""
        if stage not in STAGES or index < 0:
            raise ValueError("Invalid validation scenario")
        rng = np.random.default_rng([self.validation_seed, 502, STAGES.index(stage), index])
        if stage == "full":
            bounds = np.array(list(ARRIVAL.values())).T
        else:
            width = HALF_WIDTHS[stage]
            bounds = (CENTER-width, CENTER+width)
        return self._draw(rng, bounds, "validation")

    @property
    def rates(self):
        if not self._window:
            return dict(n=0, legal=0., recovery=0., fall=0.)
        legal, recovery, fall = np.mean(list(self._window.values()), axis=0)
        return dict(n=len(self._window), legal=float(legal), recovery=float(recovery), fall=float(fall))

    def record_validation(self, stage, index, feed, info):
        """Record one distinct evaluation scenario. Return True on a single promotion."""
        if stage != self.stage or feed != self.validation_feed(stage, index):
            raise ValueError("Expected the current stage's fixed validation feed")
        if info["truncated"]:
            raise ValueError("Cannot promote on incomplete evaluations")
        self._window[feed] = (info["legal_return"] and not info["abstained"],
                              info["recovered"], info["fall"])
        self._window.move_to_end(feed)
        if len(self._window) > self.rule.window:
            self._window.popitem(last=False)
        r = self.rates
        if (self._index < len(STAGES)-1 and r["n"] >= self.rule.minimum
                and r["legal"] >= self.rule.legal_rates[self._index]
                and r["recovery"] >= self.rule.min_recovery and r["fall"] <= self.rule.max_fall):
            self._index += 1
            self._window.clear()
            return True
        return False
