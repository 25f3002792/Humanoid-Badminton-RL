"""Score completed physical outcomes once, without modifying event definitions."""
from dataclasses import dataclass
from math import isfinite


class SparseReward:
    def components(self, info):
        return {"legal_return": float(info["legal_return"] and not info["abstained"])}

    def __call__(self, info):
        return self.components(info)["legal_return"]


@dataclass(frozen=True)
class ShapedReward:
    """Measured one-shot events plus capped regularizers."""
    near_radius_m: float = .10
    slip_cap: float = .10
    saturation_cap: float = .10

    def __post_init__(self):
        if not isfinite(self.near_radius_m) or self.near_radius_m <= 0:
            raise ValueError("Near-miss radius must be positive and finite")
        if not (0 <= self.slip_cap <= .2 and 0 <= self.saturation_cap <= .2):
            raise ValueError("Penalty caps must lie in [0, 0.2]")

    def components(self, info):
        hit = (not info["abstained"] and info["contact"] and info["contact_s"] is not None
               and info["contact_x_m"] is not None and info["contact_x_m"] < 0)
        crossed = hit and info["net_s"] is not None and info["net_s"] > info["contact_s"]
        clear = crossed and info["net_clear"]
        fault = (crossed and not clear) or (hit and info["landing_region"] == "out")
        gap = info["min_miss_m"]
        miss = (not info["contact"] and not info["abstained"] and not info["fall"]
                and not info["truncated"] and gap is not None and 0 <= gap < self.near_radius_m)
        return dict(
            contact=2.*hit,
            clearance=3.*clear,
            landing=10.*(clear and info["legal_return"]),
            near_miss=.5*(1-gap/self.near_radius_m) if miss else 0.,
            recovery=float(hit and info["recovered"] and not info["fall"] and not info["truncated"]),
            fault=-float(fault),
            fall=-20.*info["fall"],
            slip=-self.slip_cap*min(1., max(0., info["stroke_slip_m_s"]/.35)),
            saturation=-self.saturation_cap*min(1., max(0., info["saturation_fraction"]/.05)))

    def __call__(self, info):
        return sum(self.components(info).values())
