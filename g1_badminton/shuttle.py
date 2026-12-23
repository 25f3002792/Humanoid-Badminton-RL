"""One pre-scheduled launch, one swept impact and the resulting free flight."""
from dataclasses import dataclass

import numpy as np

from badminton_humanoid.physics import (HALF_LENGTH, HALF_WIDTH, flight_step, impact_velocity,
                                         inside_opponent_court, plane_crossing, swept_disk_contact)
from .scene import DOUBLES, RADIUS, net_height


@dataclass(frozen=True)
class Feed:
    release: float
    position: tuple
    velocity: tuple


class Shuttle:
    def __init__(self, feed):
        self.feed = feed
        self.p = np.array(feed.position, dtype=float)
        self.v = np.array(feed.velocity, dtype=float)
        if (self.p.shape != (3,) or self.v.shape != (3,) or self.p[2] <= 0 or
                not np.isfinite(np.r_[self.p,self.v,feed.release]).all() or feed.release < 0):
            raise ValueError("Expected finite launch state above ground and nonnegative release time")
        self.samples = []
        self.hit = None
        self.net = None
        self.landing = None
        self.stopped = False

    def advance(self, time, dt, before=None, after=None):
        # Call at integer simulation ticks. All configured releases lie on a tick.
        if self.stopped or time + 1e-10 < self.feed.release:
            return
        if not self.samples:
            self.samples.append(np.r_[time,self.p,self.v])
        end, velocity = flight_step(self.p, self.v, dt)
        events = []
        for event, axis in (("net",0), ("ground",2)):
            crossing = plane_crossing(self.p, end, axis)
            if crossing:
                events.append((crossing[0], event, crossing[1]))
        if before is not None and self.hit is None:
            contact = swept_disk_contact(self.p, end, before.center, after.center,
                                         before.normal, after.normal, RADIUS)
            if contact:
                events.append((contact[0], "face", contact[1]))
        for f, event, point in sorted(events, key=lambda item: item[0]):
            at = time+dt*f
            if event == "net":
                margin = float(point[2]-net_height(point[1]))
                clear = abs(point[1]) <= DOUBLES and margin > 0
                self.net = dict(time=at, point=point.tolist(), clearance_m=margin, clear=bool(clear))
                if clear:
                    continue
            if event == "ground":
                region = "opponent" if inside_opponent_court(point) else "out"
                if -HALF_LENGTH <= point[0] <= 0 and abs(point[1]) <= HALF_WIDTH:
                    region = "own"
                self.landing = dict(time=at, point=point.tolist(), region=region)
            self.v = flight_step(self.p, self.v, dt*f)[1]
            self.p = point
            if event == "face":
                center = (1-f)*before.center+f*after.center
                omega = (1-f)*before.omega+f*after.omega
                surface = (1-f)*before.velocity+f*after.velocity+np.cross(omega,point-center)
                outgoing = impact_velocity(self.v, surface, contact[2], .8)
                self.hit = dict(time=at, point=point.tolist(), normal=contact[2].tolist(),
                                incoming=self.v.tolist(), outgoing=outgoing.tolist(), surface=surface.tolist())
                self.v = outgoing
                self.samples.append(np.r_[at,self.p,self.v])
                if f < 1:
                    self.advance(at, dt*(1-f))
            else:
                self.stopped = True
                self.samples.append(np.r_[at,self.p,self.v])
            return
        self.p, self.v = end, velocity
        self.samples.append(np.r_[time+dt,self.p,self.v])
