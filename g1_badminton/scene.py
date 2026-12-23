"""Build a derived MJCF in memory. Court markings and equipment have no robot contacts."""
from dataclasses import dataclass
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from badminton_humanoid.physics import HALF_LENGTH, HALF_WIDTH, NET_HEIGHT
from twist_baseline.controller import ROOT

XML = ROOT / "assets/g1/g1_sim2sim_with_wrist_roll.xml"
RADIUS = 0.10
FACE_X = 0.49  # measured from grip origin, 7.5 cm from the butt
DOUBLES = 3.05


def numbers(values):
    return " ".join(str(float(x)) for x in values)


def visual(parent, kind, **attrs):
    return ET.SubElement(parent, "geom", type=kind, contype="0", conaffinity="0", **attrs)


@dataclass(frozen=True)
class Grip:
    pos: tuple = (0.045, 0, 0)
    quat: tuple = (0.5, -0.5, 0.5, -0.5)
    mass: float = 0.085
    rim_mass_fraction: float = 30/85

    @classmethod
    def rolled(cls, degrees):
        """Rotate the grip around the shaft, keeping its hand attachment fixed."""
        half = np.deg2rad(degrees)/2
        quat = np.empty(4)
        mujoco.mju_mulQuat(quat, np.asarray(cls.quat), np.array([np.cos(half),np.sin(half),0,0]))
        return cls(quat=tuple(quat))


def add_racket(root, grip):
    if not np.isfinite(grip.mass) or grip.mass <= 0 or not np.isclose(np.linalg.norm(grip.quat), 1):
        raise ValueError("Grip requires positive mass and a unit quaternion")
    if not 0 < grip.rim_mass_fraction < 1:
        raise ValueError("Rim mass fraction must lie between zero and one")
    head_scale = grip.rim_mass_fraction/(30/85)
    other_scale = (1-grip.rim_mass_fraction)/(1-30/85)
    hand = root.find(".//body[@name='right_rubber_hand']")
    body = ET.SubElement(hand, "body", name="racket", pos=numbers(grip.pos), quat=numbers(grip.quat))
    def rod(name, a, b, radius, mass, color):
        visual(body, "cylinder", name=name, fromto=numbers((*a, *b)), size=str(radius),
               mass=str(mass), rgba=color)
    rod("grip", (-0.075,0,0), (0.075,0,0), 0.013, grip.mass*35/85*other_scale, ".2 .18 .15 1")
    rod("shaft", (0.075,0,0), (FACE_X-RADIUS,0,0), 0.004, grip.mass*16/85*other_scale, ".2 .25 .3 1")
    angles = np.linspace(0, 2*np.pi, 25)
    rim = np.column_stack((FACE_X+RADIUS*np.cos(angles), RADIUS*np.sin(angles), np.zeros(25)))
    for i, (a, b) in enumerate(zip(rim, rim[1:])):
        rod(f"rim_{i}", a, b, 0.004, grip.mass*(30/24)/85*head_scale, ".9 .42 .08 1")
    visual(body, "cylinder", pos=numbers((FACE_X,0,0)), size=f"{RADIUS} .0005",
           mass=str(grip.mass*4/85*other_scale), rgba=".8 .9 .95 .4")
    ET.SubElement(body, "site", name="face", pos=numbers((FACE_X,0,0)), size=".002")


def net_height(y):
    return NET_HEIGHT + (1.55-NET_HEIGHT)*min(abs(y)/DOUBLES, 1)


def make_model(grip=None):
    root = ET.parse(XML).getroot()
    root.find("compiler").set("meshdir", str(XML.parent / "meshes"))
    world = root.findall("worldbody")[-1]
    floor = world.find("geom[@name='floor']")
    floor.attrib.pop("material")
    floor.set("rgba", ".13 .38 .31 1")
    def line(x, y, dx, dy):
        visual(world, "box", pos=numbers((x,y,.0006)), size=numbers((dx,dy,.0005)), rgba=".96 .96 .9 1")
    for sign in (-1, 1):
        for y in (HALF_WIDTH-.02, DOUBLES-.02):
            line(0, sign*y, HALF_LENGTH, .02)
        for x in (1.98+.02, HALF_LENGTH-.76-.02, HALF_LENGTH-.02):
            line(sign*x, 0, .02, DOUBLES)
        line(sign*(HALF_LENGTH+1.98)/2, 0, (HALF_LENGTH-1.98)/2, .02)
        visual(world, "cylinder", fromto=numbers((0,sign*DOUBLES,0,0,sign*DOUBLES,1.55)),
               size=".025", rgba=".2 .2 .22 1")
        angle = sign*np.arctan2(.026, DOUBLES)
        visual(world, "box", pos=numbers((0,sign*DOUBLES/2,(1.55+NET_HEIGHT)/2-.38)),
               euler=numbers((angle,0,0)), size=numbers((.003,DOUBLES/2,.38)), rgba=".2 .24 .25 .35")
        visual(world, "capsule", fromto=numbers((0,0,NET_HEIGHT,0,sign*DOUBLES,1.55)),
               size=".007", rgba="1 1 1 1")
    ET.SubElement(world, "site", name="landing_target", type="cylinder", pos="2 0 .002",
                  size=".22 .001", rgba=".92 .66 .16 .75")
    marker = ET.SubElement(world, "body", name="shuttle_marker", mocap="true", pos="0 0 -2")
    visual(marker, "sphere", size=".014", rgba=".96 .84 .62 1")
    visual(marker, "ellipsoid", pos="0 0 .035", size=".025 .025 .035", rgba=".98 .98 1 .9")
    ET.SubElement(world, "camera", name="court", pos="0 -10 6", xyaxes="1 0 0 0 .45 .89")
    if grip is not None:
        add_racket(root, grip)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


@dataclass
class Face:
    center: np.ndarray
    rotation: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray

    @property
    def normal(self):
        return self.rotation[:, 2]


def face(model, data):
    site = data.site("face")
    velocity = np.empty(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, site.id, velocity, 0)
    return Face(site.xpos.copy(), site.xmat.reshape(3,3).copy(), velocity[3:], velocity[:3])
