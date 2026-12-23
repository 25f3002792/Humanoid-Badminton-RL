"""Adapt Gymnasium's installed humanoid asset; do not download model files.

Original model comes from Farama Gymnasium (MIT license), itself derived
from OpenAI Gym. See THIRD_PARTY.md. The generated XML is kept in memory.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import gymnasium


def make_model_xml():
    path = Path(gymnasium.__file__).parent / "envs/mujoco/assets/humanoid.xml"
    if not path.exists():
        raise FileNotFoundError(f"Gymnasium humanoid asset missing: {path}")
    root = ET.parse(path).getroot()
    root.set("model", "badminton_humanoid")
    option = root.find("option")
    option.set("timestep", "0.002")
    option.set("integrator", "implicitfast")
    option.set("solver", "Newton")
    world = root.find("worldbody")
    actuators = root.find("actuator")
    ET.SubElement(root.find("asset"), "material", name="court_plain", rgba="1 1 1 1")
    root.find("visual/map").set("fogstart", "30")
    root.find("visual/map").set("fogend", "50")
    floor = world.find("geom[@name='floor']")
    floor.set("rgba", "0.07 0.26 0.23 1")
    floor.set("material", "court_plain")
    # A floating base is retained: no weld, hidden harness or base-position actuator.
    world.find("body[@name='torso']").set("pos", "-2.4 0 1.4")
    for side in ("left", "right"):
        foot = root.find(f".//body[@name='{side}_foot']")
        for axis, vector in (("pitch", "0 1 0"), ("roll", "1 0 0")):
            name = f"{side}_ankle_{axis}"
            ET.SubElement(foot, "joint", name=name, type="hinge", axis=vector,
                          range="-35 35", damping="2", armature="0.01", stiffness="0")
            ET.SubElement(actuators, "motor", name=name, joint=name, gear="120")
        geom = foot.find("geom")
        geom.set("type", "box")
        geom.set("size", "0.12 0.065 0.035")
        geom.set("pos", "0.035 0 0.04")
        geom.set("condim", "3")
        geom.set("friction", "1.0 0.01 0.001")

    forearm = root.find(".//body[@name='right_lower_arm']")
    wrist = ET.SubElement(forearm, "body", name="racket_wrist", pos=".18 .18 .18")
    for name, axis in (("wrist_pitch", "0 1 0"), ("wrist_roll", "1 0 0")):
        ET.SubElement(wrist, "joint", name=name, axis=axis, type="hinge",
                      range="-80 80", damping="0.1", armature="0.003", stiffness="0")
        ET.SubElement(actuators, "motor", name=name, joint=name, gear="12")
    ET.SubElement(wrist, "geom", name="racket_shaft", type="capsule",
                  fromto="0 0 0 0 0 .35", size=".009", mass=".035", rgba=".2 .2 .25 1")
    # Cylinder local z is rotated to world/local +x: site z is the face normal.
    racket = ET.SubElement(wrist, "body", name="racket", pos="0 0 .43", quat=".70710678 0 .70710678 0")
    ET.SubElement(racket, "geom", name="racket_face", type="cylinder", size=".13 .005",
                  mass=".055", rgba=".95 .75 .1 .65")
    ET.SubElement(racket, "site", name="racket_center", size=".012", rgba="1 .2 .1 1")

    # Net is a real obstacle for the humanoid; shuttle collisions use physics.py.
    ET.SubElement(world, "geom", name="net", type="box", pos="0 0 .762",
                  size=".015 3.05 .762", rgba=".8 .85 .9 .25", material="court_plain")
    for x in (-6.7, 6.7):
        ET.SubElement(world, "geom", type="box", pos=f"{x} 0 .003",
                      size=".02 2.59 .003", contype="0", conaffinity="0", rgba="1 1 1 1", material="court_plain")
    for y in (-2.59, 2.59):
        ET.SubElement(world, "geom", type="box", pos=f"0 {y} .003",
                      size="6.7 .02 .003", contype="0", conaffinity="0", rgba="1 1 1 1", material="court_plain")
    for name, color, size in (("shuttle", "1 .3 .2 1", ".025"), ("target", ".2 1 .5 .45", ".3")):
        body = ET.SubElement(world, "body", name=name, mocap="true", pos="3 0 .03")
        ET.SubElement(body, "geom", type="cylinder" if name == "target" else "sphere",
                      size=".3 .006" if name == "target" else size,
                      contype="0", conaffinity="0", rgba=color, material="court_plain")
    return ET.tostring(root, encoding="unicode")
