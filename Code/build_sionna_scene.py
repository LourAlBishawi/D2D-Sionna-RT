import json
from pathlib import Path

from sionna.rt import load_scene, SceneObject, ITURadioMaterial
import mitsuba as mi


def write_box(path, building):
    x0 = building["x_min"]
    x1 = building["x_max"]
    y0 = building["y_min"]
    y1 = building["y_max"]
    height = building["height_m"]

    if x0 >= x1 or y0 >= y1 or height <= 0:
        raise ValueError("Invalid building dimensions.")

    vertices = [
        (x0, y0, 0.0),
        (x1, y0, 0.0),
        (x1, y1, 0.0),
        (x0, y1, 0.0),
        (x0, y0, height),
        (x1, y0, height),
        (x1, y1, height),
        (x0, y1, height)
    ]

    faces = [
        (1, 3, 2), (1, 4, 3),
        (5, 6, 7), (5, 7, 8),
        (1, 2, 6), (1, 6, 5),
        (2, 3, 7), (2, 7, 6),
        (3, 4, 8), (3, 8, 7),
        (4, 1, 5), (4, 5, 8)
    ]

    with path.open("w", encoding="utf-8") as file:
        for x, y, z in vertices:
            file.write(f"v {x:.9f} {y:.9f} {z:.9f}\n")

        for a, b, c in faces:
            file.write(f"f {a} {b} {c}\n")


def build_scene():
    root = Path(__file__).resolve().parent.parent

    with (root / "Configs" / "buildings_initial.json").open(
        encoding="utf-8"
    ) as file:
        layout = json.load(file)

    with (root / "Configs" / "building_material_initial.json").open(
        encoding="utf-8"
    ) as file:
        material_config = json.load(file)

    with (root / "Configs" / "scenario_initial.json").open(
        encoding="utf-8"
    ) as file:
        settings = json.load(file)

    if material_config["ground_plane_included"]:
        raise ValueError("This builder does not implement a ground plane.")

    if not mi.variant().startswith("llvm"):
        raise RuntimeError("This scene check requires the LLVM backend.")

    folder = root / "Scenes" / "Meshes"
    folder.mkdir(parents=True, exist_ok=True)

    scene = load_scene()
    scene.frequency = settings["simulator"]["carrier_freq_GHz"] * 1e9

    material = ITURadioMaterial(
        name=material_config["material_name"],
        itu_type=material_config["itu_type"],
        thickness=material_config["thickness_m"]
    )

    scene.add(material)
    objects = []

    for building in layout["buildings"]:
        path = folder / f"{building['id']}.obj"
        write_box(path, building)

        obj = SceneObject(
            fname=str(path),
            name=building["id"],
            radio_material=material
        )

        objects.append(obj)

    scene.add(objects)

    expected_names = {
        building["id"] for building in layout["buildings"]
    }

    if set(scene.objects) != expected_names:
        raise RuntimeError("Loaded scene objects do not match the layout.")

    return scene


def main():
    scene = build_scene()

    print("------------------------------------------------------------")
    print("Synthetic Building Scene Check")
    print("------------------------------------------------------------")
    print(f"Backend: {mi.variant()}")
    print(f"Loaded buildings: {len(scene.objects)}")

    for name, obj in scene.objects.items():
        print(f"Building: {name}")
        print(f"Radio material: {obj.radio_material.name}")

    print()
    print("Building meshes saved in: Scenes/Meshes")
    print("Scene construction check passed.")
    print("Transmitters and receivers have not been added yet.")
    print("Propagation paths have not been computed yet.")


if __name__ == "__main__":
    main()
