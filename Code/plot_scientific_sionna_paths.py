import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from build_sionna_scene import build_scene
from sionna.rt import PlanarArray, Transmitter, Receiver, PathSolver
import mitsuba as mi


ROOT = Path(__file__).resolve().parent.parent


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def draw_building(ax, building):
    from matplotlib.colors import to_rgb

    x0, x1 = building["x_min"], building["x_max"]
    y0, y1 = building["y_min"], building["y_max"]
    h = building["height_m"]

    vertices = np.array([
        [x0, y0, 0], [x1, y0, 0],
        [x1, y1, 0], [x0, y1, 0],
        [x0, y0, h], [x1, y0, h],
        [x1, y1, h], [x0, y1, h]
    ])

    palette = {
        "B1": "#5B9BC6",
        "B2": "#9C78BA",
        "B3": "#D4AB56"
    }
    base = np.array(to_rgb(palette[building["id"]]))

    # Different face tones provide a visual depth cue.
    surfaces = [
        ([0, 1, 5, 4], 0.72, 0.32),
        ([1, 2, 6, 5], 0.90, 0.30),
        ([2, 3, 7, 6], 0.80, 0.28),
        ([3, 0, 4, 7], 0.62, 0.32),
        ([4, 5, 6, 7], 1.15, 0.50)
    ]

    for indices, brightness, opacity in surfaces:
        face_color = np.clip(base * brightness, 0, 1)

        face = Poly3DCollection(
            [vertices[indices]],
            facecolors=[face_color],
            edgecolors="#455565",
            linewidths=0.85,
            alpha=opacity
        )
        ax.add_collection3d(face)

    # Emphasize the roof perimeter without changing its geometry.
    roof = vertices[[4, 5, 6, 7, 4]]
    ax.plot(
        roof[:, 0], roof[:, 1], roof[:, 2],
        color="#455565", linewidth=1.0, alpha=0.8
    )

    label_x = (x0 + x1) / 2
    label_y = (y0 + y1) / 2

    if building["id"] == "B2":
        label_x = x1 - 8
        label_y = y1 - 5

    ax.text(
        label_x, label_y, h + 1.5,
        f"{building['id']} ({h:g} m)",
        fontsize=10,
        ha="center",
        color="#263746",
        bbox=dict(
            facecolor="white",
            edgecolor="none",
            alpha=0.85,
            pad=2
        )
    )


def main():
    layout = read_json(ROOT / "Configs" / "buildings_initial.json")
    devices = read_json(ROOT / layout["topology_file"])
    solver_config = read_json(
        ROOT / "Configs" / "reflection_solver_100k.json"
    )

    for option in ("diffuse_reflection", "refraction", "diffraction"):
        if solver_config.get(option, False):
            raise ValueError("This plot expects LoS and specular paths only.")

    height = layout["common_device_height_m"]
    tx = np.array([*devices["cue01"]["position"], height])
    rx = np.array([*devices["mbs"]["position"], height])

    scene = build_scene()
    scene.tx_array = PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="V"
    )
    scene.rx_array = PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="V"
    )
    scene.add(Transmitter(
        name="cue01", position=mi.Point3f(*map(float, tx)), power_dbm=10
    ))
    scene.add(Receiver(
        name="mbs", position=mi.Point3f(*map(float, rx))
    ))

    print("Computing CUE01 -> BS paths with Sionna RT...", flush=True)
    paths = PathSolver(deterministic=True)(scene, **solver_config)

    valid = np.asarray(paths.valid, dtype=bool).reshape(-1)
    tau = np.asarray(paths.tau, dtype=float).reshape(-1)
    vertices = np.asarray(paths.vertices, dtype=float)
    interactions = np.asarray(paths.interactions)

    count = valid.size
    depth = vertices.shape[0]

    if vertices.size != depth * count * 3:
        raise ValueError(f"Unexpected vertex dimensions: {vertices.shape}")

    vertices = vertices.reshape(depth, count, 3)
    interactions = interactions.reshape(depth, count)

    records = []

    for index in np.flatnonzero(valid):
        types = interactions[:, index]
        if np.any((types != 0) & (types != 1)):
            raise ValueError("Unexpected non-specular interaction.")

        bounce_points = vertices[types == 1, index, :]
        points = np.vstack([tx, bounce_points, rx])

        if not np.all(np.isfinite(points)):
            raise ValueError("Non-finite path coordinates.")

        length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        delay_ns = tau[index] * 1e9

        if not np.isclose(length / 299792458.0, tau[index],
                          rtol=1e-4, atol=1e-10):
            raise ValueError("Path length and propagation delay disagree.")

        records.append({
            "points": points,
            "reflections": len(bounce_points),
            "length_m": float(length),
            "delay_ns": float(delay_ns)
        })

    if not records:
        raise RuntimeError("No valid paths found for this link.")

    records.sort(key=lambda row: (row["reflections"], row["length_m"]))

    results = ROOT / "Results"
    figures = ROOT / "Figures"
    results.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)

    summary = []
    coordinates = []

    for number, row in enumerate(records, 1):
        row["path_id"] = f"P{number}"
        summary.append({
            "path_id": row["path_id"],
            "reflections": row["reflections"],
            "length_m": row["length_m"],
            "delay_ns": row["delay_ns"]
        })

        for vertex_number, point in enumerate(row["points"]):
            coordinates.append({
                "path_id": row["path_id"],
                "vertex": vertex_number,
                "x_m": point[0],
                "y_m": point[1],
                "z_m": point[2]
            })

    for name, rows in [
        ("scientific_cue01_paths.csv", summary),
        ("scientific_cue01_path_vertices.csv", coordinates)
    ]:
        with (results / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    plt.rcParams.update({
        "font.size": 10,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white"
    })

    fig = plt.figure(figsize=(16, 9), facecolor="white")
    ax = fig.add_axes([0.02, 0.15, 0.70, 0.76], projection="3d")

    for building in layout["buildings"]:
        draw_building(ax, building)

    palette = [
        "#0072B2", "#D55E00", "#009E73",
        "#CC79A7", "#6F42C1", "#8C564B"
    ]

    for number, row in enumerate(records):
        points = row["points"]
        color = palette[number % len(palette)]
        direct = row["reflections"] == 0

        description = (
            "LoS" if direct
            else f"{row['reflections']} {'reflection' if row['reflections'] == 1 else 'reflections'}"
)

        ax.plot(
            points[:, 0], points[:, 1], points[:, 2],
            color=color, linewidth=2.5,
            linestyle="-" if direct else "--",
            label=f"{row['path_id']}: {description}"
        )

        if len(points) > 2:
            ax.scatter(
                points[1:-1, 0], points[1:-1, 1], points[1:-1, 2],
                color=color, marker="D", s=32,
                edgecolors="white", linewidths=0.5,
                depthshade=False
            )

        segments = np.diff(points, axis=0)
        segment_index = np.argmax(np.linalg.norm(segments, axis=1))
        start = points[segment_index] + 0.45 * segments[segment_index]
        arrow = 0.13 * segments[segment_index]

        ax.quiver(
            *start, *arrow, color=color,
            arrow_length_ratio=0.4, linewidth=1.8
        )

    for point, label, marker, color in [
        (tx, "CUE01 (Tx)", "^", "#0072B2"),
        (rx, "BS (Rx)", "*", "#D62728")
    ]:
        ax.scatter(
            *point, s=150, marker=marker, color=color,
            edgecolors="black", linewidths=0.7,
            depthshade=False
        )
        # Device labels are added after setting the viewing angle.

    ax.set_xlim(-105, 80)
    ax.set_ylim(-135, 125)
    ax.set_zlim(0, 25)
    ax.set_box_aspect((185, 260, 75))
    ax.view_init(elev=27, azim=-55)
    ax.set_xlabel("X (m)", labelpad=8)
    ax.set_ylabel("Y (m)", labelpad=8)
    ax.set_zlabel("Z (m)", labelpad=10)
    ax.set_zticks([0, 5, 10, 15, 20, 25])
    ax.grid(False)

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False

    from mpl_toolkits.mplot3d import proj3d

    fig.canvas.draw()

    for point, label, offset, color in [
        (tx, "CUE01 (Tx)", (45, 40), "#0072B2"),
        (rx, "BS (Rx)", (45, -35), "#D62728")
    ]:
        screen_x, screen_y, _ = proj3d.proj_transform(
            point[0], point[1], point[2], ax.get_proj()
        )
        ax.annotate(
            label,
            xy=(screen_x, screen_y),
            xycoords="data",
            xytext=offset,
            textcoords="offset points",
            fontsize=12,
            fontweight="bold",
            color=color,
            ha="left",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                edgecolor=color,
                alpha=0.98
            ),
            arrowprops=dict(
                arrowstyle="->",
                color=color,
                linewidth=1.3
            ),
            annotation_clip=False,
            zorder=100
        )

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper left", bbox_to_anchor=(0.73, 0.88),
        frameon=False, fontsize=10
    )

    table_ax = fig.add_axes([0.68, 0.30, 0.26, 0.27])
    table_ax.axis("off")
    table = table_ax.table(
        cellText=[
            [
                row["path_id"],
                f"{row['length_m']:.2f}",
                f"{row['delay_ns']:.2f}"
            ]
            for row in records
        ],
        colLabels=["Path", "Length (m)", "Delay (ns)"],
        cellLoc="center", loc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 2.3)

    fig.suptitle(
        "Sionna RT propagation paths: CUE01 to base station",
        fontsize=15, y=0.97
    )

    fig.text(
        0.5, 0.055,
        f"Carrier: {float(np.asarray(scene.frequency).item()) / 1e9:.2f} GHz | "
        f"Tx/Rx height: {height:g} m | "
        f"Maximum reflection depth: {solver_config['max_depth']}\n"
        "Diamonds: reflection points. Arrows: propagation direction. "
        "Buildings are transparent for visibility.\n"
        "Vertical scale exaggerated 3x for visibility; coordinates and path metrics unchanged. "
        "Device symbols are not to scale.",
        ha="center", fontsize=9
    )

    for extension in ("png", "pdf"):
        target = figures / f"sionna_scientific_cue01_paths.{extension}"
        fig.savefig(target, dpi=600, bbox_inches="tight")
        print(f"Saved: {target}")

    plt.close(fig)

    print(f"Valid paths plotted: {len(records)}")
    print("Path coordinates and metrics saved to Results.")
    print("Path-length/delay consistency checks passed.")
    print("Scientific 3D figure completed.")


if __name__ == "__main__":
    main()
