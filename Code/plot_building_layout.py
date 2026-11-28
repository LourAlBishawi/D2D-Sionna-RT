import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle


def main():
    root = Path(__file__).resolve().parent.parent

    with (root / "Configs" / "buildings_initial.json").open(
        encoding="utf-8"
    ) as file:
        layout = json.load(file)

    with (root / layout["topology_file"]).open(
        encoding="utf-8"
    ) as file:
        devices = json.load(file)

    with (root / "Configs" / "scenario_initial.json").open(
        encoding="utf-8"
    ) as file:
        settings = json.load(file)

    buildings = layout["buildings"]
    height = layout["common_device_height_m"]

    for building in buildings:
        if building["x_min"] >= building["x_max"]:
            raise ValueError("Invalid building X bounds.")

        if building["y_min"] >= building["y_max"]:
            raise ValueError("Invalid building Y bounds.")

        if building["height_m"] <= 0:
            raise ValueError("Building height must be positive.")

        for device_id, device in devices.items():
            x, y = device["position"]

            inside_x = building["x_min"] <= x <= building["x_max"]
            inside_y = building["y_min"] <= y <= building["y_max"]

            if inside_x and inside_y:
                raise ValueError(
                    f"{device_id} intersects footprint {building['id']}."
                )

    print(f"Checked devices: {len(devices)}")
    print(f"Checked buildings: {len(buildings)}")
    print("All devices are outside the building footprints.")
    print(f"Common device height: {height:.1f} m")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "pdf.fonttype": 42
    })

    fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")

    radius = settings["simulator"]["cell_radius_m"]

    ax.add_patch(Circle(
        (0, 0), radius,
        fill=False, linestyle="--",
        edgecolor="#777777", linewidth=1
    ))

    for building in buildings:
        width = building["x_max"] - building["x_min"]
        depth = building["y_max"] - building["y_min"]

        ax.add_patch(Rectangle(
            (building["x_min"], building["y_min"]),
            width, depth,
            facecolor="#DDDDDD",
            edgecolor="#555555",
            hatch="//",
            linewidth=1,
            zorder=1
        ))

        ax.text(
            building["x_min"] + width / 2,
            building["y_min"] + depth / 2,
            f"{building['id']}\n{building['height_m']:g} m",
            ha="center", va="center",
            fontsize=10, zorder=2
        )

    for i in range(settings["simulator"]["num_due_pairs"]):
        tx_id = f"due{2 * i:02d}"
        rx_id = f"due{2 * i + 1:02d}"

        tx_x, tx_y = devices[tx_id]["position"]
        rx_x, rx_y = devices[rx_id]["position"]

        ax.plot(
            [tx_x, rx_x], [tx_y, rx_y],
            color="#777777", linewidth=1, zorder=2
        )

    used_labels = set()

    for device_id, device in devices.items():
        x, y = device["position"]

        if device_id == "mbs":
            label, marker, color, size = (
                "Base station", "*", "#000000", 170
            )
            offset = (6, 6)
        elif device_id.startswith("cue"):
            label, marker, color, size = (
                "Cellular UE", "^", "#0072B2", 55
            )
            offset = (5, 5)
        elif int(device_id[3:]) % 2 == 0:
            label, marker, color, size = (
                "D2D transmitter", "o", "#D55E00", 38
            )
            offset = (5, 7)
        else:
            label, marker, color, size = (
                "D2D receiver", "s", "#009E73", 32
            )
            offset = (5, -11)

        legend_label = label if label not in used_labels else "_nolegend_"
        used_labels.add(label)

        ax.scatter(
            x, y, marker=marker, color=color,
            s=size, label=legend_label, zorder=3
        )

        label_positions = {
            "due00": (10, -14, "left"),
            "due01": (10, 10, "left"),
            "due06": (10, -17, "left"),
            "due07": (10, 12, "left"),
            "due08": (-12, -8, "right"),
            "due09": (10, 10, "left"),
            "due10": (-14, -4, "right"),
            "due11": (10, -12, "left"),
            "due14": (14, 13, "left"),
            "due15": (23, -8, "left")
        }

        text_x, text_y = offset
        alignment = "left"

        if device_id in label_positions:
            text_x, text_y, alignment = label_positions[device_id]

        ax.annotate(
            device_id, (x, y),
            xytext=(text_x, text_y),
            textcoords="offset points",
            ha=alignment,
            va="center",
            fontsize=7.5,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.85,
                "pad": 0.4
            },
            arrowprops={
                "arrowstyle": "-",
                "color": "#666666",
                "linewidth": 0.6,
                "shrinkA": 2,
                "shrinkB": 5
            },
            zorder=4
        )

    limit = radius + 25
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.set_xlabel("X coordinate (m)")
    ax.set_ylabel("Y coordinate (m)")
    ax.set_title("Synthetic building layout — topology seed 42")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="upper left", fontsize=9)

    for extension in ["pdf", "png"]:
        path = root / "Figures" / f"building_layout_seed_42_revised.{extension}"
        fig.savefig(path, dpi=600, bbox_inches="tight")
        print(f"Figure saved to: {path}")

    plt.close(fig)


if __name__ == "__main__":
    main()
