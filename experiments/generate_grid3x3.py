from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
NETWORK_DIR = ROOT / "network" / "grid3x3"
ROUTES_DIR = ROOT / "routes"

SPACING = 200
LANES = 2
SPEED = "13.9"
SIM_END = 2000


def _indent(tree: ET.ElementTree) -> None:
    ET.indent(tree, space="    ")


def _intersection_id(row: int, col: int) -> str:
    return f"I{row * 3 + col + 1}"


def _write_xml(root: ET.Element, path: Path) -> None:
    tree = ET.ElementTree(root)
    _indent(tree)
    path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(path, encoding="utf-8", xml_declaration=True)
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")


def build_nodes() -> None:
    root = ET.Element("nodes")

    for row in range(3):
        y = (2 - row) * SPACING
        for col in range(3):
            x = (col + 1) * SPACING
            ET.SubElement(root, "node", id=_intersection_id(row, col), x=str(x), y=str(y), type="traffic_light")

    for col in range(3):
        x = (col + 1) * SPACING
        ET.SubElement(root, "node", id=f"N{col + 1}", x=str(x), y=str(3 * SPACING), type="priority")
        ET.SubElement(root, "node", id=f"S{col + 1}", x=str(x), y=str(-SPACING), type="priority")

    for row in range(3):
        y = (2 - row) * SPACING
        ET.SubElement(root, "node", id=f"W{row + 1}", x="0", y=str(y), type="priority")
        ET.SubElement(root, "node", id=f"E{row + 1}", x=str(4 * SPACING), y=str(y), type="priority")

    _write_xml(root, NETWORK_DIR / "nodes.nod.xml")


def _edge(root: ET.Element, edge_id: str, src: str, dst: str) -> None:
    ET.SubElement(root, "edge", id=edge_id, **{"from": src, "to": dst, "numLanes": str(LANES), "speed": SPEED})


def _bidirectional(root: ET.Element, a: str, b: str) -> None:
    _edge(root, f"{a}_{b}", a, b)
    _edge(root, f"{b}_{a}", b, a)


def build_edges() -> None:
    root = ET.Element("edges")

    for row in range(3):
        for col in range(2):
            _bidirectional(root, _intersection_id(row, col), _intersection_id(row, col + 1))

    for row in range(2):
        for col in range(3):
            _bidirectional(root, _intersection_id(row, col), _intersection_id(row + 1, col))

    for col in range(3):
        _bidirectional(root, f"N{col + 1}", _intersection_id(0, col))
        _bidirectional(root, f"S{col + 1}", _intersection_id(2, col))

    for row in range(3):
        _bidirectional(root, f"W{row + 1}", _intersection_id(row, 0))
        _bidirectional(root, f"E{row + 1}", _intersection_id(row, 2))

    _write_xml(root, NETWORK_DIR / "edges.edg.xml")


def _edge_between(a: str, b: str) -> str:
    return f"{a}_{b}"


def _path_between_boundary_points(origin: Tuple[str, int], destination: Tuple[str, int]) -> List[str]:
    origin_side, origin_index = origin
    destination_side, destination_index = destination

    if origin_side == "N":
        row, col = 0, origin_index
        start = f"N{origin_index + 1}"
    elif origin_side == "S":
        row, col = 2, origin_index
        start = f"S{origin_index + 1}"
    elif origin_side == "W":
        row, col = origin_index, 0
        start = f"W{origin_index + 1}"
    else:
        row, col = origin_index, 2
        start = f"E{origin_index + 1}"

    if destination_side == "N":
        target_row, target_col = 0, destination_index
        end = f"N{destination_index + 1}"
    elif destination_side == "S":
        target_row, target_col = 2, destination_index
        end = f"S{destination_index + 1}"
    elif destination_side == "W":
        target_row, target_col = destination_index, 0
        end = f"W{destination_index + 1}"
    else:
        target_row, target_col = destination_index, 2
        end = f"E{destination_index + 1}"

    nodes = [start, _intersection_id(row, col)]

    while col != target_col:
        col += 1 if target_col > col else -1
        nodes.append(_intersection_id(row, col))

    while row != target_row:
        row += 1 if target_row > row else -1
        nodes.append(_intersection_id(row, col))

    nodes.append(end)
    return [_edge_between(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)]


def build_routes() -> None:
    root = ET.Element("routes")
    ET.SubElement(root, "vType", id="car", accel="2.6", decel="4.5", sigma="0.4", length="5", maxSpeed=SPEED)

    boundary_points = [(side, index) for side in ("N", "S", "W", "E") for index in range(3)]
    flow_index = 0

    for origin in boundary_points:
        for destination in boundary_points:
            if origin == destination:
                continue
            origin_side, origin_index = origin
            destination_side, destination_index = destination
            edges = _path_between_boundary_points(origin, destination)
            if len(edges) <= 3:
                probability = 0.035
            elif len(edges) <= 4:
                probability = 0.022
            else:
                probability = 0.012
            route_id = f"{origin_side}{origin_index + 1}_to_{destination_side}{destination_index + 1}"
            ET.SubElement(root, "route", id=route_id, edges=" ".join(edges))
            ET.SubElement(
                root,
                "flow",
                id=f"f_{flow_index:03d}_{route_id}",
                type="car",
                route=route_id,
                begin="0",
                end=str(SIM_END),
                probability=f"{probability:.3f}",
                departLane="random",
            )
            flow_index += 1

    _write_xml(root, ROUTES_DIR / "grid3x3_routes.rou.xml")


def main() -> int:
    build_nodes()
    build_edges()
    build_routes()
    print(f"Wrote 3x3 node/edge sources to {NETWORK_DIR}")
    print(f"Wrote 3x3 routes to {ROUTES_DIR / 'grid3x3_routes.rou.xml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
