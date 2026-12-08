"""Build the offline, metric 3D viewer for the SUSTech stereo calibration."""

import argparse
import html
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio


DEFAULT_JSON = Path(
    "D:/Research/data/SUSTech_calibration_20261119/相机与棋盘三维复核/rig_geometry.json"
)
OUTPUT_NAME = "双机与棋盘_可旋转.html"
CAMERA_COLORS = {"left": "#087f87", "right": "#bf532a"}
RESET = dict(eye=dict(x=1.05, y=-0.66, z=-1.02), up=dict(x=0, y=0, z=-1))
TOP = dict(eye=dict(x=0, y=0, z=-1.75), up=dict(x=0, y=-1, z=0))
SIDE = dict(eye=dict(x=1.75, y=0, z=0), up=dict(x=0, y=0, z=-1))


def xyz(points):
    x, y, z = np.asarray(points, dtype=float).T
    return dict(x=x.tolist(), y=y.tolist(), z=z.tolist())


def line(fig, polylines, color, width=3, dash="solid", visible=True):
    points = []
    for segment in polylines:
        points.extend(segment)
        points.append((np.nan, np.nan, np.nan))
    fig.add_scatter3d(**xyz(points), mode="lines", line=dict(color=color, width=width, dash=dash),
                      visible=visible, hoverinfo="skip", showlegend=False)


def mark(fig, coords, labels, color, hover_name, visible=True, position="top center"):
    fig.add_scatter3d(
        **xyz(coords), text=labels, mode="markers+text", textposition=position,
        marker=dict(size=4, color=color), textfont=dict(size=13, color=color),
        name=hover_name, visible=visible, showlegend=False,
        hovertemplate="%{text}<br>X %{x:.1f} mm<br>Y %{y:.1f} mm<br>Z %{z:.1f} mm<extra></extra>",
    )


def draw_camera(fig, camera):
    center = np.asarray(camera["center"], dtype=float)
    corners = np.asarray(camera["frustum_corners_mm"], dtype=float)
    axis = np.asarray(camera["optical_axis"], dtype=float)
    axis /= np.linalg.norm(axis)
    depth = np.mean((corners - center) @ axis)
    endpoint = center + 1.65 * depth * axis
    color = CAMERA_COLORS[camera["id"]]
    line(fig, [[center, c] for c in corners] + [[*corners, corners[0]]], color, 3)
    # Heavier edge and triangular notch identify the native sensor's TOP, including roll.
    line(fig, [[corners[0], corners[1]]], color, 6)
    edge_mid = (corners[0] + corners[1]) / 2
    flag_base = 0.14 * (corners[1] - corners[0])
    flag_peak = edge_mid + 0.34 * (edge_mid - corners.mean(axis=0))
    line(fig, [[edge_mid - flag_base, flag_peak, edge_mid + flag_base]], color, 4)
    line(fig, [[center, endpoint]], color, 4, "dash")
    # Arrow head uses lines instead of default cone sizing, preserving distances across views.
    across = corners[1] - corners[0]
    side = 0.037 * depth * across / np.linalg.norm(across)
    neck = endpoint - 0.13 * depth * axis
    line(fig, [[neck + side, endpoint, neck - side]], color, 4)
    mark(fig, [center], [camera["label"]], color, camera["label"], position="top center")
    return np.vstack([center, corners, endpoint, flag_peak])


def draw_board(fig, pose, visible):
    grid = np.asarray(pose["grid_vertices_mm"], dtype=float)
    if grid.shape != (13, 10, 3) or not np.isfinite(grid).all():
        raise ValueError(f"Frame {pose['frame']} must supply a finite 13 × 10 grid.")
    # Each square owns two triangle faces. All faces share the measured grid vertices.
    triangles, colors = [], []
    for row in range(12):
        for col in range(9):
            a = row * 10 + col
            triangles.extend([(a, a + 1, a + 11), (a, a + 11, a + 10)])
            colors.extend(["#1d272d" if (row + col) % 2 == 0 else "#f6f6ee"] * 2)
    i, j, k = np.asarray(triangles).T
    fig.add_mesh3d(**xyz(grid.reshape(-1, 3)), i=i.tolist(), j=j.tolist(), k=k.tolist(),
                   facecolor=colors, lighting=dict(ambient=1, diffuse=0, specular=0, fresnel=0),
                   flatshading=True, visible=visible, hoverinfo="skip", showlegend=False)
    boundary = [grid[0, 0], grid[0, -1], grid[-1, -1], grid[-1, 0], grid[0, 0]]
    line(fig, [boundary], "#36434a", visible=visible)
    letters = list("ABCD")
    points = np.asarray([pose["corner_marks"][k] for k in letters])
    center = np.asarray(pose["center"])
    label_points = center + 1.55 * (points - center)
    line(fig, list(zip(points, label_points)), "#a83965", 2, visible=visible)
    fig.add_scatter3d(**xyz(points), mode="markers", text=letters, marker=dict(size=3.5, color="#a83965"),
                      hovertemplate="%{text}<br>X %{x:.1f} mm<br>Y %{y:.1f} mm<br>Z %{z:.1f} mm<extra></extra>",
                      visible=visible, showlegend=False)
    labels = ["A", "B", "C（近手柄）", "D"] if pose["frame"] == 1429 else letters
    fig.add_scatter3d(**xyz(label_points), mode="text", text=labels, textposition="middle center",
                      textfont=dict(size=13, color="#a83965"), hoverinfo="skip", visible=visible, showlegend=False)
    return grid.reshape(-1, 3)


def build_figure(data):
    if data["unit"] != "mm":
        raise ValueError("The viewer expects millimetres.")
    fig, extent, indices = go.Figure(), [], {}
    cameras = data["cameras"]
    if {c["id"] for c in cameras} != {"left", "right"} or len(cameras) != 2:
        raise ValueError("The viewer expects one left and one right camera.")
    for camera in cameras:
        extent.append(draw_camera(fig, camera))
    line(fig, [[c["center"] for c in cameras]], "#86929a", 3, "dot")
    for pose in data["poses"]:
        frame = int(pose["frame"])
        if frame in indices:
            raise ValueError(f"Duplicate frame {frame}.")
        start = len(fig.data)
        extent.append(draw_board(fig, pose, frame == data["default_frame"]))
        indices[frame] = list(range(start, len(fig.data)))
    if data["default_frame"] not in indices:
        raise ValueError("The default frame is absent.")
    points = np.vstack(extent)
    minima, maxima = points.min(axis=0), points.max(axis=0)
    pad = 0.07 * max(maxima - minima)
    spans = maxima - minima + 2 * pad
    aspect = dict(zip("xyz", (spans / np.cbrt(np.prod(spans))).tolist()))
    axes = {}
    for axis, lo, hi in zip("xyz", minima, maxima):
        axes[axis + "axis"] = dict(
            title=axis.upper() + " (mm)", range=[lo-pad, hi+pad], nticks=6,
            gridcolor="#d8dfe1", showbackground=False, zerolinecolor="#b9c2c7",
            showspikes=False, tickfont=dict(size=11),
        )
    fig.update_layout(
        template="none", autosize=True, margin=dict(l=2, r=2, b=2, t=2),
        paper_bgcolor="#fafbf9", font=dict(family="Arial, Microsoft YaHei, sans-serif", color="#48545b"),
        scene=dict(**axes, aspectmode="manual", aspectratio=aspect, bgcolor="#fafbf9", dragmode="orbit",
                   camera=dict(**RESET, projection=dict(type="orthographic"))),
    )
    return fig, indices


STYLE = """
* {box-sizing:border-box}
body {margin:0;color:#233438;background:#fafbf9;font:15px/1.55 "Microsoft YaHei",system-ui,sans-serif}
header {display:flex;justify-content:space-between;align-items:baseline;gap:15px;padding:15px 26px;border-bottom:1px solid #dce3e0;background:white}
h1 {margin:0;font-size:22px;font-weight:650;letter-spacing:.02em}
header span,.hint {color:#55656a;font-size:13px}
main {display:grid;grid-template-columns:minmax(0,1fr) 250px;min-height:530px;height:calc(100vh - 66px)}
#viewport {position:relative;min-width:0;min-height:380px}
#viewport>div,#rig {height:100%;width:100%}
.gesture {position:absolute;bottom:12px;left:24px;pointer-events:none}
aside {padding:22px 20px;border-left:1px solid #dce3e0;background:white;overflow:auto}
h2,label {display:block;margin:0 0 8px;font-size:14px;font-weight:650}
section+section {margin-top:22px;border-top:1px solid #e4e9e6;padding-top:17px}
select,button {font:inherit;color:inherit;background:white;border:1px solid #becbc7;border-radius:5px}
select {width:100%;padding:6px 8px} button {font-size:13px;padding:5px 10px;cursor:pointer}
button:hover,button:focus-visible,select:focus-visible {background:#eaf4f1;outline-color:#287571}
.buttons {display:flex;flex-wrap:wrap;gap:5px}
dl {display:grid;grid-template-columns:1fr auto;gap:6px;margin:11px 0 0;font-size:13px}
dt {color:#506168} dd {margin:0;font-variant-numeric:tabular-nums}
.key {display:flex;gap:8px;align-items:center;font-size:13px;margin:6px 0}
.dot {width:9px;height:9px;border-radius:100%;background:#087f87}.right {background:#bf532a}
p {margin:8px 0 0}.hint {line-height:1.55}
@media(max-width:720px){
 header {padding:10px 14px} h1 {font-size:18px} header span {font-size:11px}
 main {display:flex;flex-direction:column;height:auto;min-height:0}
 #viewport {height:63vh;min-height:350px} aside {display:grid;grid-template-columns:1fr 1fr;gap:18px;padding:15px;border-left:0;border-top:1px solid #dce3e0;overflow:visible}
 section+section {margin:0;border:0;padding:0}.gesture {left:12px;bottom:4px;font-size:11px}
}
"""


def write_html(data, output):
    fig, indices = build_figure(data)
    plot = pio.to_html(fig, include_plotlyjs=True, full_html=False, div_id="rig",
                       default_width="100%", default_height="100%",
                       config=dict(displayModeBar=False, scrollZoom=True, responsive=True))
    poses = sorted(data["poses"], key=lambda p: p["frame"])
    default = data["default_frame"]
    options = "".join(
        f'<option value="{p["frame"]}"{" selected" if p["frame"] == default else ""}>'
        f'连拍第 {p["frame"]} 帧</option>' for p in poses
    )
    metrics = {p["frame"]: [float(p[k]) for k in ("distance_left_mm", "distance_right_mm", "joint_rms_px")]
               for p in poses}
    camera_names = {c["id"]: html.escape(c["label"]) for c in data["cameras"]}
    baseline = float(data["baseline_mm"])
    controls = f"""
<section><label for="frame">棋盘姿态</label><select id="frame">{options}</select>
<dl><dt>板心至左机</dt><dd id="left-distance"></dd><dt>板心至右机</dt><dd id="right-distance"></dd>
<dt>联合重投影 RMS</dt><dd id="rms"></dd></dl></section>
<section><h2>视角</h2><div class="buttons"><button id="reset">复位</button>
<button id="top">俯视 XY</button><button id="side">侧视 YZ</button></div>
<p class="hint">俯视沿左机光轴方向，侧视沿 X 轴。</p></section>
<section><h2>几何标记</h2>
<div class="key"><i class="dot"></i>{camera_names["left"]}</div>
<div class="key"><i class="dot right"></i>{camera_names["right"]}</div>
<p class="hint">圆点为光心。视锥四角对应原图四角，三角标记指向画面上缘，虚线箭头为光轴。</p>
<dl><dt>双机基线</dt><dd>{baseline:.1f} mm</dd></dl>
<p class="hint">棋盘为 9 × 12 格，印刷区 225 × 300 mm。A、B、C、D 为四个最外侧内角点，跨度 175 × 250 mm。第 1429 帧的 C 点靠近手柄接头。</p></section>
<section><h2>左机坐标系</h2><p class="hint">X 向画面右方，Y 向画面下方，Z 沿镜头向前。三轴采用相同比例。</p></section>
"""
    script = f"""
const graph = document.getElementById("rig");
const frameSelect = document.getElementById("frame");
const groups = {json.dumps(indices)};
const metrics = {json.dumps(metrics, allow_nan=False)};
const views = {json.dumps(dict(reset=RESET, top=TOP, side=SIDE))};
const originalAspect = {{...graph.layout.scene.aspectratio}};
function displayMetrics() {{
  const [left,right,rms] = metrics[frameSelect.value];
  document.getElementById("left-distance").textContent = left.toFixed(1)+" mm";
  document.getElementById("right-distance").textContent = right.toFixed(1)+" mm";
  document.getElementById("rms").textContent = rms.toFixed(2)+" px";
}}
frameSelect.addEventListener("change",() => {{
  const ids = [], visible = [];
  for (const [frame, traces] of Object.entries(groups)) {{
    for (const trace of traces) {{ ids.push(trace); visible.push(frame === frameSelect.value); }}
  }}
  Plotly.restyle(graph,{{visible}},ids);
  displayMetrics();
}});
for (const [button,view] of Object.entries(views)) {{
  document.getElementById(button).addEventListener("click",() => {{
    const changes = {{"scene.camera":{{...view,center:{{x:0,y:0,z:0}},projection:{{type:"orthographic"}}}}}};
    if (button === "reset") changes["scene.aspectratio"] = {{...originalAspect}};
    Plotly.relayout(graph,changes);
  }});
}}
displayMetrics();
"""
    document = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>双目相机与棋盘</title>
<style>{STYLE}</style></head><body><header><h1>双目相机与棋盘</h1><span>SUSTech · 2026-11-19</span></header>
<main><div id="viewport">{plot}<span class="hint gesture">拖动旋转 · 滚轮缩放</span></div>
<aside>{controls}</aside></main><script>{script}</script></body></html>"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", nargs="?", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--output", type=Path, help="Default: beside the geometry JSON.")
    args = parser.parse_args()
    output = args.output or args.geometry.with_name(OUTPUT_NAME)
    write_html(json.loads(args.geometry.read_text(encoding="utf-8-sig")), output)
    print(output)


if __name__ == "__main__":
    main()
