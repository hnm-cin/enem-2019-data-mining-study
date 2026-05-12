"""
Generate navigable HTML decision trees for the ENEM 2019 analysis.

The static PNG trees generated in the notebook are useful for reports, but they
are poor for inspection. This script trains the same presentation trees and
exports standalone HTML files with collapsible nodes, zoom, pan, search, and a
detail panel.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, _tree


INPUT_PATH = Path("enem_2019_filtrado_reduzido_final.csv")
OUTPUT_DIR = Path("interactive_trees")
SAMPLE_SIZE = 1_000_000
RANDOM_STATE = 42
CLASS_NAMES = ["Baixo desempenho", "Alto desempenho"]

FEATURE_COLUMNS = [
    "ATRASO_ESCOLAR",
    "STATUS_EDUCACIONAL",
    "ESCOLARIDADE_PAI_NIVEL",
    "ESCOLARIDADE_MAE_NIVEL",
    "OCUPACAO_PAI_NIVEL",
    "OCUPACAO_MAE_NIVEL",
    "PAIS_ESCOLARIDADE_MAX",
    "PAIS_OCUPACAO_MAX",
    "PAIS_INFO_DESCONHECIDA",
    "BENS_SCORE",
    "DESEQUILIBRIO_NOTAS_OBJETIVAS",
    "RENDA_FAMILIAR_PER_CAPITA",
    "MORADIA_ALTO_PADRAO",
]


def _clean_float(value: float | np.floating) -> float:
    if np.isnan(value) or np.isinf(value):
        return 0.0
    return float(value)


def tree_to_dict(
    model: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
    title: str,
    subtitle: str,
) -> dict[str, Any]:
    tree = model.tree_
    total_samples = int(tree.n_node_samples[0])

    def node_to_dict(node_id: int, depth: int, parent_rule: str = "Raiz") -> dict[str, Any]:
        values_raw = tree.value[node_id][0]
        values = (values_raw / values_raw.sum() * tree.n_node_samples[node_id]).round()
        values = values.astype(int)
        samples = int(tree.n_node_samples[node_id])
        class_id = int(np.argmax(values))
        class_total = int(values.sum()) or 1
        feature_id = int(tree.feature[node_id])
        threshold = _clean_float(tree.threshold[node_id])
        is_leaf = feature_id == _tree.TREE_UNDEFINED

        result: dict[str, Any] = {
            "id": int(node_id),
            "depth": depth,
            "name": f"Nó {node_id}",
            "parent_rule": parent_rule,
            "is_leaf": is_leaf,
            "feature": None if is_leaf else feature_names[feature_id],
            "threshold": None if is_leaf else threshold,
            "rule": "Folha" if is_leaf else f"{feature_names[feature_id]} <= {threshold:.3f}",
            "samples": samples,
            "percent_total": samples / total_samples * 100,
            "gini": _clean_float(tree.impurity[node_id]),
            "class_name": class_names[class_id],
            "class_counts": {
                class_names[i]: int(values[i]) for i in range(len(class_names))
            },
            "class_percent": {
                class_names[i]: float(values[i] / class_total * 100)
                for i in range(len(class_names))
            },
        }

        if not is_leaf:
            left = int(tree.children_left[node_id])
            right = int(tree.children_right[node_id])
            feature = feature_names[feature_id]
            result["children"] = [
                node_to_dict(left, depth + 1, f"{feature} <= {threshold:.3f}"),
                node_to_dict(right, depth + 1, f"{feature} > {threshold:.3f}"),
            ]

        return result

    return {
        "title": title,
        "subtitle": subtitle,
        "class_names": class_names,
        "root": node_to_dict(0, 0),
    }


HTML_TEMPLATE = """<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{
  --bg: #f6f8fb;
  --panel: #ffffff;
  --ink: #1f2937;
  --muted: #64748b;
  --line: #94a3b8;
  --blue: #2563eb;
  --green: #15803d;
  --orange: #b45309;
  --red: #b91c1c;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  font: 14px/1.35 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  color: var(--ink);
  background: var(--bg);
}}
.app {{
  height: 100vh;
  display: grid;
  grid-template-rows: auto 1fr;
}}
header {{
  background: var(--panel);
  border-bottom: 1px solid #dbe3ef;
  padding: 12px 16px;
  display: flex;
  align-items: center;
  gap: 16px;
}}
h1 {{
  font-size: 17px;
  margin: 0;
  white-space: nowrap;
}}
.subtitle {{
  color: var(--muted);
  font-size: 12px;
  margin-top: 2px;
}}
.controls {{
  margin-left: auto;
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  justify-content: flex-end;
}}
button, input {{
  border: 1px solid #cbd5e1;
  background: white;
  color: var(--ink);
  border-radius: 6px;
  padding: 7px 10px;
  font: inherit;
}}
button {{
  cursor: pointer;
}}
button:hover {{
  border-color: var(--blue);
}}
input {{
  width: 230px;
}}
.main {{
  min-height: 0;
  display: grid;
  grid-template-columns: minmax(0, 1fr) 340px;
}}
.stage {{
  min-width: 0;
  min-height: 0;
  position: relative;
  overflow: hidden;
  background:
    linear-gradient(#eef2f7 1px, transparent 1px),
    linear-gradient(90deg, #eef2f7 1px, transparent 1px);
  background-size: 28px 28px;
}}
#treeSvg {{
  width: 100%;
  height: 100%;
  display: block;
  cursor: grab;
}}
#treeSvg.dragging {{
  cursor: grabbing;
}}
.link {{
  fill: none;
  stroke: var(--line);
  stroke-width: 1.6;
}}
.node rect {{
  fill: white;
  stroke: #334155;
  stroke-width: 1.1;
  rx: 6;
}}
.node.leaf rect {{
  stroke: var(--green);
}}
.node.collapsed rect {{
  stroke: var(--orange);
  stroke-width: 2;
}}
.node.match rect {{
  stroke: var(--red);
  stroke-width: 3;
}}
.node.selected rect {{
  stroke: var(--blue);
  stroke-width: 3;
}}
.node text {{
  font-size: 12px;
  dominant-baseline: hanging;
  pointer-events: none;
}}
.node .small {{
  fill: var(--muted);
  font-size: 11px;
}}
.node .class-high {{
  fill: var(--green);
  font-weight: 700;
}}
.node .class-low {{
  fill: var(--red);
  font-weight: 700;
}}
.side {{
  min-height: 0;
  overflow: auto;
  background: var(--panel);
  border-left: 1px solid #dbe3ef;
  padding: 16px;
}}
.side h2 {{
  font-size: 15px;
  margin: 0 0 10px;
}}
.metric {{
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 8px;
  border-top: 1px solid #edf2f7;
  padding: 8px 0;
}}
.metric span:first-child {{
  color: var(--muted);
}}
.hint {{
  position: absolute;
  left: 12px;
  bottom: 12px;
  background: rgba(255,255,255,.92);
  border: 1px solid #dbe3ef;
  border-radius: 6px;
  padding: 8px 10px;
  color: var(--muted);
  font-size: 12px;
}}
.legend {{
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
  color: var(--muted);
  font-size: 12px;
  margin-top: 8px;
}}
.pill {{
  border: 1px solid #dbe3ef;
  border-radius: 999px;
  padding: 3px 8px;
  background: #f8fafc;
}}
@media (max-width: 900px) {{
  .main {{ grid-template-columns: 1fr; grid-template-rows: minmax(440px, 1fr) auto; }}
  .side {{ border-left: 0; border-top: 1px solid #dbe3ef; max-height: 42vh; }}
  header {{ align-items: flex-start; flex-direction: column; }}
  .controls {{ margin-left: 0; justify-content: flex-start; }}
}}
</style>
</head>
<body>
<div class="app">
  <header>
    <div>
      <h1>{title}</h1>
      <div class="subtitle">{subtitle}</div>
      <div class="legend">
        <span class="pill">Clique no nó: detalhes</span>
        <span class="pill">Duplo clique: expandir/recolher</span>
        <span class="pill">Arraste: pan</span>
        <span class="pill">Scroll: zoom</span>
      </div>
    </div>
    <div class="controls">
      <input id="search" type="search" placeholder="Buscar variável ou classe">
      <button id="expandAll">Expandir</button>
      <button id="collapseAll">Recolher</button>
      <button id="resetView">Centralizar</button>
    </div>
  </header>
  <main class="main">
    <section class="stage">
      <svg id="treeSvg" role="img" aria-label="Árvore de decisão navegável"></svg>
      <div class="hint">Navegação local, sem internet e sem dependências externas.</div>
    </section>
    <aside class="side">
      <h2>Detalhes do Nó</h2>
      <div id="details"></div>
    </aside>
  </main>
</div>
<script>
const treeData = {tree_json};
const svg = document.getElementById("treeSvg");
const search = document.getElementById("search");
const details = document.getElementById("details");
const NS = "http://www.w3.org/2000/svg";
const NODE_W = 245;
const NODE_H = 106;
const X_GAP = 34;
const Y_GAP = 88;
let selectedId = 0;
let transform = {{x: 40, y: 40, scale: 1}};
let collapsed = new Set();
let matches = new Set();
let dragging = false;
let dragStart = null;

function visibleChildren(node) {{
  if (collapsed.has(node.id)) return [];
  return node.children || [];
}}

function walk(node, fn) {{
  fn(node);
  (node.children || []).forEach(child => walk(child, fn));
}}

function visibleWalk(node, fn) {{
  fn(node);
  visibleChildren(node).forEach(child => visibleWalk(child, fn));
}}

function layout(root) {{
  let leafIndex = 0;
  function place(node, depth) {{
    const children = visibleChildren(node);
    node.depthVisible = depth;
    if (!children.length) {{
      node.x = leafIndex * (NODE_W + X_GAP);
      leafIndex++;
    }} else {{
      children.forEach(child => place(child, depth + 1));
      node.x = (children[0].x + children[children.length - 1].x) / 2;
    }}
    node.y = depth * (NODE_H + Y_GAP);
  }}
  place(root, 0);
}}

function collectVisible(root) {{
  const nodes = [];
  const links = [];
  visibleWalk(root, node => {{
    nodes.push(node);
    visibleChildren(node).forEach(child => links.push([node, child]));
  }});
  return {{nodes, links}};
}}

function make(tag, attrs = {{}}, text = "") {{
  const el = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  if (text) el.textContent = text;
  return el;
}}

function linkPath(a, b) {{
  const x1 = a.x + NODE_W / 2;
  const y1 = a.y + NODE_H;
  const x2 = b.x + NODE_W / 2;
  const y2 = b.y;
  const mid = (y1 + y2) / 2;
  return `M ${{x1}} ${{y1}} C ${{x1}} ${{mid}}, ${{x2}} ${{mid}}, ${{x2}} ${{y2}}`;
}}

function addText(group, x, y, value, cls = "") {{
  const text = make("text", {{x, y, class: cls}}, value);
  group.appendChild(text);
}}

function nodeSummary(node) {{
  const high = node.class_percent["Alto desempenho"] || 0;
  const low = node.class_percent["Baixo desempenho"] || 0;
  const signalClass = high >= low ? "class-high" : "class-low";
  return {{high, low, signalClass}};
}}

function render() {{
  layout(treeData.root);
  const {{nodes, links}} = collectVisible(treeData.root);
  svg.innerHTML = "";
  const viewport = make("g", {{transform: `translate(${{transform.x}},${{transform.y}}) scale(${{transform.scale}})`}});
  svg.appendChild(viewport);

  for (const [a, b] of links) {{
    viewport.appendChild(make("path", {{class: "link", d: linkPath(a, b)}}));
  }}

  for (const node of nodes) {{
    const groupClasses = [
      "node",
      node.is_leaf ? "leaf" : "",
      collapsed.has(node.id) ? "collapsed" : "",
      matches.has(node.id) ? "match" : "",
      selectedId === node.id ? "selected" : "",
    ].filter(Boolean).join(" ");

    const g = make("g", {{class: groupClasses, transform: `translate(${{node.x}},${{node.y}})`}});
    const rect = make("rect", {{width: NODE_W, height: NODE_H}});
    g.appendChild(rect);

    const {{high, low, signalClass}} = nodeSummary(node);
    addText(g, 10, 9, node.is_leaf ? `Folha · Nó ${{node.id}}` : `Nó ${{node.id}}`);
    addText(g, 10, 28, node.rule.length > 34 ? node.rule.slice(0, 33) + "..." : node.rule);
    addText(g, 10, 48, `${{node.samples.toLocaleString("pt-BR")}} amostras · ${{node.percent_total.toFixed(1)}}%`, "small");
    addText(g, 10, 66, `${{node.class_name}}`, signalClass);
    addText(g, 10, 84, `Alto: ${{high.toFixed(1)}}% · Baixo: ${{low.toFixed(1)}}% · gini ${{node.gini.toFixed(3)}}`, "small");

    g.addEventListener("click", evt => {{
      evt.stopPropagation();
      selectedId = node.id;
      showDetails(node);
      render();
    }});
    g.addEventListener("dblclick", evt => {{
      evt.stopPropagation();
      if (node.children && node.children.length) {{
        collapsed.has(node.id) ? collapsed.delete(node.id) : collapsed.add(node.id);
        selectedId = node.id;
        showDetails(node);
        render();
      }}
    }});
    viewport.appendChild(g);
  }}
}}

function findById(id) {{
  let found = null;
  walk(treeData.root, node => {{ if (node.id === id) found = node; }});
  return found;
}}

function showDetails(node) {{
  const rows = [
    ["Nó", node.id],
    ["Regra do nó", node.rule],
    ["Ramo de entrada", node.parent_rule],
    ["Classe predominante", node.class_name],
    ["Amostras", node.samples.toLocaleString("pt-BR")],
    ["% da base de treino", node.percent_total.toFixed(2) + "%"],
    ["Gini", node.gini.toFixed(4)],
    ["Baixo desempenho", `${{node.class_counts["Baixo desempenho"].toLocaleString("pt-BR")}} (${{node.class_percent["Baixo desempenho"].toFixed(2)}}%)`],
    ["Alto desempenho", `${{node.class_counts["Alto desempenho"].toLocaleString("pt-BR")}} (${{node.class_percent["Alto desempenho"].toFixed(2)}}%)`],
  ];
  details.innerHTML = rows.map(([k, v]) => `
    <div class="metric"><span>${{k}}</span><strong>${{v}}</strong></div>
  `).join("");
}}

function fitView() {{
  layout(treeData.root);
  const {{nodes}} = collectVisible(treeData.root);
  const maxX = Math.max(...nodes.map(n => n.x + NODE_W), NODE_W);
  const maxY = Math.max(...nodes.map(n => n.y + NODE_H), NODE_H);
  const box = svg.getBoundingClientRect();
  const scale = Math.max(0.2, Math.min(1.15, Math.min((box.width - 60) / maxX, (box.height - 60) / maxY)));
  transform = {{x: 30, y: 30, scale}};
  render();
}}

function updateSearch() {{
  matches.clear();
  const q = search.value.trim().toLowerCase();
  if (q) {{
    walk(treeData.root, node => {{
      const haystack = [node.rule, node.feature || "", node.class_name, node.parent_rule].join(" ").toLowerCase();
      if (haystack.includes(q)) matches.add(node.id);
    }});
  }}
  render();
}}

document.getElementById("expandAll").addEventListener("click", () => {{
  collapsed.clear();
  fitView();
}});
document.getElementById("collapseAll").addEventListener("click", () => {{
  collapsed.clear();
  walk(treeData.root, node => {{
    if (node.children && node.depth >= 1) collapsed.add(node.id);
  }});
  fitView();
}});
document.getElementById("resetView").addEventListener("click", fitView);
search.addEventListener("input", updateSearch);

svg.addEventListener("wheel", evt => {{
  evt.preventDefault();
  const rect = svg.getBoundingClientRect();
  const mx = evt.clientX - rect.left;
  const my = evt.clientY - rect.top;
  const oldScale = transform.scale;
  const nextScale = Math.max(0.18, Math.min(2.4, oldScale * (evt.deltaY < 0 ? 1.1 : 0.9)));
  transform.x = mx - (mx - transform.x) * (nextScale / oldScale);
  transform.y = my - (my - transform.y) * (nextScale / oldScale);
  transform.scale = nextScale;
  render();
}});

svg.addEventListener("pointerdown", evt => {{
  dragging = true;
  dragStart = {{x: evt.clientX - transform.x, y: evt.clientY - transform.y}};
  svg.classList.add("dragging");
  svg.setPointerCapture(evt.pointerId);
}});
svg.addEventListener("pointermove", evt => {{
  if (!dragging) return;
  transform.x = evt.clientX - dragStart.x;
  transform.y = evt.clientY - dragStart.y;
  render();
}});
svg.addEventListener("pointerup", evt => {{
  dragging = false;
  svg.classList.remove("dragging");
  svg.releasePointerCapture(evt.pointerId);
}});

showDetails(treeData.root);
fitView();
window.addEventListener("resize", fitView);
</script>
</body>
</html>
"""


def write_interactive_tree(tree_data: dict[str, Any], output_path: Path) -> None:
    html = HTML_TEMPLATE.format(
        title=escape(tree_data["title"]),
        subtitle=escape(tree_data["subtitle"]),
        tree_json=json.dumps(tree_data, ensure_ascii=False),
    )
    output_path.write_text(html, encoding="utf-8")


def load_training_data() -> tuple[pd.DataFrame, pd.Series]:
    columns = FEATURE_COLUMNS + ["ALTO_DESEMPENHO"]
    df = pd.read_csv(INPUT_PATH, usecols=columns)
    df = df.dropna()

    sample_size = min(SAMPLE_SIZE, len(df))
    df = df.sample(n=sample_size, random_state=RANDOM_STATE)

    return df[FEATURE_COLUMNS], df["ALTO_DESEMPENHO"]


def build_trees() -> list[tuple[str, DecisionTreeClassifier, str]]:
    X, y = load_training_data()
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    logistic_regression = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    logistic_regression.fit(X_train, y_train)

    surrogate_tree = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)
    surrogate_tree.fit(X_train, logistic_regression.predict(X_train))

    decision_tree = DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=500,
        random_state=RANDOM_STATE,
    )
    decision_tree.fit(X_train, y_train)

    return [
        (
            "logistic_regression_tree_interactive",
            surrogate_tree,
            "Árvore substituta da regressão logística. O alvo da árvore é a predição do modelo linear.",
        ),
        (
            "arvore_enem_academico_interactive",
            decision_tree,
            "Árvore de decisão direta para ALTO_DESEMPENHO no ENEM 2019.",
        ),
    ]


def write_index(files: list[Path]) -> None:
    links = "\n".join(
        f'<li><a href="{escape(path.name)}">{escape(path.stem)}</a></li>' for path in files
    )
    index = f"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Árvores Navegáveis - ENEM 2019</title>
<style>
body {{ font: 16px/1.45 system-ui, sans-serif; margin: 40px; color: #1f2937; }}
a {{ color: #2563eb; }}
li {{ margin: 10px 0; }}
</style>
</head>
<body>
<h1>Árvores Navegáveis - ENEM 2019</h1>
<p>Arquivos HTML locais, sem dependências externas.</p>
<ul>
{links}
</ul>
</body>
</html>
"""
    (OUTPUT_DIR / "index.html").write_text(index, encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    output_files: list[Path] = []

    for file_stem, model, subtitle in build_trees():
        tree_data = tree_to_dict(
            model=model,
            feature_names=FEATURE_COLUMNS,
            class_names=CLASS_NAMES,
            title=file_stem.replace("_", " ").title(),
            subtitle=subtitle,
        )
        output_path = OUTPUT_DIR / f"{file_stem}.html"
        write_interactive_tree(tree_data, output_path)
        output_files.append(output_path)
        print(f"Generated {output_path}")

    write_index(output_files)
    print(f"Generated {OUTPUT_DIR / 'index.html'}")


if __name__ == "__main__":
    main()
