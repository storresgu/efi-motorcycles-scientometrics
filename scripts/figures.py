"""
Figures of the article, one function per figure. Every figure is drawn for its final printed
width (16.5 cm) so that text stays at 10-12 pt when inserted; files are 300 dpi PNG.

Usage:
    python scripts/figures.py
(run analysis.py and tree_of_science.py first)
"""
import json, re
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
PROC, RES, FIG = ROOT / "data" / "processed", ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

W = 6.5  # inches = printed width
# names given to the three branches after reading their documents (see article, section 4.6)
CLUSTER_NAMES = ["EFI vs carburettor emissions", "fuels and engine testing", "combustion and powertrain",
                 "ECU, control and data", "injection strategy"]
BRANCH_NAMES = ["Emissions and\nalternative fuels", "Methanol blends\nand testing", "Programmable ECU\nand ethanol"]
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11.5,
    "xtick.labelsize": 10.5, "ytick.labelsize": 10.5, "legend.fontsize": 10.5,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
})
BLUE, DARK, GREY, LIGHT, ACCENT = "#0047AB", "#1d2433", "#5F6773", "#C9D3E3", "#E07A1F"


def save(name):
    plt.savefig(FIG / name)
    plt.close()


def box(ax, x, y, w, h, text, fc="white", ec=DARK, fs=11, bold=False, tc=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal", color=tc or (DARK if fc == "white" else "white"))


def arrow(ax, a, b, c=DARK, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=c, lw=1.5, linestyle=ls))


def fig1_efi():
    """EFI architecture (conceptual figure)."""
    fig, ax = plt.subplots(figsize=(W, 4.3))
    ax.set_xlim(0, 100); ax.set_ylim(0, 64); ax.axis("off")
    box(ax, 1, 42, 18, 11, "Fuel tank", fs=10.5)
    box(ax, 1, 22, 18, 11, "Electric pump\nand filter", fs=10.5)
    box(ax, 22.5, 22, 17, 11, "Pressure\nregulator", fs=10.5)
    box(ax, 43, 42, 18, 11, "Throttle\nbody", fs=10.5)
    box(ax, 43, 22, 18, 11, "Injector", fc="#E3ECFA", ec=BLUE, tc=DARK, fs=10.5)
    box(ax, 64.5, 22, 17, 11, "Cylinder\n(spark plug)", fs=10.5)
    box(ax, 30, 1, 33, 11, "ECU (electronic\ncontrol unit)", fc=BLUE, ec=BLUE, bold=True, fs=10.5)
    box(ax, 67, 1, 32, 11, "Diagnostic connector\n→ scan tool (DTC)", fc="#E5F4EC", ec="#2E7D5B", tc=DARK, fs=10.5)
    ax.add_patch(FancyBboxPatch((85, 18), 14, 40, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec=BLUE, lw=1.3))
    ax.text(92, 54.5, "Sensors", ha="center", fontsize=11.5, weight="bold", color=BLUE)
    for k, s in enumerate(["TPS", "MAP / IAT", "ECT", "O₂ (λ)", "CKP"]):
        ax.text(92, 48 - 6.5 * k, s, ha="center", fontsize=11, color=BLUE)
    for a, b in [((9.5, 42), (9.5, 33.4)), ((19, 27.5), (22.5, 27.5)), ((39.5, 27.5), (43, 27.5)),
                 ((61, 27.5), (64.5, 27.5)), ((52, 42), (52, 33.4)), ((46, 12.4), (49, 22)), ((60, 12.4), (70, 22)),
                 ((63, 6.5), (67, 6.5))]:
        arrow(ax, a, b)
    arrow(ax, (88, 17.6), (63.5, 9), c=BLUE, ls=(0, (4, 3)))
    ax.text(0, 60, "Solid lines: fuel and actuator commands · Dashed line: sensor signals to the ECU",
            fontsize=10, color=GREY)
    save("fig1_efi_architecture.png")


def fig2_method(res, tos, n_raw):
    """Methodological workflow (Scopus -> screening -> Python -> Tree of Science)."""
    p = res["performance"]
    fig, ax = plt.subplots(figsize=(W, 5.6))
    ax.set_xlim(0, 104); ax.set_ylim(0, 86); ax.axis("off")
    steps = [("1. Search in Scopus", f"TITLE-ABS-KEY · 2016–2025 · English\narticles, conference papers, reviews: {n_raw}"),
             ("2. Export and screening", f"CSV, all fields and cited references\n{n_raw - p['n']} off-topic record removed: {p['n']} left"),
             ("3. Processing in Python", "Indicators · co-authorship and keyword\nco-occurrence networks (Louvain)"),
             ("4. Tree of Science", f"Citation network: {tos.get('nodes', 0):,} nodes, {tos.get('edges', 0):,} links\n"
                                    "root · trunk · branches · leaves")]
    for i, (tt, d) in enumerate(steps):
        y = 70 - i * 16
        ax.add_patch(FancyBboxPatch((3, y), 62, 12.5, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec=BLUE, lw=1.4))
        ax.text(6, y + 9.2, tt, fontsize=12, weight="bold", color=BLUE)
        ax.text(6, y + 4.0, d, fontsize=10.5, color=DARK, va="center")
        if i < 3:
            arrow(ax, (34, y - 0.3), (34, y - 3.2))
    ax.add_patch(FancyBboxPatch((69, 22), 34, 60.5, boxstyle="round,pad=0.3,rounding_size=1.2", fc="#EEF3FB", ec=GREY, lw=1.1))
    ax.text(86, 78, "Outputs", ha="center", fontsize=12, weight="bold", color=DARK)
    for k, s in enumerate(["Growth and impact", "Sources (Bradford)", "Countries and\ncollaboration",
                           "Authors and\nnetwork roles", "Thematic clusters", "Diagnostic share"]):
        ax.text(71.5, 71.5 - 8.6 * k, "• " + s, fontsize=10.5, color=DARK, va="top")
    ax.add_patch(FancyBboxPatch((3, 4), 100, 10, boxstyle="round,pad=0.3,rounding_size=1.2", fc=BLUE, ec=BLUE))
    ax.text(53, 9, "5. Interpretation: research gaps for EFI diagnostics in Colombia", ha="center",
            va="center", fontsize=11.5, color="white", weight="bold")
    arrow(ax, (34, 21.7), (34, 14.6))
    save("fig2_workflow.png")


def fig3_production():
    """Annual output and citations (bars + line, as in the course example)."""
    a = pd.read_csv(PROC / "annual.csv")
    fig, ax = plt.subplots(figsize=(W, 3.9))
    ax.bar(a.year, a.documents, color=BLUE, width=0.75, label="Documents")
    ax.set_xlabel("Publication year"); ax.set_ylabel("Documents per year")
    step = 2 if len(a) > 12 else 1
    ax.set_xticks(a.year[::step]); ax.tick_params(axis="x", rotation=45)
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
    ax2.plot(a.year, a.citations, color=ACCENT, lw=2.2, marker="o", ms=4.5, label="Citations received")
    ax2.set_ylabel("Citations (Scopus)")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    save("fig3_annual_output_citations.png")


def fig4_countries(res):
    """Countries (full counting) with Latin America highlighted."""
    c = pd.read_csv(PROC / "countries.csv").head(15).iloc[::-1]
    latam = set(res["geography"]["latam"])
    fig, ax = plt.subplots(figsize=(W, 4.6))
    colors = [ACCENT if n in latam else BLUE for n in c.country]
    ax.barh(c.country, c.documents, color=colors, height=0.7)
    for y, v in enumerate(c.documents):
        ax.text(v + max(c.documents) * 0.01, y, str(v), va="center", fontsize=10.5)
    ax.set_xlabel("Documents (full counting of affiliations)")
    note = "Orange: Latin America" if latam else ""
    note += f"\nColombia: {res['geography']['colombia']} documents"
    ax.text(0.98, 0.04, note.strip(), transform=ax.transAxes, ha="right", fontsize=10.5, color=ACCENT)
    save("fig4_countries.png")


def fig5_coauthorship(res):
    """Main component of the co-authorship network, coloured by Louvain community;
    the most productive author of each community is named."""
    G = nx.read_graphml(PROC / "coauthorship_main_component.graphml")
    comms = sorted(nx.community.louvain_communities(G, weight="weight", seed=42), key=len, reverse=True)
    palette = [BLUE, ACCENT, "#2E7D5B", "#8E44AD", "#C0392B", "#7F8C8D"]
    col = {n: palette[i % len(palette)] for i, c in enumerate(comms) for n in c}
    pos = nx.kamada_kawai_layout(G)
    deg = dict(G.degree())
    fig, ax = plt.subplots(figsize=(W, 4.6)); ax.axis("off")
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.35, width=0.8, edge_color=GREY)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=[col[n] for n in G], node_size=[40 + 22 * deg[n] for n in G],
                           linewidths=0.5, edgecolors="white")
    xs = [p[0] for p in pos.values()]; ys = [p[1] for p in pos.values()]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    leads = [(max(c, key=lambda n: (deg[n], n)), i) for i, c in enumerate(comms[:4])]
    leads.sort(key=lambda li: -pos[li[0]][1])
    slots = np.linspace(y1, y0, len(leads))
    for (lead, i), ty in zip(leads, slots):
        x, y = pos[lead]
        ax.annotate(lead, (x, y), (x1 + 0.25, ty), fontsize=11, weight="bold", ha="left", va="center",
                    color=palette[i % len(palette)], arrowprops=dict(arrowstyle="-", color=palette[i % len(palette)], lw=0.9, alpha=0.8))
    handles = [plt.Line2D([], [], marker="o", ls="", color=palette[i], ms=9, label=f"Community {i + 1} ({len(c)})")
               for i, c in enumerate(comms)]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=len(comms), frameon=False)
    ax.set_xlim(x0 - 0.3, x1 + 1.1); ax.set_ylim(y0 - 0.15, y1 + 0.15)
    save("fig5_coauthorship_network.png")


def fig6_keywords(res):
    """Thematic clusters of the keyword co-occurrence network (Louvain, terms with frequency >= 4):
    one panel per cluster, bars = number of documents using the term. The full network is in
    data/processed/keyword_cooccurrence.graphml (open it in Gephi or VOSviewer)."""
    G = nx.read_graphml(PROC / "keyword_cooccurrence.graphml")
    clusters = [c for c in res["keywords"]["clusters"] if len(c) >= 3][:6]
    palette = [BLUE, ACCENT, "#2E7D5B", "#8E44AD", "#C0392B", GREY]
    fig, axes = plt.subplots(3, 2, figsize=(W, 7.6))
    vmax = max(int(G.nodes[k]["freq"]) for c in clusters for k in c)
    for i, ax in enumerate(axes.flat):
        if i >= len(clusters):
            ax.axis("off"); continue
        terms = clusters[i][:6][::-1]
        vals = [int(G.nodes[k]["freq"]) for k in terms]
        ax.barh(terms, vals, color=palette[i], height=0.65)
        for y, v in enumerate(vals):
            ax.text(v + vmax * 0.02, y, str(v), va="center", fontsize=10)
        ax.set_xlim(0, vmax * 1.18)
        ax.set_title(f"Cluster {i + 1}: {CLUSTER_NAMES[i] if i < len(CLUSTER_NAMES) else ''}", fontsize=11,
                     loc="left", color=palette[i], weight="bold")
        ax.tick_params(axis="y", labelsize=10); ax.tick_params(axis="x", labelsize=9.5)
    fig.supxlabel("Documents using the keyword (author + index keywords)", fontsize=10.5)
    fig.tight_layout()
    save("fig6_keyword_clusters.png")


def short(label):
    """'Heywood J.B. (1988). Title' -> 'Heywood (1988)'"""
    m = re.match(r"\s*([^\s(]+)[^(]*\((\d{4})\)", label)
    return f"{m.group(1)} ({m.group(2)})" if m else label[:20]


def fig7_tree(tos, names):
    """Tree of Science: root, trunk, branches and leaves, with the leading documents of each part."""
    fig, ax = plt.subplots(figsize=(W, 6.4)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    br = tos.get("branches", [])
    cols = [BLUE, ACCENT, "#2E7D5B"]
    for i, b in enumerate(br[:3]):
        x = 2 + i * 33
        ax.add_patch(FancyBboxPatch((x, 62), 30, 36, boxstyle="round,pad=0.3,rounding_size=2", fc=cols[i], ec=cols[i], alpha=0.12))
        ax.text(x + 15, 93.5, f"Branch {i + 1}", ha="center", fontsize=12, weight="bold", color=cols[i])
        ax.text(x + 15, 87.3, names[i] if i < len(names) else "", ha="center", va="center", fontsize=10, color=DARK, style="italic")
        ax.text(x + 15, 81.2, f"{b['corpus_docs']} docs · mean year {b['mean_year']:.0f}", ha="center", fontsize=9.5, color=GREY)
        ax.text(x + 1.5, 78.5, "\n".join("• " + (k if len(k) <= 24 else k[:23] + "…") for k in b["keywords"][:4]),
                fontsize=9.5, va="top", color=DARK)
        arrow(ax, (x + 15, 61.5), (50, 55), c=cols[i])
    ax.add_patch(FancyBboxPatch((28, 32), 44, 22.5, boxstyle="round,pad=0.3,rounding_size=2", fc="#8B5A2B", ec="#8B5A2B"))
    ax.text(50, 50.5, "Trunk (structural documents)", ha="center", fontsize=11.5, weight="bold", color="white")
    ax.text(50, 42.5, "\n".join(short(x["label"]) for x in tos["trunk"][:4]), ha="center", va="center", fontsize=10, color="white")
    ax.add_patch(FancyBboxPatch((20, 2), 60, 22, boxstyle="round,pad=0.3,rounding_size=2", fc="#D9822B", ec="#D9822B"))
    ax.text(50, 20, "Root (classic references)", ha="center", fontsize=11.5, weight="bold", color="white")
    ax.text(50, 11.5, "\n".join(f"{short(x['label'])} · cited by {x['in_degree']}" for x in tos["root"][:4]),
            ha="center", va="center", fontsize=10, color="white")
    arrow(ax, (50, 24.4), (50, 31.6))
    ax.text(99, 44, f"Leaves:\n{tos.get('n_leaves', 0)} recent\ndocuments", ha="right", fontsize=10.5, color="#2E7D5B")
    save("fig7_tree_of_science.png")


def fig8_diagnostics():
    """Share of documents dealing with diagnosis, faults or maintenance."""
    a = pd.read_csv(PROC / "annual.csv")
    a["rest"] = a.documents - a.diagnostic_documents
    fig, ax = plt.subplots(figsize=(W, 3.6))
    ax.bar(a.year, a.rest, color=LIGHT, width=0.75, label="Other EFI topics")
    ax.bar(a.year, a.diagnostic_documents, bottom=a.rest, color=ACCENT, width=0.75, label="Diagnosis, faults or maintenance")
    ax.set_xlabel("Publication year"); ax.set_ylabel("Documents")
    step = 2 if len(a) > 12 else 1
    ax.set_xticks(a.year[::step]); ax.tick_params(axis="x", rotation=45)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save("fig8_diagnostic_share.png")


def main():
    res = json.load(open(RES / "results.json"))
    tos = json.load(open(RES / "tree_of_science.json"))
    n_raw = res["performance"]["n"] + len(res["performance"].get("excluded", {}))
    fig1_efi(); fig2_method(res, tos, n_raw); fig3_production(); fig4_countries(res)
    fig5_coauthorship(res); fig6_keywords(res); fig7_tree(tos, BRANCH_NAMES); fig8_diagnostics()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
