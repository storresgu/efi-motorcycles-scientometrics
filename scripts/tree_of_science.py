"""
Tree of Science (ToS) from the Scopus export, following the SAP logic of Robledo et al. (2022):
root   = classic references (cited, cite nothing inside the network), ranked by in-degree
trunk  = structural documents on the paths between roots and leaves, ranked by SAP
leaves = recent documents (not cited inside the network), ranked by the roots they reach
branches = communities of the citation network (Louvain), described by author keywords

Usage:
    python scripts/tree_of_science.py data/raw/scopus.csv
The web tool https://www.treeofscience.org (used in the course) gives an equivalent tree;
this script makes the result reproducible.
"""
import json, re, sys
from collections import Counter
from pathlib import Path

import pandas as pd
import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import load, norm, split, split_references, AUTH, KW_STOP, DIAG_PATTERN, ROOT, PROC, RES  # noqa: E402

AUTHOR_TOKEN = re.compile(r"^([A-Z][\w'\-]+(?: [A-Z][\w'\-]+)*) (?:[A-Z]\.(?:-?[A-Z]\.)*)+$|^Et al\.?$", re.U)
YEAR = re.compile(r"\((\d{4})\)\s*$")


def ref_key(ref):
    """'Tanaka M.; Arai D., Title, Source, pp. 9-17, (2011)' -> key 'tanaka|2011|title...'"""
    ref = ref.strip()
    m = YEAR.search(ref)
    if not m:
        return None, None
    year = m.group(1)
    parts = [p.strip() for p in ref.split(",")]
    if len(parts) < 2:
        return None, None
    authors = [a.strip() for a in parts[0].split(";")]
    if AUTH.match(authors[0]) and len(parts) > 2:
        surname, title = norm(authors[0].split(" ")[0]), parts[1]
    else:                                   # no author (organisation or untitled)
        surname, title = "anon", parts[0]
    label = f"{authors[0] if surname != 'anon' else ''} ({year}). {title[:90]}".strip()
    return f"{surname}|{year}|{norm(title)[:40]}", label


def doc_key(row):
    au = split(row.get("Authors", ""))
    surname = norm(au[0].split(" ")[0]) if au else "anon"
    return f"{surname}|{row['Year']}|{norm(row['Title'])[:40]}"


def build(df):
    """Citation network. With the merged Scopus + WoS corpus (merge.py) the shared keys
    doc_key / ref_keys are used; with a single Scopus file the references are parsed here."""
    merged = "ref_keys" in df.columns
    labels = {}
    if merged and (PROC / "reference_labels.csv").exists():
        labels = pd.read_csv(PROC / "reference_labels.csv", index_col=0)["label"].to_dict()
    G = nx.DiGraph()
    for _, r in df.iterrows():
        k = r.doc_key if merged else doc_key(r)
        au = split(r.get("Authors", ""))
        G.add_node(k, label=f"{au[0] if au else ''} ({r.Year}). {str(r.Title)[:90]}",
                   in_corpus=True, year=int(r.Year), cites=int(r["Cited by"]), kw=";".join(r.kw))
    for _, r in df.iterrows():
        src = r.doc_key if merged else doc_key(r)
        if merged:
            pairs = [(k, labels.get(k, k)) for k in split(r.get("ref_keys", ""))]
        else:
            pairs = [ref_key(ref) for ref in split_references(r.get("References", ""))]
        for k, label in pairs:
            if not k or k == src:
                continue
            if k not in G:
                yr = k.split("|")[1]
                G.add_node(k, label=str(label), in_corpus=False, year=int(yr) if yr.isdigit() else 0, cites=0, kw="")
            G.add_edge(src, k)
    return G


def tree(G):
    drop = [n for n in G if G.in_degree(n) == 1 and G.out_degree(n) == 0]
    G.remove_nodes_from(drop)
    if G.number_of_nodes() == 0:
        return G, {}
    giant = max(nx.weakly_connected_components(G), key=len)
    G = G.subgraph(giant).copy()
    roots = [n for n in G if G.out_degree(n) == 0]
    leaves = [n for n in G if G.in_degree(n) == 0]
    root_set, leaf_set = set(roots), set(leaves)
    sap_down = {n: len(nx.descendants(G, n) & root_set) for n in G}
    sap_up = {n: len(nx.ancestors(G, n) & leaf_set) for n in G}
    root_rank = sorted(roots, key=lambda n: (-G.in_degree(n), -G.nodes[n]["year"]))[:10]
    trunk_cand = [n for n in G if G.in_degree(n) > 0 and G.out_degree(n) > 0]
    trunk_rank = sorted(trunk_cand, key=lambda n: -(sap_down[n] * sap_up[n]))[:10]
    leaf_rank = sorted(leaves, key=lambda n: (-sap_down[n], -G.nodes[n]["year"]))[:60]
    U = G.to_undirected()
    comms = sorted(nx.community.louvain_communities(U, seed=42), key=len, reverse=True)[:3]
    branches = []
    for c in comms:
        docs = [n for n in c if G.nodes[n]["in_corpus"]]
        kw = Counter(k for n in sorted(docs) for k in G.nodes[n]["kw"].split(";") if k and k not in KW_STOP)
        top = sorted(docs, key=lambda n: (-G.nodes[n]["year"], -G.nodes[n]["cites"], n))[:8]
        branches.append({"size": len(c), "corpus_docs": len(docs), "keywords": [k for k, _ in sorted(kw.items(), key=lambda x: (-x[1], x[0]))[:8]],
                         "papers": [G.nodes[n]["label"] for n in top],
                         "mean_year": round(sum(G.nodes[n]["year"] for n in docs) / max(len(docs), 1), 1)})
    lab = lambda ns: [{"label": G.nodes[n]["label"], "year": G.nodes[n]["year"], "in_degree": G.in_degree(n)} for n in ns]
    return G, {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "n_roots": len(roots),
               "n_leaves": len(leaves), "root": lab(root_rank), "trunk": lab(trunk_rank),
               "leaves": lab(leaf_rank[:15]), "branches": branches}


def main(path):
    df = load(path)
    G = build(df)
    matched = sum(1 for n in G if G.nodes[n]["in_corpus"] and G.in_degree(n) > 0)
    G2, tos = tree(G.copy())
    tos["references_parsed"] = int(sum(1 for n in G if not G.nodes[n]["in_corpus"]))
    tos["corpus_docs_cited_internally"] = matched
    in_tree = {G2.nodes[n]["label"] for n in G2 if G2.nodes[n]["in_corpus"]}
    tos["corpus_docs_in_tree"] = len(in_tree)
    diag_keys = [doc_key(r) for _, r in df[df.diag_title].iterrows()]
    tos["diagnostic_title_docs_in_tree"] = sum(1 for k in diag_keys if k in G2)
    tos["diagnostic_title_docs"] = len(diag_keys)
    tos["diagnostic_any_docs_in_tree"] = sum(1 for _, r in df[df.diag].iterrows() if doc_key(r) in G2)
    tos["corpus_docs_with_references"] = int(sum(1 for x in df.get("References", []) if isinstance(x, str) and x.strip()))
    nx.write_graphml(G2, PROC / "citation_network.graphml")
    with open(RES / "tree_of_science.json", "w") as f:
        json.dump(tos, f, indent=2)
    print(f"ToS: {tos.get('nodes')} nodes, {tos.get('edges')} edges, branches={[b['size'] for b in tos.get('branches', [])]}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "raw" / "scopus.csv")
