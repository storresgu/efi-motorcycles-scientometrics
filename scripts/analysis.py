"""
Scientometric analysis of the Scopus + Web of Science corpus on electronic fuel injection (EFI)
in motorcycles.

Usage:
    python scripts/analysis.py data/processed/merged.csv   (after merge.py)

Reads the merged corpus written by merge.py (Scopus column names), computes the
performance and science-mapping indicators reported in the article, and writes:
    results/results.json        all numbers quoted in the manuscript
    data/processed/*.csv        tables used for figures and tables
"""
import json, re, sys, math, unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"

# Terms used to flag documents that deal with diagnosis, faults or maintenance
DIAG_PATTERN = re.compile(
    r"\b(diagnos\w*|fault\w*|failure\w*|malfunction\w*|troubleshoot\w*|maintenance|"
    r"fault code\w*|DTC|OBD|on-board diagnos\w*|condition monitoring|servicing|service operations?)\b",
    re.I,
)

# Records removed after screening titles and abstracts (reason recorded for transparency)
EXCLUDE = {
    "2-s2.0-85125478729": "medical article; 'ECU' stands for extensor carpi ulnaris, not electronic control unit",
}

# Author + index keywords: unify variants before counting
KW_SYNONYM = {
    "ecu": "electronic control unit", "electronics control unit": "electronic control unit",
    "engine control unit": "electronic control unit", "electronic control unit ecu": "electronic control unit",
    "efi": "electronic fuel injection", "electronic fuel injection efi": "electronic fuel injection",
    "electronic fuel injection system": "electronic fuel injection", "fuel injection system": "fuel injection",
    "two wheeler": "two-wheeler", "motorcycle engine": "motorcycle", "motorbike": "motorcycle",
    "emission": "exhaust emission", "pollutant emission": "exhaust emission", "exhaust gas": "exhaust emission",
    "si engine": "spark ignition engine", "spark ignition": "spark ignition engine", "gasoline engine": "spark ignition engine",
    "on board diagnostic": "on-board diagnostics", "obd": "on-board diagnostics", "obd ii": "on-board diagnostics",
    "ethanol fuel": "ethanol", "lpg": "liquefied petroleum gas", "air fuel ratio": "air-fuel ratio",
    "vehicle performance": "performance", "engine performance": "performance",
}
# Terms that define the corpus itself (they co-occur with everything) are left out of the keyword map
KW_STOP = {"motorcycle", "two-wheeler", "scooter", "fuel injection", "engine", "vehicle", "fuel", "gasoline",
           "automobile", "automotive", "control system", "engine cylinder"}


def kw_norm(k):
    k = norm(re.sub(r"\([^)]*\)", " ", str(k)))
    k = " ".join(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")) else w
                 for w in k.split())
    return KW_SYNONYM.get(k, k)


COUNTRY_FIX = {
    "USA": "United States", "United States of America": "United States", "UK": "United Kingdom",
    "Korea": "South Korea", "Republic of Korea": "South Korea", "Korea, Republic of": "South Korea",
    "Viet Nam": "Vietnam", "Russian Federation": "Russia", "Taiwan, Province of China": "Taiwan",
    "Iran, Islamic Republic of": "Iran", "Czechia": "Czech Republic", "Türkiye": "Turkey",
}

LATAM = {"Argentina", "Bolivia", "Brazil", "Chile", "Colombia", "Costa Rica", "Cuba", "Dominican Republic",
         "Ecuador", "El Salvador", "Guatemala", "Honduras", "Mexico", "Nicaragua", "Panama", "Paraguay",
         "Peru", "Uruguay", "Venezuela"}


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).strip()


def split(cell, sep=";"):
    if pd.isna(cell) or str(cell).strip() == "":
        return []
    return [x.strip() for x in str(cell).split(sep) if x.strip()]


AUTH = re.compile(r"^[A-Z\u00C0-\u017F][\w'\u00C0-\u017F\-]*(?: [A-Za-z\u00C0-\u017F][\w'\u00C0-\u017F\-]*)*(?: (?:[A-Z]\.-?)+)?$")


def split_references(cell):
    """Scopus separates references AND the authors inside each reference with ';'.
    A reference ends with its year in parentheses, so the field is cut after '(yyyy);'.
    A chunk without a year (web pages, manuals) is dropped from the part that precedes a real reference."""
    if pd.isna(cell) or not str(cell).strip():
        return []
    refs = []
    for chunk in re.split(r"(?<=\(\d{4}\));\s*", str(cell)):
        segs = [s.strip() for s in chunk.split(";")]
        start = len(segs) - 1
        for i in range(len(segs) - 1, -1, -1):          # walk back over author segments
            if i < len(segs) - 1 and not AUTH.match(segs[i]):
                break
            start = i
        refs.append("; ".join(segs[start:]))
    return [r for r in refs if re.search(r"\(\d{4}\)\s*$", r)]


COUNTRIES = set("""Afghanistan Albania Algeria Argentina Armenia Australia Austria Azerbaijan Bangladesh Belarus Belgium
Bolivia Brazil Bulgaria Cambodia Cameroon Canada Chile China Colombia Croatia Cuba Cyprus Denmark Ecuador Egypt Estonia
Ethiopia Finland France Georgia Germany Ghana Greece Guatemala Honduras Hungary Iceland India Indonesia Iran Iraq Ireland
Israel Italy Japan Jordan Kazakhstan Kenya Kuwait Latvia Lebanon Lithuania Luxembourg Malaysia Mexico Mongolia Morocco
Myanmar Nepal Netherlands Nigeria Norway Oman Pakistan Panama Paraguay Peru Philippines Poland Portugal Qatar Romania
Russia Serbia Singapore Slovakia Slovenia Spain Sweden Switzerland Taiwan Tanzania Thailand Tunisia Turkey Uganda Ukraine
Uruguay Uzbekistan Venezuela Vietnam Zambia Zimbabwe""".split()) | {
    "United States", "United Kingdom", "South Korea", "South Africa", "Saudi Arabia", "New Zealand", "Sri Lanka",
    "Hong Kong", "Czech Republic", "United Arab Emirates", "Costa Rica", "Dominican Republic", "El Salvador",
    "Bosnia and Herzegovina", "North Macedonia"}
# affiliations whose Scopus record has no country: resolved from the institution named
AFF_HINT = {"iit ": "India", "indian institute": "India", "hindustan institute": "India", "aip gmbh": "Germany"}


def countries_of(aff_cell):
    out = []
    for aff in split(aff_cell):
        c = COUNTRY_FIX.get(aff.split(",")[-1].strip(), aff.split(",")[-1].strip())
        if c not in COUNTRIES:
            low = aff.lower() + " "
            c = next((v for k, v in AFF_HINT.items() if k in low), None)
        if c:
            out.append(c)
    return sorted(set(out))


def h_index(c):
    c = sorted(c, reverse=True)
    return sum(1 for i, x in enumerate(c, 1) if x >= i)


def g_index(c):
    c = sorted(c, reverse=True)
    s, g = 0, 0
    for i, x in enumerate(c, 1):
        s += x
        if s >= i * i:
            g = i
    return g


def r2(y, yhat):
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / ss_tot)


def load(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    df["Cited by"] = pd.to_numeric(df.get("Cited by", 0), errors="coerce").fillna(0).astype(int)
    df = df.dropna(subset=["Year"])
    if "EID" in df:
        df = df[~df["EID"].isin(EXCLUDE)]
    df = df.reset_index(drop=True)
    df["doc_id"] = [f"D{i:04d}" for i in range(len(df))]
    df["countries"] = df["Affiliations"].apply(countries_of) if "Affiliations" in df else [[]] * len(df)
    df["author_list"] = df["Authors"].apply(split) if "Authors" in df else [[]] * len(df)
    kw = df.get("Author Keywords", pd.Series([""] * len(df))).fillna("")
    ikw = df.get("Index Keywords", pd.Series([""] * len(df))).fillna("")
    df["kw"] = [sorted({kw_norm(k) for k in split(a) + split(b) if kw_norm(k)}) for a, b in zip(kw, ikw)]
    df["diag_title"] = df["Title"].fillna("").apply(lambda t: bool(DIAG_PATTERN.search(t)))
    text = (df["Title"].fillna("") + " " + df.get("Abstract", "").fillna("") + " " + kw.fillna(""))
    df["diag"] = text.apply(lambda t: bool(DIAG_PATTERN.search(t)))
    return df


def performance(df):
    years = list(range(int(df.Year.min()), int(df.Year.max()) + 1))
    annual = df.groupby("Year").size().reindex(years, fill_value=0)
    cites_by_year = df.groupby("Year")["Cited by"].sum().reindex(years, fill_value=0)
    diag_by_year = df[df.diag].groupby("Year").size().reindex(years, fill_value=0)
    pd.DataFrame({"year": years, "documents": annual.values, "citations": cites_by_year.values,
                  "diagnostic_documents": diag_by_year.values}).to_csv(PROC / "annual.csv", index=False)
    first, last = annual.iloc[0], annual.iloc[-1]
    n_years = len(years) - 1
    cagr = (last / first) ** (1 / n_years) - 1 if first > 0 and n_years > 0 else None
    cum = annual.cumsum().values.astype(float)
    t = np.arange(len(years))
    lin = np.polyfit(t, cum, 1)
    exp = np.polyfit(t, np.log(cum), 1)
    c = df["Cited by"].values
    top10 = np.sort(c)[::-1][:10].sum()
    half = years[len(years) // 2]
    return {
        "n": int(len(df)), "year_min": years[0], "year_max": years[-1],
        "annual": {int(y): int(v) for y, v in annual.items()},
        "citations_by_pub_year": {int(y): int(v) for y, v in cites_by_year.items()},
        "cagr": cagr, "r2_linear": r2(cum, np.polyval(lin, t)),
        "r2_exponential": r2(cum, np.exp(np.polyval(exp, t))),
        "peak_year": int(annual.idxmax()), "peak_docs": int(annual.max()),
        "split_year": int(half),
        "docs_first_half": int(annual[annual.index < half].sum()),
        "docs_second_half": int(annual[annual.index >= half].sum()),
        "total_citations": int(c.sum()), "mean_citations": float(c.mean()),
        "median_citations": float(np.median(c)), "uncited": int((c == 0).sum()),
        "uncited_share": float((c == 0).mean()), "h_index": h_index(c), "g_index": g_index(c),
        "top10_citation_share": float(top10 / c.sum()) if c.sum() else 0.0,
        "doc_types": df.get("Document Type", pd.Series(dtype=str)).value_counts().to_dict(),
        "languages": df.get("Language of Original Document", pd.Series(dtype=str)).value_counts().to_dict(),
        "open_access": int(df.get("Open Access", pd.Series(dtype=str)).notna().sum()),
        "diagnostic_docs": int(df.diag.sum()), "diagnostic_share": float(df.diag.mean()),
        "diagnostic_cites": int(df.loc[df.diag, "Cited by"].sum()),
        "diagnostic_title_docs": int(df.diag_title.sum()),
        "diagnostic_title_list": df.loc[df.diag_title, ["Year", "Title", "Cited by"]].to_dict("records"),
        "diagnostic_list": df.loc[df.diag, ["Year", "Title", "Cited by"]].to_dict("records"),
        "with_author_keywords": int(df.get("Author Keywords", pd.Series(dtype=str)).notna().sum()),
        "excluded": EXCLUDE,
        "by_database": df.get("Database", pd.Series(dtype=str)).value_counts().to_dict(),
    }


def sources(df):
    s = df["Source title"].fillna("Unknown").value_counts()
    s.rename_axis("source").reset_index(name="documents").to_csv(PROC / "sources.csv", index=False)
    target, acc, core = len(df) / 3, 0, []
    for name, v in s.items():
        if acc >= target:
            break
        core.append(name)
        acc += v
    return {"top": s.head(10).to_dict(), "bradford_core": core, "bradford_core_docs": int(acc),
            "bradford_core_share": float(acc / len(df)), "n_sources": int(s.size)}


def most_cited(df, k=10):
    cols = [c for c in ["Authors", "Title", "Year", "Source title", "Cited by", "DOI"] if c in df]
    t = df.sort_values("Cited by", ascending=False).head(k)[cols + ["diag"]]
    t.to_csv(PROC / "most_cited.csv", index=False)
    return t.to_dict(orient="records")


def geography(df):
    with_c = df[df.countries.str.len() > 0]
    full = Counter(c for cs in with_c.countries for c in cs)
    pd.DataFrame(full.most_common(), columns=["country", "documents"]).to_csv(PROC / "countries.csv", index=False)
    intl = int((with_c.countries.str.len() > 1).sum())
    G = nx.Graph()
    for cs in with_c.countries:
        for a, b in combinations(cs, 2):
            w = G[a][b]["weight"] + 1 if G.has_edge(a, b) else 1
            G.add_edge(a, b, weight=w)
    nx.write_graphml(G, PROC / "country_collaboration.graphml")
    latam = {c: v for c, v in full.items() if c in LATAM}
    return {"docs_with_country": int(len(with_c)), "top": dict(full.most_common(15)),
            "international": intl, "international_share": intl / len(with_c) if len(with_c) else 0,
            "n_countries": len(full), "latam": latam, "colombia": int(full.get("Colombia", 0)),
            "collab_edges": [(a, b, d["weight"]) for a, b, d in sorted(G.edges(data=True), key=lambda e: -e[2]["weight"])[:10]]}


def authors(df):
    G = nx.Graph()
    prod, cites = Counter(), Counter()
    cites_list = defaultdict(list)
    for _, r in df.iterrows():
        au = r.author_list
        for a in au:
            prod[a] += 1
            cites[a] += r["Cited by"]
            cites_list[a].append(r["Cited by"])
            G.add_node(a)
        for a, b in combinations(sorted(set(au)), 2):
            w = G[a][b]["weight"] + 1 if G.has_edge(a, b) else 1
            G.add_edge(a, b, weight=w)
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    main = G.subgraph(comps[0]).copy() if comps else G
    comms = nx.community.louvain_communities(main, weight="weight", seed=42) if main.number_of_edges() else []
    linked = G.subgraph([n for n in G if G.degree(n) > 0])
    eff = nx.effective_size(linked, weight="weight") if linked.number_of_edges() else {}
    con = nx.constraint(linked, weight="weight") if linked.number_of_edges() else {}
    bet = nx.betweenness_centrality(main) if main.number_of_edges() else {}
    rows = []
    order = sorted(prod, key=lambda a: (-prod[a], -cites[a], a))
    for a in order[:15]:
        n = prod[a]
        rows.append({"author": a, "documents": n, "citations": cites[a], "h_index": h_index(cites_list[a]),
                     "in_main_component": a in main,
                     "degree": G.degree(a), "effective_size": round(eff.get(a, float("nan")), 2),
                     "constraint": round(con.get(a, float("nan")), 2), "betweenness": round(bet.get(a, 0), 3)})
    pd.DataFrame(rows).to_csv(PROC / "authors.csv", index=False)
    nx.write_graphml(main, PROC / "coauthorship_main_component.graphml")
    return {"n_authors": G.number_of_nodes(), "n_links": G.number_of_edges(), "n_components": len(comps),
            "main_component_size": main.number_of_nodes(), "n_communities": len(comms),
            "largest_communities": [len(c) for c in sorted(comms, key=len, reverse=True)[:5]],
            "density": nx.density(G), "top": rows,
            "authors_one_doc": int(sum(1 for v in prod.values() if v == 1)),
            "community_members": [sorted(c, key=lambda a: (-prod[a], a))[:6] for c in sorted(comms, key=len, reverse=True)[:4]],
            "single_author_docs": int((df.author_list.str.len() == 1).sum()),
            "mean_authors_per_doc": float(df.author_list.str.len().mean())}


def keywords(df):
    split_year = int(df.Year.min() + (df.Year.max() - df.Year.min()) // 2) + 1
    a, b = df[df.Year < split_year], df[df.Year >= split_year]
    ca = Counter(k for ks in a.kw for k in ks)
    cb = Counter(k for ks in b.kw for k in ks)
    for k in KW_STOP:
        ca.pop(k, None); cb.pop(k, None)
    call = ca + cb
    G = nx.Graph()
    for ks in df.kw:
        ks = [k for k in ks if call[k] >= 4 and k not in KW_STOP]
        for x, y in combinations(ks, 2):
            w = G[x][y]["weight"] + 1 if G.has_edge(x, y) else 1
            G.add_edge(x, y, weight=w)
    for k in G.nodes:
        G.nodes[k]["freq"] = call[k]
    comms = nx.community.louvain_communities(G, weight="weight", seed=42) if G.number_of_edges() else []
    clusters = []
    for c in sorted(comms, key=len, reverse=True)[:5]:
        clusters.append(sorted(c, key=lambda k: (-call[k], k))[:8])
    nx.write_graphml(G, PROC / "keyword_cooccurrence.graphml")
    rows = [{"keyword": k, "total": v, "period_1": ca[k], "period_2": cb[k],
             "per100_p1": 100 * ca[k] / max(len(a), 1), "per100_p2": 100 * cb[k] / max(len(b), 1)}
            for k, v in call.most_common(30)]
    pd.DataFrame(rows).to_csv(PROC / "keywords.csv", index=False)
    diag_kw = {k: v for k, v in call.items() if DIAG_PATTERN.search(k)}
    return {"split_year": split_year, "n_p1": len(a), "n_p2": len(b), "top": rows[:20],
            "n_unique": len(call), "clusters": clusters, "diagnostic_keywords": dict(Counter(diag_kw).most_common(10))}


def main(path):
    PROC.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    df = load(path)
    out = {"performance": performance(df), "sources": sources(df), "most_cited": most_cited(df),
           "geography": geography(df), "authors": authors(df), "keywords": keywords(df)}
    df.drop(columns=["Abstract", "References", "ref_keys"], errors="ignore").to_csv(PROC / "corpus_clean.csv", index=False)
    with open(RES / "results.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    p = out["performance"]
    print(f"{p['n']} documents {p['year_min']}-{p['year_max']} | h={p['h_index']} | "
          f"diagnostic share={p['diagnostic_share']:.1%}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else PROC / "merged.csv")
