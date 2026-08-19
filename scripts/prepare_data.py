#!/usr/bin/env python3
"""Generate the mixed text-and-table document corpus and the question benchmark.

The corpus is fully synthetic and generated deterministically (fixed RNG seed),
so the entire dataset -- documents, tables, gold answers, and gold evidence --
is reproducible bit-for-bit and free of licensing concerns.  All entity names
(countries, vendors, universities, clinics, products) are fictional.

Outputs
-------
data/raw/documents.json           : list of documents with prose + table blocks
data/processed/documents.jsonl    : one document per line (same content)
data/metadata/document_metadata.csv
data/metadata/table_metadata.csv
data/questions/questions.jsonl    : benchmark questions with gold answers/evidence
data/metadata/dataset_stats.json  : corpus statistics (computed, not invented)
"""
import csv
import json
import re
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 505

# --------------------------------------------------------------------------
# Fictional seed entities
# --------------------------------------------------------------------------
COUNTRIES = ["Azuria", "Borveth", "Cindral", "Dorvia"]
AGENCIES = ["National Energy Office", "Renewable Transition Board",
            "Clean Power Authority", "Energy Futures Commission"]
VENDORS = ["NovaTech Traders", "Orion Gadget House", "Pixelware Supply",
           "Quantum Bazaar"]
CITIES = ["Karlow", "Selvane", "Tredmont", "Ulvira"]
UNIVERSITIES = ["Riverdale Institute of Technology", "Lakeshore University"]
DEANS = ["Dr. Amira Chowdhury", "Dr. Farhan Iqbal"]
HEALTH_NETWORKS = ["Greenfield Health Network", "Harborview Care Group"]
DIRECTORS = ["Dr. Nusrat Karim", "Dr. Tanvir Alam"]

ENERGY_SOURCES = ["Solar", "Wind", "Hydro", "Biomass", "Geothermal"]
PRODUCT_CATS = [("Laptops", ["Falcon X1", "Falcon X2", "Aurora 14", "Aurora 15",
                             "Zenith Pro"]),
                ("Tablets", ["Slate S8", "Slate S9", "Nimbus A", "Nimbus B",
                             "Orbit Mini"]),
                ("Monitors", ["Vista 24", "Vista 27", "Clarity QHD",
                              "Clarity UHD", "Panorama 34"]),
                ("Keyboards", ["TypeMaster 60", "TypeMaster 80", "KeyForge TKL",
                               "KeyForge Full", "SilentKeys Pro"])]
PROGRAMS = ["Computer Science", "Electrical Engineering", "Civil Engineering",
            "Business Administration", "Applied Mathematics"]
CLINICS = ["Central Clinic", "Northside Clinic", "Riverside Clinic",
           "Hilltop Clinic", "Lakeview Clinic"]
SERVICES = ["Cardiology", "Pediatrics", "Radiology", "Orthopedics",
            "Dermatology"]


def money(rng, lo, hi, step=5):
    return step * rng.randrange(lo // step, hi // step + 1)


def build_documents(rng):
    docs = []

    # ---- Energy domain: 4 docs, 1 table each --------------------------------
    for i, country in enumerate(COUNTRIES):
        doc_id = f"doc_energy_{i+1:02d}"
        year = rng.randint(1995, 2015)
        target = rng.choice([40, 45, 50, 55, 60])
        tyear = rng.choice([2035, 2040, 2045])
        agency = AGENCIES[i]
        sources = rng.sample(ENERGY_SOURCES, 4)
        rows = []
        for s in sources:
            rows.append({"Source": s,
                         "Capacity_MW": money(rng, 200, 4000, 10),
                         "Share_Percent": round(rng.uniform(3.0, 40.0), 1),
                         "Plants": rng.randint(2, 60)})
        blocks = [
            {"block_id": f"{doc_id}_p1", "type": "prose", "text":
                f"The national renewable energy program of {country} was "
                f"established in {year}. The program is administered by the "
                f"{agency}, which coordinates planning, licensing, and grid "
                f"integration for all renewable generation projects in the "
                f"country."},
            {"block_id": f"{doc_id}_p2", "type": "prose", "text":
                f"{country} targets {target} percent renewable electricity by "
                f"{tyear}. Officials describe the target as ambitious but "
                f"achievable, provided that transmission upgrades keep pace "
                f"with new generation capacity."},
            {"block_id": f"{doc_id}_t1", "type": "table",
             "table_id": f"{doc_id}_t1",
             "caption": f"Installed renewable capacity in {country} by source",
             "key_col": "Source", "headers":
                 ["Source", "Capacity_MW", "Share_Percent", "Plants"],
             "rows": [[r["Source"], r["Capacity_MW"], r["Share_Percent"],
                       r["Plants"]] for r in rows]},
            {"block_id": f"{doc_id}_p3", "type": "prose", "text":
                f"The capacity figures above are compiled annually by the "
                f"{agency}. Independent analysts note that reported plant "
                f"counts include facilities that are commissioned but not yet "
                f"synchronized to the national grid."},
        ]
        docs.append({"doc_id": doc_id, "domain": "energy",
                     "title": f"Renewable Energy Profile: {country}",
                     "entity": country, "blocks": blocks})

    # ---- Product domain: 4 docs, 2 tables each ------------------------------
    for i, vendor in enumerate(VENDORS):
        doc_id = f"doc_products_{i+1:02d}"
        city = CITIES[i]
        founded = rng.randint(1998, 2016)
        warranty = rng.choice([12, 18, 24, 36])
        (catA, prodsA), (catB, prodsB) = rng.sample(PRODUCT_CATS, 2)
        blocks = [
            {"block_id": f"{doc_id}_p1", "type": "prose", "text":
                f"{vendor} was founded in {founded} and is headquartered in "
                f"{city}. The company operates an online storefront and two "
                f"physical showrooms, and ships to customers nationwide."},
            {"block_id": f"{doc_id}_p2", "type": "prose", "text":
                f"All products sold by {vendor} carry a standard warranty of "
                f"{warranty} months. The catalog below lists current retail "
                f"prices, average customer ratings on a five-point scale, and "
                f"units in stock."},
        ]
        for ci, (cat, prods) in enumerate([(catA, prodsA), (catB, prodsB)],
                                          start=1):
            tid = f"{doc_id}_t{ci}"
            rows = []
            price_lo, price_hi = {"Laptops": (600, 2200),
                                  "Tablets": (200, 900),
                                  "Monitors": (150, 800),
                                  "Keyboards": (40, 220)}[cat]
            for p in prods:
                rows.append([p, money(rng, price_lo, price_hi, 5),
                             round(rng.uniform(3.4, 4.9), 1),
                             rng.randint(0, 250)])
            blocks.append({"block_id": tid, "type": "table", "table_id": tid,
                          "caption": f"{cat} sold by {vendor}",
                           "key_col": "Product",
                           "headers": ["Product", "Price_USD", "Rating",
                                       "Stock"],
                           "rows": rows})
        blocks.append({"block_id": f"{doc_id}_p3", "type": "prose", "text":
                       f"Prices at {vendor} are updated weekly and include "
                       f"applicable taxes. Ratings are averaged over verified "
                       f"purchases from the previous twelve months."})
        docs.append({"doc_id": doc_id, "domain": "products",
                     "title": f"Product Catalog: {vendor}",
                     "entity": vendor, "city": city, "blocks": blocks})

    # ---- University domain: 2 docs, 1 table each ----------------------------
    for i, uni in enumerate(UNIVERSITIES):
        doc_id = f"doc_university_{i+1:02d}"
        est = rng.randint(1955, 1995)
        accr = est + rng.randint(5, 20)
        dean = DEANS[i]
        progs = rng.sample(PROGRAMS, 4)
        rows = [[p, rng.randint(120, 900), rng.randint(8, 45),
                 round(rng.uniform(2.8, 3.8), 2)] for p in progs]
        blocks = [
            {"block_id": f"{doc_id}_p1", "type": "prose", "text":
                f"{uni} was established in {est} and received national "
                f"accreditation in {accr}. The current dean of the graduate "
                f"school is {dean}."},
            {"block_id": f"{doc_id}_t1", "type": "table",
             "table_id": f"{doc_id}_t1",
             "caption": f"Graduate enrollment at {uni} by program",
             "key_col": "Program",
             "headers": ["Program", "Enrolled", "Faculty", "CGPA_Avg"],
             "rows": rows},
            {"block_id": f"{doc_id}_p2", "type": "prose", "text":
                f"Enrollment figures at {uni} are reported at the start of "
                f"each academic year and exclude students on approved leave. "
                f"Faculty counts include full-time academic staff only."},
        ]
        docs.append({"doc_id": doc_id, "domain": "university",
                     "title": f"Graduate Programs: {uni}",
                     "entity": uni, "blocks": blocks})

    # ---- Health domain: 2 docs, 2 tables each -------------------------------
    for i, net in enumerate(HEALTH_NETWORKS):
        doc_id = f"doc_health_{i+1:02d}"
        founded = rng.randint(1985, 2010)
        director = DIRECTORS[i]
        clinics = rng.sample(CLINICS, 4)
        services = rng.sample(SERVICES, 4)
        t1 = f"{doc_id}_t1"
        t2 = f"{doc_id}_t2"
        blocks = [
            {"block_id": f"{doc_id}_p1", "type": "prose", "text":
                f"{net} was founded in {founded} and is led by medical "
                f"director {director}. The network operates outpatient "
                f"clinics across the metropolitan region."},
            {"block_id": t1, "type": "table", "table_id": t1,
             "caption": f"Clinic utilization within {net}",
             "key_col": "Clinic",
             "headers": ["Clinic", "Patients", "Beds", "Occupancy_Percent"],
             "rows": [[c, rng.randint(800, 9000), rng.randint(10, 80),
                       round(rng.uniform(40.0, 97.0), 1)] for c in clinics]},
            {"block_id": f"{doc_id}_p2", "type": "prose", "text":
                f"Alongside inpatient capacity, {net} offers specialist "
                f"outpatient services. Session counts below cover the most "
                f"recent reporting year, and fees are listed per consultation."},
            {"block_id": t2, "type": "table", "table_id": t2,
             "caption": f"Specialist services offered by {net}",
             "key_col": "Service",
             "headers": ["Service", "Sessions", "Fee_USD",
                         "Satisfaction"],
             "rows": [[s, rng.randint(300, 5000), money(rng, 20, 120, 5),
                       round(rng.uniform(3.5, 4.9), 1)] for s in services]},
            {"block_id": f"{doc_id}_p3", "type": "prose", "text":
                f"Occupancy at {net} is measured as the average share of "
                f"staffed beds in use. Satisfaction scores are collected "
                f"through anonymous surveys on a five-point scale."},
        ]
        docs.append({"doc_id": doc_id, "domain": "health",
                     "title": f"Annual Service Report: {net}",
                     "entity": net, "blocks": blocks})
    return docs


# --------------------------------------------------------------------------
# Question generation. Each question carries a machine-readable logical form
# used by the deterministic reader (an "oracle question parser"), a gold
# answer computed programmatically from the tables, and gold evidence blocks.
# --------------------------------------------------------------------------
def table_lookup(doc, tid):
    for b in doc["blocks"]:
        if b["type"] == "table" and b["table_id"] == tid:
            return b
    raise KeyError(tid)


def col_idx(tbl, col):
    return tbl["headers"].index(col)


def fmt_num(x):
    if isinstance(x, float):
        return f"{x:g}"
    return str(x)


def build_questions(docs, rng):
    qs = []
    qid = 0

    def add(doc, category, question, lform, answer, evidence, table_ids):
        nonlocal qid
        qid += 1
        qs.append({"question_id": f"q{qid:03d}", "document_id": doc["doc_id"],
                   "category": category, "question": question,
                   "logical_form": lform, "gold_answer": str(answer),
                   "gold_evidence": evidence,
                   "relevant_table_ids": table_ids})

    energy = [d for d in docs if d["domain"] == "energy"]
    products = [d for d in docs if d["domain"] == "products"]
    unis = [d for d in docs if d["domain"] == "university"]
    health = [d for d in docs if d["domain"] == "health"]

    # ---- prose-only (15) ----------------------------------------------------
    for d in energy:  # 3 each = 12
        c = d["entity"]
        p1, p2 = d["blocks"][0], d["blocks"][1]
        year = p1["text"].split("established in ")[1].split(".")[0]
        agency = p1["text"].split("administered by the ")[1].split(",")[0]
        target = p2["text"].split("targets ")[1].split(" percent")[0]
        add(d, "prose",
            f"In what year was the national renewable energy program of {c} established?",
            {"op": "prose", "fact": "established", "entity": c},
            year, [p1["block_id"]], [])
        add(d, "prose",
            f"Which agency administers the renewable energy program of {c}?",
            {"op": "prose", "fact": "agency", "entity": c},
            agency, [p1["block_id"]], [])
        add(d, "prose",
            f"What percentage of renewable electricity does {c} target?",
            {"op": "prose", "fact": "target", "entity": c},
            target, [p2["block_id"]], [])
    for d in unis[:1] + health[:2]:  # founded/established (3)
        e = d["entity"]
        p1 = d["blocks"][0]
        key = "established in " if "established in" in p1["text"] else "founded in "
        year = p1["text"].split(key)[1].split(" ")[0].strip(".,")
        add(d, "prose",
            f"In what year was {e} {'established' if 'established' in key else 'founded'}?",
            {"op": "prose", "fact": "established", "entity": e},
            year, [p1["block_id"]], [])

    # ---- single-cell lookup (15) -------------------------------------------
    cell_specs = []
    for d in energy:
        t = table_lookup(d, d["doc_id"] + "_t1")
        cell_specs.append((d, t, "Capacity_MW",
                          "What is the installed capacity in megawatts of {k} in {e}?"))
    for d in products:
        for ti in ("_t1", "_t2"):
            t = table_lookup(d, d["doc_id"] + ti)
            cell_specs.append((d, t, "Price_USD",
                              "What is the price in USD of the {k} at {e}?"))
    for d in unis:
        t = table_lookup(d, d["doc_id"] + "_t1")
        cell_specs.append((d, t, "Enrolled",
                          "How many students are enrolled in the {k} program at {e}?"))
    for d in health:
        t = table_lookup(d, d["doc_id"] + "_t1")
        cell_specs.append((d, t, "Patients",
                          "How many patients were treated at {k} of {e}?"))
    rng.shuffle(cell_specs)
    for d, t, col, tmpl in cell_specs[:15]:
        row = rng.choice(t["rows"])
        key = row[0]
        val = row[col_idx(t, col)]
        add(d, "single_cell",
            tmpl.format(k=key, e=d["entity"]),
            {"op": "cell", "entity": key, "col": col,
             "key_col": t["key_col"], "scope": d["entity"],
             "caption": t["caption"]},
            fmt_num(val), [t["block_id"]], [t["table_id"]])

    # ---- row comparison (15): ~half unfiltered, half filtered ---------------
    comp_specs = []
    for d in energy:
        t = table_lookup(d, d["doc_id"] + "_t1")
        comp_specs.append((d, t, "Capacity_MW", None, None,
                          "Which source has the highest installed capacity in {e}?"))
        comp_specs.append((d, t, "Share_Percent", ("Plants", "<", None),
                          "Plants",
                          "Among sources in {e} with fewer than {v} plants, which has the highest share of generation?"))
    for d in products:
        t = table_lookup(d, d["doc_id"] + "_t1")
        catA = t["caption"].split(" sold")[0]
        comp_specs.append((d, t, "Rating", ("Price_USD", "<", None),
                          "Price_USD",
                          "Among the " + catA + " sold by {e} priced below "
                          "{v} USD, which has the highest rating?"))
    for d in unis:
        t = table_lookup(d, d["doc_id"] + "_t1")
        comp_specs.append((d, t, "Enrolled", None, None,
                          "Which program has the highest enrollment at {e}?"))
    for d in health:
        t = table_lookup(d, d["doc_id"] + "_t1")
        comp_specs.append((d, t, "Occupancy_Percent", None, None,
                          "Which clinic has the highest occupancy within {e}?"))
    rng.shuffle(comp_specs)
    for d, t, obj_col, filt, fcol, tmpl in comp_specs[:15]:
        oc = col_idx(t, obj_col)
        if filt is None:
            best = max(t["rows"], key=lambda r: r[oc])[0]
            add(d, "row_comparison", tmpl.format(e=d["entity"]),
                {"op": "compare", "obj_col": obj_col, "objective": "max",
                 "key_col": t["key_col"], "filter": None,
                 "scope": d["entity"], "caption": t["caption"]},
                best, [t["block_id"]], [t["table_id"]])
        else:
            fc = col_idx(t, fcol)
            vals = sorted(r[fc] for r in t["rows"])
            thresh = vals[len(vals) // 2]  # median keeps 1..n-1 rows in play
            cand = [r for r in t["rows"] if r[fc] < thresh]
            if not cand:
                continue
            best = max(cand, key=lambda r: r[oc])[0]
            add(d, "row_comparison",
                tmpl.format(e=d["entity"], v=fmt_num(thresh)),
                {"op": "compare", "obj_col": obj_col, "objective": "max",
                 "key_col": t["key_col"],
                 "filter": {"col": fcol, "cmp": "<", "value": thresh},
                 "scope": d["entity"], "caption": t["caption"]},
                best, [t["block_id"]], [t["table_id"]])

    # ---- aggregation (15) ---------------------------------------------------
    agg_specs = []
    for d in energy:
        t = table_lookup(d, d["doc_id"] + "_t1")
        agg_specs.append((d, t, "sum", "Capacity_MW",
                         "What is the total installed renewable capacity in megawatts across all listed sources in {e}?"))
    for d in products:
        t = table_lookup(d, d["doc_id"] + "_t2")
        catB = t["caption"].split(" sold")[0]
        agg_specs.append((d, t, "avg", "Price_USD",
                         "What is the average price in USD across the "
                         + catB + " listed by {e}?"))
        t1 = table_lookup(d, d["doc_id"] + "_t1")
        catA = t1["caption"].split(" sold")[0]
        agg_specs.append((d, t1, "avg", "Rating",
                         "What is the average customer rating across the "
                         + catA + " listed by {e}?"))
    for d in unis:
        t = table_lookup(d, d["doc_id"] + "_t1")
        agg_specs.append((d, t, "sum", "Enrolled",
                         "What is the total graduate enrollment across all listed programs at {e}?"))
    for d in health:
        t = table_lookup(d, d["doc_id"] + "_t2")
        agg_specs.append((d, t, "avg", "Fee_USD",
                         "What is the average consultation fee in USD across the specialist services of {e}?"))
    rng.shuffle(agg_specs)
    for d, t, op, col, tmpl in agg_specs[:15]:
        c = col_idx(t, col)
        vals = [r[c] for r in t["rows"]]
        ans = sum(vals) if op == "sum" else round(sum(vals) / len(vals), 2)
        add(d, "aggregation", tmpl.format(e=d["entity"]),
            {"op": "agg", "agg": op, "col": col, "key_col": t["key_col"],
             "scope": d["entity"], "caption": t["caption"]},
            fmt_num(ans), [t["block_id"]], [t["table_id"]])

    # ---- mixed prose+table evidence (15) ------------------------------------
    # (a) vendor identified via headquarters city (prose), value from table.
    for d in products:  # 2 each = 8
        p1 = d["blocks"][0]
        city = d["city"]
        for ti in ("_t1", "_t2"):
            t = table_lookup(d, d["doc_id"] + ti)
            row = rng.choice(t["rows"])
            add(d, "mixed",
                f"What is the price in USD of the {row[0]} sold by the vendor headquartered in {city}?",
                {"op": "mixed_cell", "city": city, "entity": row[0],
                 "col": "Price_USD", "key_col": t["key_col"]},
                fmt_num(row[col_idx(t, "Price_USD")]),
                [p1["block_id"], t["block_id"]], [t["table_id"]])
    # (b) health network identified via director (prose), value from table.
    for d in health:  # 2 each = 4
        p1 = d["blocks"][0]
        director = re.search(r"medical director (Dr\. [^.]+?)\.(?:\s|$)",
                             p1["text"]).group(1)
        for tid, col, noun in ((d["doc_id"] + "_t1", "Beds", "beds"),
                               (d["doc_id"] + "_t2", "Sessions", "sessions")):
            t = table_lookup(d, tid)
            row = rng.choice(t["rows"])
            add(d, "mixed",
                f"In the network led by {director}, how many {noun} does {row[0]} have?"
                if col == "Beds" else
                f"In the network led by {director}, how many sessions were held for {row[0]}?",
                {"op": "mixed_cell", "director": director, "entity": row[0],
                 "col": col, "key_col": t["key_col"]},
                fmt_num(row[col_idx(t, col)]),
                [p1["block_id"], t["block_id"]], [t["table_id"]])
    # (c) university identified via dean (prose). 2 more, + 1 vendor warranty.
    for d in unis:
        p1 = d["blocks"][0]
        dean = re.search(r"graduate school is (Dr\. [^.]+?)\.(?:\s|$)",
                         p1["text"]).group(1)
        t = table_lookup(d, d["doc_id"] + "_t1")
        row = rng.choice(t["rows"])
        add(d, "mixed",
            f"At the university whose graduate dean is {dean}, how many faculty members does the {row[0]} program have?",
            {"op": "mixed_cell", "dean": dean, "entity": row[0],
             "col": "Faculty", "key_col": t["key_col"]},
            fmt_num(row[col_idx(t, "Faculty")]),
            [p1["block_id"], t["block_id"]], [t["table_id"]])
    d = products[0]
    p1, p2 = d["blocks"][0], d["blocks"][1]
    t = table_lookup(d, d["doc_id"] + "_t1")
    row = rng.choice(t["rows"])
    add(d, "mixed",
        f"What is the stock level of the {row[0]} at the vendor headquartered in {d['city']}?",
        {"op": "mixed_cell", "city": d["city"], "entity": row[0],
         "col": "Stock", "key_col": t["key_col"]},
        fmt_num(row[col_idx(t, "Stock")]),
        [p1["block_id"], t["block_id"]], [t["table_id"]])

    # ---- multi-table (15) ---------------------------------------------------
    for d in products:  # avg comparison across the two catalog tables
        t1 = table_lookup(d, d["doc_id"] + "_t1")
        t2 = table_lookup(d, d["doc_id"] + "_t2")
        catA = t1["caption"].split(" sold")[0]
        catB = t2["caption"].split(" sold")[0]
        for col, noun in (("Rating", "average customer rating"),
                          ("Price_USD", "higher average price")):
            a1 = sum(r[col_idx(t1, col)] for r in t1["rows"]) / len(t1["rows"])
            a2 = sum(r[col_idx(t2, col)] for r in t2["rows"]) / len(t2["rows"])
            ans = catA if a1 > a2 else catB
            add(d, "multi_table",
                f"Which product category sold by {d['entity']} has the higher average {'rating' if col == 'Rating' else 'price'}: {catA} or {catB}?",
                {"op": "multi_avg_compare", "col": col, "scope": d["entity"],
                 "captions": [t1["caption"], t2["caption"]],
                 "labels": [catA, catB]},
                ans, [t1["block_id"], t2["block_id"]],
                [t1["table_id"], t2["table_id"]])
    for d in health:  # max comparison across two tables (2 each = 4)
        t1 = table_lookup(d, d["doc_id"] + "_t1")
        t2 = table_lookup(d, d["doc_id"] + "_t2")
        m1 = max(r[col_idx(t1, "Occupancy_Percent")] for r in t1["rows"])
        m2 = max(r[col_idx(t2, "Satisfaction")] for r in t2["rows"])
        add(d, "multi_table",
            f"Within {d['entity']}, is the highest clinic occupancy percentage greater than ten times the highest service satisfaction score?",
            {"op": "multi_max_ratio", "scope": d["entity"], "colA": "Occupancy_Percent",
             "colB": "Satisfaction",
             "captions": [t1["caption"], t2["caption"]], "factor": 10},
            "yes" if m1 > 10 * m2 else "no",
            [t1["block_id"], t2["block_id"]],
            [t1["table_id"], t2["table_id"]])
        s1 = sum(r[col_idx(t1, "Patients")] for r in t1["rows"])
        s2 = sum(r[col_idx(t2, "Sessions")] for r in t2["rows"])
        add(d, "multi_table",
            f"Within {d['entity']}, is the total number of clinic patients greater than the total number of specialist sessions?",
            {"op": "multi_sum_compare", "scope": d["entity"], "colA": "Patients", "colB": "Sessions",
             "captions": [t1["caption"], t2["caption"]]},
            "yes" if s1 > s2 else "no",
            [t1["block_id"], t2["block_id"]],
            [t1["table_id"], t2["table_id"]])
    # top up to 15 with cross-table single-vendor max-price questions
    for d in products[:3]:
        t1 = table_lookup(d, d["doc_id"] + "_t1")
        t2 = table_lookup(d, d["doc_id"] + "_t2")
        m1 = max(r[col_idx(t1, "Price_USD")] for r in t1["rows"])
        m2 = max(r[col_idx(t2, "Price_USD")] for r in t2["rows"])
        catA = t1["caption"].split(" sold")[0]
        catB = t2["caption"].split(" sold")[0]
        add(d, "multi_table",
            f"Considering both catalog tables of {d['entity']}, which category contains the single most expensive product: {catA} or {catB}?",
            {"op": "multi_max_compare", "col": "Price_USD", "scope": d["entity"],
             "captions": [t1["caption"], t2["caption"]],
             "labels": [catA, catB]},
            catA if m1 > m2 else catB,
            [t1["block_id"], t2["block_id"]],
            [t1["table_id"], t2["table_id"]])
    return qs


def main():
    rng = random.Random(SEED)
    docs = build_documents(rng)
    qs = build_questions(docs, rng)

    raw = ROOT / "data" / "raw"
    proc = ROOT / "data" / "processed"
    meta = ROOT / "data" / "metadata"
    qdir = ROOT / "data" / "questions"
    for p in (raw, proc, meta, qdir):
        p.mkdir(parents=True, exist_ok=True)

    (raw / "documents.json").write_text(json.dumps(docs, indent=2))
    with open(proc / "documents.jsonl", "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    with open(qdir / "questions.jsonl", "w") as f:
        for q in qs:
            f.write(json.dumps(q) + "\n")

    with open(meta / "document_metadata.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "domain", "title", "n_prose_blocks",
                    "n_tables", "n_table_rows"])
        for d in docs:
            tables = [b for b in d["blocks"] if b["type"] == "table"]
            w.writerow([d["doc_id"], d["domain"], d["title"],
                        sum(1 for b in d["blocks"] if b["type"] == "prose"),
                        len(tables), sum(len(t["rows"]) for t in tables)])
    with open(meta / "table_metadata.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["table_id", "doc_id", "caption", "n_rows", "n_cols",
                    "key_col"])
        for d in docs:
            for b in d["blocks"]:
                if b["type"] == "table":
                    w.writerow([b["table_id"], d["doc_id"], b["caption"],
                                len(b["rows"]), len(b["headers"]),
                                b["key_col"]])

    cats = {}
    for q in qs:
        cats[q["category"]] = cats.get(q["category"], 0) + 1
    stats = {"n_documents": len(docs),
             "n_prose_blocks": sum(1 for d in docs for b in d["blocks"]
                                   if b["type"] == "prose"),
             "n_tables": sum(1 for d in docs for b in d["blocks"]
                             if b["type"] == "table"),
             "n_table_rows": sum(len(b["rows"]) for d in docs
                                 for b in d["blocks"] if b["type"] == "table"),
             "n_questions": len(qs), "questions_per_category": cats,
             "rng_seed": SEED}
    (meta / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    sys.exit(main())
