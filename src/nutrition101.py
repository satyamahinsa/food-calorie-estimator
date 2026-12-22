"""Nutrition table for the 101 Food-101 classes: data/nutrition/food101.csv.

The entry choices live in configs/food101_nutrition.yaml; every number is read from source files in data/raw/nutrition/:
- fndds/FoodData_Central_survey_food_json_2024-10-31.zip  (USDA FNDDS, CC0)
- ciqual2020/<code>.json   (answers from the ciqual.anses.fr search service, stored as they are)
- cnf/table12_mixed_dishes.html  (Health Canada)
- mext/mext.xlsx  (Japanese food composition table, 8th edition)
"""

from __future__ import annotations

import csv
import html
import json
import re
import urllib.request
import zipfile
from functools import cached_property
from pathlib import Path

import yaml

from src.nutrition import ATWATER_TOLERANCE, SECOND_SOURCE_TOLERANCE, atwater_kcal, relative_diff
from src.paths import CONFIGS, FOODS_CSV, RAW_NUTRITION

SPEC = CONFIGS / "food101_nutrition.yaml"
OUT = FOODS_CSV
KEYS = ("kcal", "protein_g", "fat_g", "carb_g")
FNDDS_ZIP = RAW_NUTRITION / "fndds" / "FoodData_Central_survey_food_json_2024-10-31.zip"
CIQUAL = RAW_NUTRITION / "ciqual2020"
CIQUAL_SEARCH = "https://ciqual.anses.fr/esearch/aliments/_search"
FDC_LINK = "https://fdc.nal.usda.gov/fdc-app.html#/food-details/{}/nutrients"
LINKS = {
    "ciqual": "https://ciqual.anses.fr/ (kode {})",
    "cnf": "https://www.canada.ca/en/health-canada/services/food-nutrition/healthy-eating/nutrient-data/"
           "table-12-mixed-dishes-nutrient-value-some-common-foods-2008.html",
    "mext": "https://www.mext.go.jp/a_menu/syokuhinseibun/mext_01110.html (食品番号 {})",
}
NAMES = {"pho": "Pho", "bibimbap": "Bibimbap", "macarons": "Macarons", "cup_cakes": "Cupcakes", "creme_brulee": "Crème brûlée",
         "huevos_rancheros": "Huevos rancheros", "eggs_benedict": "Eggs Benedict", "french_toast": "French toast"}


def display_name(cls: str) -> str:
    """Display name of a dish: from NAMES when it has a special spelling, otherwise from the class name."""
    return NAMES.get(cls, cls.replace("_", " ").capitalize())


def number(text) -> float:
    """A number from a table cell: decimal commas; '< 0,1' and 'Tr' (trace) read as 0."""
    t = str(text).strip().replace(",", ".")
    if t in ("Tr", "(Tr)", "-", "") or t.startswith("<"):
        return 0.0
    return float(t.strip("()"))


def _cell_text(cell: str) -> str:
    """Text of an HTML table cell without tags, entities, or extra spaces."""
    return " ".join(html.unescape(re.sub("<[^>]+>", " ", cell)).split())


def _per_100g(value: str, grams: float) -> float:
    """A value for one serving (`grams` grams) converted to per 100 g."""
    return round(float(value) * 100 / grams, 2)


class Tables:
    """Reader for the four nutrition sources; get(source, code) returns name, kcal, protein_g, fat_g, carb_g, portion_g, ref."""

    @cached_property
    def fndds(self) -> dict[int, dict]:
        """USDA FNDDS entries by fdcId that have energy and all three macros; portion = the "Quantity not specified" weight."""
        with zipfile.ZipFile(FNDDS_ZIP) as z:
            data = json.loads(z.read("surveyDownload.json"))
        out = {}
        for f in next(iter(data.values())):
            n = {x["nutrient"]["number"]: x.get("amount") for x in f["foodNutrients"]}
            if any(n.get(k) is None for k in ("208", "203", "204", "205")):
                continue  # entries without energy or macros are not used
            portions = f.get("foodPortions", [])
            qns = next((p["gramWeight"] for p in portions if p["portionDescription"] == "Quantity not specified"), None)
            out[f["fdcId"]] = {"name": f["description"], "kcal": n["208"], "protein_g": n["203"], "fat_g": n["204"],
                               "carb_g": n["205"], "portion_g": qns, "ref": FDC_LINK.format(f["fdcId"])}
        return out

    @staticmethod
    def _ciqual_search(path: Path, query: dict) -> dict:
        """A CIQUAL search answer: fetched once from ciqual.anses.fr, then always read from `path`."""
        if not path.exists():
            req = urllib.request.Request(CIQUAL_SEARCH, json.dumps(query).encode(), {"Content-Type": "application/json"})
            path.write_bytes(urllib.request.urlopen(req, timeout=60).read())
        return json.loads(path.read_text(encoding="utf-8"))

    def ciqual(self, code) -> dict:
        """One CIQUAL 2020 entry by its code."""
        hits = self._ciqual_search(CIQUAL / f"{code}.json", {"size": 1, "query": {"term": {"code": str(code)}}})
        return self._ciqual_row(hits["hits"]["hits"][0]["_source"])

    @staticmethod
    def _ciqual_row(s: dict) -> dict:
        """A nutrition row from one CIQUAL search hit (values per 100 g)."""
        c = {x["constNomEng"]: x["compoTeneur"] for x in s["compos"]}
        return {"name": s["nomEng"], "kcal": number(c["Energy, Regulation EU No 1169/2011 (kcal/100g)"]),
                "protein_g": number(c["Protein (g/100g)"]), "fat_g": number(c["Fat (g/100g)"]),
                "carb_g": number(c["Carbohydrate (g/100g)"]), "portion_g": None, "ref": LINKS["ciqual"].format(s["code"])}

    def cnf(self, name: str) -> dict:
        """One row of Health Canada Table 12 (mixed dishes) by its name, converted to per 100 g."""
        page = (RAW_NUTRITION / "cnf" / "table12_mixed_dishes.html").read_text(encoding="utf-8")
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", page, re.DOTALL):
            c = [_cell_text(x) for x in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.DOTALL)]
            if c and c[0] == name:
                g = float(c[2])  # columns: name, serving, weight (g), kcal, kJ, protein, carbohydrate, sugars, fibre, fat
                return {"name": f"{name} ({c[1]}, {c[2]} g)", "kcal": _per_100g(c[3], g), "protein_g": _per_100g(c[5], g),
                        "fat_g": _per_100g(c[9], g), "carb_g": _per_100g(c[6], g), "portion_g": g, "ref": LINKS["cnf"]}
        raise KeyError(name)

    @cached_property
    def _mext_rows(self) -> dict[str, dict]:
        """Rows of the first sheet of mext.xlsx by food code (column B), read straight from the XML without an Excel library."""
        with zipfile.ZipFile(RAW_NUTRITION / "mext" / "mext.xlsx") as z:
            shared = z.read("xl/sharedStrings.xml").decode("utf8")
            strings = [re.sub(r"<[^>]+>", "", x) for x in re.findall(r"<si>(.*?)</si>", shared, re.DOTALL)]
            sheet = z.read("xl/worksheets/sheet1.xml").decode("utf8")
        rows = {}
        for body in re.findall(r"<row [^>]*>(.*?)</row>", sheet, re.DOTALL):
            cells = {}
            for ref, attrs, v in re.findall(r'<c r="([A-Z]+)\d+"([^>]*?)(?:/>|>(?:<v>([^<]*)</v>)?)', body):
                cells[ref] = strings[int(v)] if 't="s"' in attrs and v else v
            if cells.get("B"):
                rows[cells["B"]] = cells
        return rows

    def mext(self, code: str) -> dict:
        """Columns: G energy kcal, J protein (PROT-), M fat (FAT-), U carbohydrate by difference (CHOCDF-)."""
        r = self._mext_rows[code]
        return {"name": f"{r['D']} (MEXT {code})", "kcal": number(r["G"]), "protein_g": number(r["J"]), "fat_g": number(r["M"]),
                "carb_g": number(r["U"]), "portion_g": None, "ref": LINKS["mext"].format(code)}

    def get(self, source: str, code) -> dict:
        """One entry from any source; FNDDS and CIQUAL codes are numbers, CNF codes are names, MEXT codes are text."""
        if source == "fndds":
            return self.fndds[int(code)]
        return getattr(self, source)(code if source in ("cnf", "mext") else int(code))

    def ciqual_lookup(self, cls: str) -> dict | None:
        """Second source: the top CIQUAL search hit for the English name (stored in ciqual2020/search_<class>.json)."""
        query = {"size": 1, "query": {"match": {"nomEng": {"query": cls.replace("_", " "), "operator": "and"}}}}
        hits = self._ciqual_search(CIQUAL / f"search_{cls}.json", query)["hits"]["hits"]
        if not hits:
            return None
        try:
            return self._ciqual_row(hits[0]["_source"])
        except (KeyError, ValueError):  # entry without energy or macro values
            return None


def resolve(spec: dict, t: Tables) -> dict:
    """Values per 100 g. Recipe: average weighted by each ingredient's USDA portion; the portion = sum of those portions."""
    if spec["method"] != "recipe":
        row = t.get(spec["source"], spec["code"])
        return {**row, "code": str(spec["code"]), "source": spec["source"]}
    parts = [t.get(p["source"], p["code"]) for p in spec["parts"]]
    weight = sum(p["portion_g"] for p in parts)
    return {**{k: round(sum(p["portion_g"] * p[k] for p in parts) / weight, 2) for k in KEYS},
            "name": " + ".join(f"{p['name']} {p['portion_g']:g} g" for p in parts), "portion_g": weight,
            "ref": " ; ".join(p["ref"] for p in parts), "code": "+".join(str(p["code"]) for p in spec["parts"]),
            "source": "+".join(sorted({p["source"] for p in spec["parts"]}))}


def build(out: Path = OUT, spec_path: Path = SPEC, second: bool = True) -> list[dict]:
    """Write food101.csv from the spec; `second` = compare with a CIQUAL search (needs internet when not stored yet)."""
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))["classes"]
    t, rows = Tables(), []
    for cls, s in spec.items():
        v = resolve(s["nutrition"], t)
        p = s["portion"]
        if p["method"] == "source":
            portion, portion_src = v["portion_g"], (f"Same as the nutrition entry: {v['ref']}" if v["portion_g"] else None)
        elif p["method"] == "analog":
            a = t.get(p["source"], p["code"])
            portion, portion_src = a["portion_g"], f"{a['name']}: {a['ref']}"
        else:
            portion, portion_src = None, None
        if portion is None:
            p = {**p, "method": "missing"}
        atw = atwater_kcal(v["protein_g"], v["fat_g"], v["carb_g"])
        other = t.ciqual_lookup(cls) if second else None
        flags = []
        if abs(relative_diff(atw, v["kcal"])) > ATWATER_TOLERANCE:
            flags.append("atwater")
        if other and abs(relative_diff(v["kcal"], other["kcal"])) > SECOND_SOURCE_TOLERANCE:
            flags.append("ciqual")
        flags += {"proxy": ["proxy"], "recipe": ["recipe"]}.get(s["nutrition"]["method"], [])
        flags += {"analog": ["portion_analog"], "missing": ["portion_missing"]}.get(p["method"], [])
        rows.append({
            "class": cls, "name_en": display_name(cls), "source": v["source"], "source_code": v["code"],
            "source_name": f"{s['nutrition']['label']} ({v['name']})" if "label" in s["nutrition"] else v["name"],
            "kcal_per_100g": round(v["kcal"], 2), "protein_g": round(v["protein_g"], 2), "fat_g": round(v["fat_g"], 2),
            "carb_g": round(v["carb_g"], 2), "method": s["nutrition"]["method"], "source_page": v["ref"],
            "portion_g": portion, "portion_source": portion_src or "No written source; enter it manually",
            "portion_method": p["method"],
            "kcal_atwater": round(atw, 1), "atwater_diff": round(relative_diff(atw, v["kcal"]), 3),
            "ciqual_name": other["name"] if other else None, "ciqual_kcal": other["kcal"] if other else None,
            "ciqual_diff": round(relative_diff(v["kcal"], other["kcal"]), 3) if other else None,
            "flags": ";".join(flags), "notes": " ".join(x for x in (s["nutrition"].get("note"), p.get("note")) if x),
        })
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    for r in build():
        print(r["class"], r["kcal_per_100g"], r["portion_g"], r["flags"])
