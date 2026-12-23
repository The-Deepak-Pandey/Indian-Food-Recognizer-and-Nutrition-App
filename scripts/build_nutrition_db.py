"""Builds data/nutrition/nutrition_db.json, the table the web app reads.

    python scripts/build_nutrition_db.py --metadata indian_food.csv

The calorie and macronutrient ranges (per 100 g, estimated from IFCT-2017) and the allergen codes are the ones in
dp_final.ipynb. Diet, course and region come from the Indian Food 101 table on Kaggle
(nehaprabhavalkar/indian-food-101), matched by exact dish name.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dishes import COURSE_VOCAB, DIET_VOCAB, dish_metadata  # noqa: E402

NUTRITION_HARDCODED = {
    "adhirasam": {"kcal": (350, 420), "carb": (50, 60), "protein": (3, 5), "fat": (15, 20)},
    "aloo_gobi": {"kcal": (90, 130), "carb": (10, 15), "protein": (3, 5), "fat": (4, 8)},
    "aloo_matar": {"kcal": (110, 150), "carb": (12, 18), "protein": (4, 6), "fat": (5, 9)},
    "aloo_methi": {"kcal": (110, 150), "carb": (13, 18), "protein": (3, 5), "fat": (5, 8)},
    "aloo_shimla_mirch": {"kcal": (95, 130), "carb": (12, 17), "protein": (3, 5), "fat": (4, 7)},
    "aloo_tikki": {"kcal": (220, 270), "carb": (30, 38), "protein": (3, 5), "fat": (9, 13)},
    "anarsa": {"kcal": (380, 450), "carb": (50, 60), "protein": (4, 6), "fat": (16, 22)},
    "ariselu": {"kcal": (380, 440), "carb": (55, 65), "protein": (3, 5), "fat": (14, 19)},
    "bandar_laddu": {"kcal": (420, 480), "carb": (55, 65), "protein": (5, 8), "fat": (18, 24)},
    "basundi": {"kcal": (200, 260), "carb": (22, 30), "protein": (5, 8), "fat": (9, 14)},
    "bhatura": {"kcal": (290, 340), "carb": (40, 48), "protein": (7, 10), "fat": (10, 14)},
    "bhindi_masala": {"kcal": (90, 130), "carb": (8, 13), "protein": (2, 4), "fat": (5, 9)},
    "biryani": {"kcal": (180, 230), "carb": (26, 34), "protein": (7, 12), "fat": (3.5, 8)},
    "boondi": {"kcal": (430, 490), "carb": (50, 60), "protein": (6, 9), "fat": (20, 26)},
    "butter_chicken": {"kcal": (160, 220), "carb": (5, 12), "protein": (14, 18), "fat": (8, 12)},
    "chak_hao_kheer": {"kcal": (130, 170), "carb": (22, 30), "protein": (3, 5), "fat": (3, 6)},
    "cham_cham": {"kcal": (270, 330), "carb": (40, 50), "protein": (5, 8), "fat": (8, 13)},
    "chana_masala": {"kcal": (140, 180), "carb": (20, 26), "protein": (7, 10), "fat": (3, 6)},
    "chapati": {"kcal": (280, 320), "carb": (50, 58), "protein": (8, 11), "fat": (3, 6)},
    "chhena_kheeri": {"kcal": (180, 230), "carb": (22, 30), "protein": (6, 9), "fat": (6, 10)},
    "chicken_razala": {"kcal": (170, 220), "carb": (3, 8), "protein": (16, 20), "fat": (10, 15)},
    "chicken_tikka": {"kcal": (165, 210), "carb": (1, 4), "protein": (22, 28), "fat": (6, 10)},
    "chicken_tikka_masala": {"kcal": (175, 230), "carb": (5, 10), "protein": (16, 20), "fat": (10, 14)},
    "chikki": {"kcal": (450, 520), "carb": (50, 60), "protein": (10, 14), "fat": (20, 28)},
    "daal_baati_churma": {"kcal": (320, 390), "carb": (40, 50), "protein": (10, 14), "fat": (12, 17)},
    "daal_puri": {"kcal": (290, 340), "carb": (40, 48), "protein": (8, 11), "fat": (10, 14)},
    "dal_makhani": {"kcal": (115, 145), "carb": (12, 18), "protein": (5, 8), "fat": (4, 7)},
    "dal_tadka": {"kcal": (100, 130), "carb": (12, 17), "protein": (5, 8), "fat": (3, 6)},
    "dharwad_pedha": {"kcal": (380, 440), "carb": (45, 55), "protein": (8, 12), "fat": (16, 22)},
    "doodhpak": {"kcal": (160, 210), "carb": (22, 30), "protein": (4, 6), "fat": (5, 9)},
    "double_ka_meetha": {"kcal": (340, 410), "carb": (45, 55), "protein": (5, 8), "fat": (14, 20)},
    "dum_aloo": {"kcal": (140, 180), "carb": (16, 22), "protein": (3, 5), "fat": (7, 11)},
    "gajar_ka_halwa": {"kcal": (260, 320), "carb": (35, 45), "protein": (4, 7), "fat": (11, 16)},
    "gavvalu": {"kcal": (430, 500), "carb": (55, 65), "protein": (5, 8), "fat": (18, 24)},
    "ghevar": {"kcal": (370, 440), "carb": (50, 60), "protein": (4, 7), "fat": (15, 21)},
    "gulab_jamun": {"kcal": (350, 420), "carb": (50, 60), "protein": (4, 7), "fat": (14, 18)},
    "imarti": {"kcal": (390, 450), "carb": (55, 65), "protein": (4, 6), "fat": (15, 20)},
    "jalebi": {"kcal": (380, 440), "carb": (60, 70), "protein": (3, 5), "fat": (12, 17)},
    "kachori": {"kcal": (330, 400), "carb": (35, 45), "protein": (6, 9), "fat": (16, 22)},
    "kadai_paneer": {"kcal": (180, 240), "carb": (8, 13), "protein": (8, 11), "fat": (12, 17)},
    "kadhi_pakoda": {"kcal": (160, 210), "carb": (15, 22), "protein": (5, 8), "fat": (8, 13)},
    "kajjikaya": {"kcal": (400, 460), "carb": (50, 60), "protein": (5, 8), "fat": (17, 23)},
    "kakinada_khaja": {"kcal": (420, 480), "carb": (55, 65), "protein": (4, 7), "fat": (18, 24)},
    "kalakand": {"kcal": (340, 410), "carb": (40, 50), "protein": (8, 11), "fat": (15, 21)},
    "karela_bharta": {"kcal": (80, 110), "carb": (8, 12), "protein": (2, 4), "fat": (4, 7)},
    "kofta": {"kcal": (240, 300), "carb": (12, 18), "protein": (8, 12), "fat": (16, 22)},
    "kuzhi_paniyaram": {"kcal": (180, 230), "carb": (28, 36), "protein": (4, 6), "fat": (5, 9)},
    "lassi": {"kcal": (90, 130), "carb": (10, 16), "protein": (3, 5), "fat": (3, 6)},
    "ledikeni": {"kcal": (320, 380), "carb": (45, 55), "protein": (5, 8), "fat": (12, 17)},
    "litti_chokha": {"kcal": (220, 280), "carb": (30, 40), "protein": (8, 12), "fat": (8, 13)},
    "lyangcha": {"kcal": (340, 410), "carb": (45, 55), "protein": (5, 8), "fat": (14, 20)},
    "maach_jhol": {"kcal": (110, 150), "carb": (3, 8), "protein": (15, 20), "fat": (3, 7)},
    "makki_di_roti_sarson_da_saag": {"kcal": (220, 280), "carb": (28, 38), "protein": (6, 9), "fat": (9, 14)},
    "malapua": {"kcal": (350, 420), "carb": (45, 55), "protein": (4, 7), "fat": (15, 21)},
    "misi_roti": {"kcal": (290, 340), "carb": (45, 55), "protein": (8, 11), "fat": (6, 10)},
    "misti_doi": {"kcal": (180, 230), "carb": (25, 33), "protein": (4, 7), "fat": (5, 9)},
    "modak": {"kcal": (260, 320), "carb": (40, 50), "protein": (3, 5), "fat": (9, 14)},
    "mysore_pak": {"kcal": (490, 560), "carb": (55, 65), "protein": (4, 7), "fat": (25, 33)},
    "naan": {"kcal": (290, 340), "carb": (50, 58), "protein": (8, 11), "fat": (5, 9)},
    "navrattan_korma": {"kcal": (180, 240), "carb": (12, 18), "protein": (5, 8), "fat": (11, 16)},
    "palak_paneer": {"kcal": (130, 170), "carb": (5, 10), "protein": (6, 9), "fat": (8, 12)},
    "paneer_butter_masala": {"kcal": (200, 260), "carb": (8, 14), "protein": (8, 11), "fat": (14, 19)},
    "phirni": {"kcal": (180, 230), "carb": (28, 36), "protein": (4, 6), "fat": (5, 9)},
    "pithe": {"kcal": (280, 340), "carb": (40, 50), "protein": (4, 7), "fat": (10, 15)},
    "poha": {"kcal": (130, 180), "carb": (22, 30), "protein": (2, 4), "fat": (3, 6)},
    "poornalu": {"kcal": (380, 450), "carb": (50, 60), "protein": (5, 8), "fat": (16, 22)},
    "pootharekulu": {"kcal": (380, 450), "carb": (55, 65), "protein": (3, 5), "fat": (14, 20)},
    "qubani_ka_meetha": {"kcal": (200, 260), "carb": (40, 50), "protein": (2, 4), "fat": (3, 7)},
    "rabri": {"kcal": (240, 300), "carb": (28, 38), "protein": (7, 10), "fat": (10, 15)},
    "ras_malai": {"kcal": (210, 270), "carb": (28, 38), "protein": (6, 9), "fat": (8, 13)},
    "rasgulla": {"kcal": (180, 230), "carb": (35, 45), "protein": (4, 7), "fat": (1, 4)},
    "sandesh": {"kcal": (250, 310), "carb": (30, 40), "protein": (8, 12), "fat": (9, 14)},
    "shankarpali": {"kcal": (450, 520), "carb": (55, 65), "protein": (6, 9), "fat": (20, 27)},
    "sheer_korma": {"kcal": (240, 300), "carb": (30, 40), "protein": (5, 8), "fat": (10, 15)},
    "sheera": {"kcal": (320, 390), "carb": (40, 50), "protein": (5, 8), "fat": (13, 19)},
    "shrikhand": {"kcal": (260, 320), "carb": (35, 45), "protein": (5, 8), "fat": (9, 14)},
    "sohan_halwa": {"kcal": (440, 510), "carb": (50, 60), "protein": (4, 7), "fat": (22, 30)},
    "sohan_papdi": {"kcal": (450, 520), "carb": (55, 65), "protein": (5, 8), "fat": (20, 27)},
    "sutar_feni": {"kcal": (440, 510), "carb": (55, 65), "protein": (4, 7), "fat": (20, 27)},
    "unni_appam": {"kcal": (260, 320), "carb": (38, 48), "protein": (3, 5), "fat": (10, 15)},
}

# Allergen badges per dish: red = contains (high risk), yellow = may contain / uncertain,
# green = safe / not present. Tracked allergens: peanuts, dairy, gluten.
ALLERGEN_HARDCODED = {
    "adhirasam":          {"peanuts": "green",  "dairy": "yellow", "gluten": "green"},
    "aloo_gobi":          {"peanuts": "green",  "dairy": "yellow", "gluten": "green"},
    "aloo_matar":         {"peanuts": "green",  "dairy": "yellow", "gluten": "green"},
    "aloo_methi":         {"peanuts": "green",  "dairy": "yellow", "gluten": "green"},
    "aloo_shimla_mirch":  {"peanuts": "green",  "dairy": "yellow", "gluten": "green"},
    "aloo_tikki":         {"peanuts": "green",  "dairy": "yellow", "gluten": "yellow"},
    "anarsa":             {"peanuts": "green",  "dairy": "yellow", "gluten": "green"},
    "ariselu":            {"peanuts": "green",  "dairy": "green",  "gluten": "green"},
    "bandar_laddu":       {"peanuts": "green",  "dairy": "red",    "gluten": "green"},
    "basundi":            {"peanuts": "yellow", "dairy": "red",    "gluten": "green"},
    "bhatura":            {"peanuts": "green",  "dairy": "yellow", "gluten": "red"},
    "bhindi_masala":      {"peanuts": "green",  "dairy": "yellow", "gluten": "green"},
    "biryani":            {"peanuts": "green",  "dairy": "yellow", "gluten": "green"},
    "boondi":             {"peanuts": "green",  "dairy": "green",  "gluten": "green"},
    "butter_chicken":     {"peanuts": "yellow", "dairy": "red",    "gluten": "green"},
    "chak_hao_kheer":     {"peanuts": "green",  "dairy": "red",    "gluten": "green"},
    "cham_cham":          {"peanuts": "green",  "dairy": "red",    "gluten": "green"},
    "chana_masala":       {"peanuts": "green",  "dairy": "green",  "gluten": "green"},
    "chapati":            {"peanuts": "green",  "dairy": "yellow", "gluten": "red"},
    "chhena_kheeri":      {"peanuts": "green",  "dairy": "red",    "gluten": "green"},
    "chicken_razala":     {"peanuts": "yellow", "dairy": "red",    "gluten": "green"},
    "chicken_tikka":      {"peanuts": "green",  "dairy": "red",    "gluten": "green"},
    "chicken_tikka_masala": {"peanuts": "yellow", "dairy": "red",  "gluten": "green"},
    "chikki":             {"peanuts": "red",    "dairy": "green",  "gluten": "green"},
    "daal_baati_churma":  {"peanuts": "green",  "dairy": "red",    "gluten": "red"},
    "daal_puri":          {"peanuts": "green",  "dairy": "yellow", "gluten": "red"},
    "dal_makhani":        {"peanuts": "green",  "dairy": "red",    "gluten": "green"},
    "dal_tadka":          {"peanuts": "green",  "dairy": "yellow", "gluten": "green"},
    "dharwad_pedha":      {"peanuts": "green",  "dairy": "red",    "gluten": "green"},
    "doodhpak":           {"peanuts": "yellow", "dairy": "red",    "gluten": "green"},
    "double_ka_meetha":   {"peanuts": "yellow", "dairy": "red",    "gluten": "red"},
    "dum_aloo":           {"peanuts": "yellow", "dairy": "yellow", "gluten": "green"},
    "gajar_ka_halwa":     {"peanuts": "yellow", "dairy": "red",    "gluten": "green"},
    "gavvalu":            {"peanuts": "green",  "dairy": "yellow", "gluten": "red"},
    "ghevar":             {"peanuts": "yellow", "dairy": "red",    "gluten": "red"},
    "gulab_jamun":        {"peanuts": "green",  "dairy": "red",    "gluten": "yellow"},
    "imarti":             {"peanuts": "green",  "dairy": "green",  "gluten": "green"},
    "jalebi":             {"peanuts": "green",  "dairy": "yellow", "gluten": "red"},
    "kachori":            {"peanuts": "green",  "dairy": "yellow", "gluten": "red"},
    "kadai_paneer":       {"peanuts": "green",  "dairy": "red",    "gluten": "green"},
    "kadhi_pakoda":       {"peanuts": "green",  "dairy": "red",    "gluten": "green"},
    "kajjikaya":          {"peanuts": "yellow", "dairy": "yellow", "gluten": "red"},
    "kakinada_khaja":     {"peanuts": "green",  "dairy": "yellow", "gluten": "red"},
    "kalakand":           {"peanuts": "green",  "dairy": "red",    "gluten": "green"},
    "karela_bharta":      {"peanuts": "yellow", "dairy": "green",  "gluten": "green"},
    "kofta":              {"peanuts": "yellow", "dairy": "red",    "gluten": "yellow"},
    "kuzhi_paniyaram":    {"peanuts": "green",  "dairy": "green",  "gluten": "green"},
    "lassi":              {"peanuts": "green",  "dairy": "red",    "gluten": "green"},
    "ledikeni":           {"peanuts": "green",  "dairy": "red",    "gluten": "yellow"},
    "litti_chokha":       {"peanuts": "green",  "dairy": "yellow", "gluten": "red"},
    "lyangcha":           {"peanuts": "green",  "dairy": "red",    "gluten": "yellow"},
    "maach_jhol":         {"peanuts": "green",  "dairy": "green",  "gluten": "green"},
    "makki_di_roti_sarson_da_saag": {"peanuts": "green", "dairy": "red", "gluten": "yellow"},
    "malapua":            {"peanuts": "green",  "dairy": "red",    "gluten": "red"},
    "misi_roti":          {"peanuts": "green",  "dairy": "yellow", "gluten": "red"},
    "misti_doi":          {"peanuts": "green",  "dairy": "red",    "gluten": "green"},
    "modak":              {"peanuts": "green",  "dairy": "yellow", "gluten": "green"},
    "mysore_pak":         {"peanuts": "green",  "dairy": "red",    "gluten": "green"},
    "naan":               {"peanuts": "green",  "dairy": "yellow", "gluten": "red"},
    "navrattan_korma":    {"peanuts": "yellow", "dairy": "red",    "gluten": "green"},
    "palak_paneer":       {"peanuts": "green",  "dairy": "red",    "gluten": "green"},
    "paneer_butter_masala": {"peanuts": "yellow", "dairy": "red",  "gluten": "green"},
    "phirni":             {"peanuts": "yellow", "dairy": "red",    "gluten": "green"},
    "pithe":              {"peanuts": "green",  "dairy": "yellow", "gluten": "green"},
    "poha":               {"peanuts": "red",    "dairy": "green",  "gluten": "green"},
    "poornalu":           {"peanuts": "green",  "dairy": "yellow", "gluten": "green"},
    "pootharekulu":       {"peanuts": "green",  "dairy": "red",    "gluten": "green"},
    "qubani_ka_meetha":   {"peanuts": "green",  "dairy": "yellow", "gluten": "green"},
    "rabri":              {"peanuts": "yellow", "dairy": "red",    "gluten": "green"},
    "ras_malai":          {"peanuts": "yellow", "dairy": "red",    "gluten": "green"},
    "rasgulla":           {"peanuts": "green",  "dairy": "red",    "gluten": "green"},
    "sandesh":            {"peanuts": "green",  "dairy": "red",    "gluten": "green"},
    "shankarpali":        {"peanuts": "green",  "dairy": "red",    "gluten": "red"},
    "sheer_korma":        {"peanuts": "yellow", "dairy": "red",    "gluten": "red"},
    "sheera":             {"peanuts": "green",  "dairy": "red",    "gluten": "red"},
    "shrikhand":          {"peanuts": "yellow", "dairy": "red",    "gluten": "green"},
    "sohan_halwa":        {"peanuts": "yellow", "dairy": "red",    "gluten": "red"},
    "sohan_papdi":        {"peanuts": "green",  "dairy": "red",    "gluten": "yellow"},
    "sutar_feni":         {"peanuts": "yellow", "dairy": "red",    "gluten": "red"},
    "unni_appam":         {"peanuts": "green",  "dairy": "yellow", "gluten": "green"},
}


def build(metadata_csv) -> dict:
    classes = sorted(NUTRITION_HARDCODED)
    meta = dish_metadata(classes, metadata_csv)
    table = {}
    for c in classes:
        m = meta[c]
        table[c] = {
            "diet": DIET_VOCAB[m["diet"]] if m["diet"] >= 0 else "unknown",
            "course": COURSE_VOCAB[m["course"]] if m["course"] >= 0 else "unknown",
            "region": m["region"],
            "allergens": ALLERGEN_HARDCODED[c],
            "provenance": {"nutrition_source": "IFCT-2017-est", "match_method": "hardcoded",
                           "allergen_source": "hardcoded",
                           "labels_from": f"Indian Food 101: {m['matched']}" if m["matched"] else "missing"},
        }
        for key, (low, high) in NUTRITION_HARDCODED[c].items():
            table[c][key] = {"point": (low + high) / 2, "low": low, "high": high}
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--metadata", required=True, help="indian_food.csv from Kaggle nehaprabhavalkar/indian-food-101")
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "nutrition" / "nutrition_db.json"))
    args = p.parse_args()
    table = build(args.metadata)
    Path(args.out).write_text(json.dumps(table, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(table)} dishes to {args.out}")
