SINIFLAR = ["yangin", "sel", "yikim", "normal"]
SINIF_ID = {s: i for i, s in enumerate(SINIFLAR)}

AIDER_TO_CLASS = {
    "fire": "yangin",
    "flooded_areas": "sel",
    "collapsed_building": "yikim",
    "normal": "normal",
    "traffic_incident": None,   # dışarıda
}