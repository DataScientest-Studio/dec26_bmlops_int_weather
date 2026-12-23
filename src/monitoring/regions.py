"""Location -> region grouping used for segmented monitoring (Track A).

These are our own coarse groups (geography + climate type), NOT an official classification. They are deliberately
few so that each group gets enough daily observations to be evaluated. Edit the dict to change the grouping; a test
checks that every location of the dataset is covered.
"""
from typing import Dict

REGIONS: Dict[str, tuple] = {
    "Tropical north": ("Darwin", "Katherine", "Cairns", "Townsville"),
    "Subtropical east": ("Brisbane", "GoldCoast", "CoffsHarbour", "NorfolkIsland"),
    "NSW coast": ("Sydney", "SydneyAirport", "BadgerysCreek", "Penrith", "Richmond", "NorahHead",
                  "Newcastle", "Williamtown", "Wollongong"),
    "Southeast inland": ("Canberra", "Tuggeranong", "MountGinini", "Albury", "WaggaWagga", "Cobar", "Moree"),
    "Victoria": ("Melbourne", "MelbourneAirport", "Watsonia", "Ballarat", "Bendigo", "Sale", "Portland",
                 "Dartmoor", "Nhil", "Mildura"),
    "South Australia": ("Adelaide", "MountGambier", "Nuriootpa"),
    "Southwest WA": ("Perth", "PerthAirport", "PearceRAAF", "Albany", "Witchcliffe", "Walpole", "SalmonGums"),
    "Tasmania": ("Hobart", "Launceston"),
    "Arid interior": ("AliceSprings", "Uluru", "Woomera"),
}

REGION_BY_LOCATION: Dict[str, str] = {loc: region for region, locs in REGIONS.items() for loc in locs}
UNKNOWN_REGION = "Unmapped"


def region_of(location) -> str:
    return REGION_BY_LOCATION.get(location, UNKNOWN_REGION)
