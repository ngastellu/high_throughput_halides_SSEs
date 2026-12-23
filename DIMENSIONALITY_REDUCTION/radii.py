"""Load the table of ionic radii (radii.json, located next to this file) into RADII_DICT."""

import json

from pathlib import Path
radii_json = Path(__file__).parent / 'radii.json'
RADII_DICT = json.load(open(radii_json, 'rb'))




