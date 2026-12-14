#!/usr/bin/env python
import os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                 "ncgl-data", "8_li_doping", "mqa_cells")
ORDER = ["BPhen", "BCP", "EA1-2-AA3", "EA1-3-AA3", "EA2-1-AA3", "EA2-5-AA2",
         "EA3-1-AA3", "EA3-3-AA3", "EA4-1-AA3", "EA4-5-AA3", "EA5-13-AA3", "EA5-14-AA3"]
CELL = {h: os.path.join(R, h, "bulk_final.lmp") for h in ORDER}
NAME = {h: h for h in ORDER}
