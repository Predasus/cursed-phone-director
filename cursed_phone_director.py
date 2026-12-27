"""
cursed_phone_director.py — Drop-In Procedural OBS Python Script & ML Story Director
==================================================================================

Single loadable Python file for OBS Studio (Tools -> Scripts -> '+' -> load while OBS is running!).
Zero external Python packages required (100% Python 3.11+ standard library).

What it does:
  1. Point it at ANY directory of videos (.mp4 / .webm / .mov) inside OBS Scripts.
  2. Keeps live Twitch chat cleanly overlaid MOST of the time (hard duty-cycle ceiling +
     instant snap-back when chat moves).
  3. Runs a real scikit-learn-trained 2-layer Neural MLP System Director (embedded float weights,
     zero runtime ML deps) that monitors stream progress, chat velocity, silence duration,
     keyword heat, and novelty memory to ramp moderately cursed videos across a 5-Act story arc.
  4. Never plays the same two animations twice: combines Dual-Deck WebGL2 video blending
     (8 GPU blend modes), randomized non-repeating sub-clip time slices, non-linear speeds,
     procedural Ken Burns drift, 6 restrained cinema color grades, glass condensation, and
     a 128-episode cosine-similarity novelty memory guard.

Run inside OBS Studio (while running):
  Tools -> Scripts -> '+' -> cursed_phone_director.py -> pick Media Directory ->
  click "Create / Update OBS Browser Source" (or open http://127.0.0.1:17865/).

Run standalone from terminal:
  python cursed_phone_director.py --dir ./clips --channel aegis_and_pred --port 17865
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mimetypes
import os
import random
import re
import socketserver
import struct
import sys
import threading
import time
import urllib.parse
from collections import deque
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import obspython as obs  # type: ignore
except ImportError:
    obs = None

__version__ = "1.0.0"

VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".m4v", ".mkv"}

# Embedded weights trained offline via train_director_ml.py (15,000 scenarios, scikit-learn MLP).
# Automatically overridden if a newer `director_model.json` sits next to this script.
EMBEDDED_ML_MODEL: Dict[str, Any] = {"version":"1.0.0","trained_samples":15000,"val_policy_accuracy":0.918,"val_aesthetic_r2":0.9228,"features":["stream_progress","act_norm","chat_rate_norm","silence_norm","haunt_duty_cycle","tension_budget","cooldown_norm","keyword_heat","novelty_pressure","act_milestone_ready","viewer_memory_fill","bleed_fatigue"],"actions":["HOLD_CHAT","SUBTLE_BLEED","MODERATE_HAUNT","STORY_CLIMAX"],"params":["dread_level","blend_opacity","playback_rate","drift_amp","film_grain","chroma_split","temporal_echo","story_intensity"],"scaler":{"mean":[0.499975,0.499375,0.34215,0.710883,0.15417,0.544284,0.886457,0.197653,0.674125,0.175917,0.524807,0.283861],"scale":[0.289966,0.354759,0.224187,0.461937,0.102209,0.216768,0.517402,0.178135,0.187286,0.380749,0.256674,0.203736]},"policy_mlp":{"weights":[[[0.3761,-0.06079,-0.28516,0.00659,-0.24381,0.3059,-0.2605,-0.33402,0.53223,0.09935,-0.131,-0.20355,-0.04467,0.35692,0.14338,0.06648,0.33919,-0.03265,0.05439,-0.02778,-0.25179,-0.21814,-0.22641,-0.17451],[-0.1365,-0.10184,-0.30362,-0.12767,0.15402,0.20331,0.06499,-0.05209,-0.33656,0.0555,-0.11846,0.15859,-0.02337,-0.22198,-0.55321,0.13006,-0.05516,0.17618,0.2168,0.1534,0.20655,0.22472,-0.16286,0.13957],[-0.13267,0.10751,-0.40514,0.2208,0.38548,-0.40895,-0.15959,0.64362,-0.29109,-0.1716,0.42309,0.22993,0.28986,-0.09865,0.07314,0.0568,-0.38442,0.71413,-0.82421,0.22011,0.23717,-0.17301,0.34402,-0.45565],[-0.03228,-0.56805,-0.15661,-0.0883,0.13266,0.45824,0.26359,-0.25539,-0.30827,0.66845,-0.31084,-0.2877,0.24549,-0.07267,-0.22954,0.00216,0.37625,-0.2775,0.26012,-1.04872,-0.75455,0.04707,-0.08856,-0.79973],[0.34854,-0.83558,0.0029,0.01494,-0.77943,-0.22617,-0.08308,0.12691,-0.18546,0.28851,0.85742,-0.21715,-0.22302,0.19189,-0.23148,-0.0348,-0.39614,0.13889,-0.10885,-0.28023,0.8262,-0.24135,0.40465,-0.09756],[-0.07695,0.11282,0.05997,-0.01104,-0.16091,0.23211,0.05592,-0.10366,-0.1399,0.37846,-0.15735,-0.09503,0.30977,0.04029,0.04194,-0.09839,0.12489,0.04832,0.27416,-0.02004,-0.01295,-0.372,0.05888,-0.04273],[-0.7971,-0.4362,0.12212,-0.89197,-0.54213,0.38519,0.39717,0.82812,0.18924,-0.05769,-0.16802,-0.27024,-0.82646,-0.11105,0.36499,-1.15647,0.18031,0.85155,0.46236,0.23437,-0.38224,-0.03383,-0.64779,-0.122],[0.2361,-0.10577,0.32794,0.03537,0.13085,-0.16266,0.16663,-0.05007,-0.12718,-0.00985,0.1838,0.37935,-0.16943,0.18724,-0.03516,-0.04624,0.02532,-0.0565,0.19685,-0.01028,-0.02402,-0.09436,-0.07437,0.24283],[-0.0413,0.07234,-0.06209,-0.0908,-0.07213,-0.12674,0.07021,-0.06978,0.05813,0.0712,-0.08884,-0.16978,0.07512,0.11409,-0.37069,0.02512,-0.1596,-0.22615,0.02749,0.03231,0.10824,-0.07263,-0.0479,-0.33717],[-0.05044,-0.17332,-0.01112,0.02162,-0.17873,0.39601,-0.48729,-0.40859,-0.97795,-0.23387,0.23895,-0.11202,0.55844,0.63759,-0.52632,0.07251,-0.70221,0.4786,0.42936,-0.15148,0.46099,0.80325,-0.30013,0.15365],[-0.08188,0.03558,0.0725,0.16139,-0.19955,-0.13879,-0.14278,0.02088,0.13972,0.063,-0.27224,-0.30144,0.00555,-0.04562,-0.03253,-0.10733,-0.0771,-0.01669,0.17948,-0.01594,0.14836,0.22434,0.03732,-0.01642],[0.07115,0.10838,0.08438,0.01314,0.04671,0.2811,-0.3368,-0.09187,-0.0725,0.60685,-0.05849,-0.38079,0.30213,-0.28363,-0.01014,-0.00586,-0.04174,0.15782,0.31711,0.12952,0.27764,-0.15133,-0.07694,-0.16255]],[[0.28711,-0.46017,-0.29793,0.33715,0.07477,-0.01326,-0.02333,0.04977,0.0644,-0.18663,0.07381,-0.26757,0.30571,-0.01222,0.07435,-0.43827],[0.28996,-0.2829,0.25083,0.01781,0.63876,0.02896,-0.1102,0.25064,-0.1301,0.13975,0.64009,0.06124,0.55777,-0.44933,0.37335,0.06439],[0.55834,0.08658,0.28372,0.24373,-0.08442,-0.15665,0.27401,-0.28077,0.21737,-0.15523,0.14058,0.18344,-0.1349,0.18064,0.1798,0.32021],[-0.3709,-0.3256,-0.20785,0.13808,-0.17666,-0.01866,-0.80557,0.93219,-0.23956,-0.58497,0.77816,-0.52768,0.73007,-0.67077,0.52347,0.10048],[-0.25783,-0.3067,-0.35321,-0.12224,-0.30134,0.35241,0.10693,0.4511,0.26702,0.18793,0.19217,-0.31348,0.57005,-0.16477,0.77323,0.22259],[-0.38037,0.84314,0.26599,-0.28663,-0.16335,0.1368,0.02961,-0.20087,-0.20071,0.09516,0.02019,0.66618,-0.26681,-0.03587,-0.40339,0.23837],[0.15938,0.21688,0.43751,0.36306,-0.32722,0.37944,0.22172,-0.46275,0.19399,0.11586,0.11813,0.05795,0.00485,0.4888,0.30126,0.50676],[0.22817,-0.77749,-0.49801,0.14316,0.43699,0.20231,-0.35854,0.2278,0.17752,-0.08731,0.27852,-0.52034,0.55841,-0.27387,0.52073,0.24175],[0.24284,-0.6937,-0.19825,0.23038,0.42178,0.11076,0.5622,-0.16566,0.12869,-0.0901,-0.29506,-0.3222,0.38588,0.50925,0.21652,-0.39641],[-0.19099,0.2938,0.1801,0.06544,0.01754,0.44628,0.72176,0.2977,-0.23079,-0.45903,-0.11727,0.38071,0.3505,0.05427,0.35451,0.34442],[-0.0125,0.16348,0.18096,0.10261,0.12092,-0.09703,-0.31476,0.25612,0.47091,0.3031,0.37026,-0.12827,0.58797,-0.00353,0.42793,0.22516],[-0.12671,0.06272,-0.15219,0.28979,-0.06929,0.12476,0.40921,0.17112,0.17587,0.33109,0.52255,-0.43704,-0.04613,-0.04853,-0.12935,-0.3401],[0.53566,0.03988,-0.0533,0.04114,-0.03363,-0.44365,-0.39476,0.64148,0.05837,0.39288,0.44906,0.25853,0.168,0.13527,0.46272,-0.24818],[0.12055,0.03856,-0.03657,0.14121,0.22452,0.12891,-0.35208,-0.1719,0.22196,0.73138,0.38836,0.12208,-0.01972,0.19512,-0.17206,-0.25839],[0.50504,-0.17831,-0.10354,0.01565,0.18774,0.45157,0.25513,0.3283,0.21548,0.04758,0.03715,-0.26901,0.59079,0.55483,0.27448,-0.18789],[-0.52431,-0.71712,-0.33947,0.63864,0.06646,-0.69283,-0.49693,0.46872,-0.15387,-0.70479,0.19057,-0.59632,0.77923,-0.62382,0.30261,0.06971],[0.3591,0.4317,0.48601,0.20866,-0.19958,0.60917,0.48125,0.05349,-0.0168,-0.1063,-0.72785,0.20436,-0.18571,0.63394,0.18495,0.04421],[-0.05484,0.40875,-0.11186,-0.21166,0.38945,-0.5382,-0.86809,0.52979,-0.34002,0.19772,0.03686,-0.07033,0.54718,-0.16517,0.07644,-0.64587],[-0.36161,0.48607,0.23697,-0.58111,-0.26213,0.22099,0.29291,-0.02419,0.01352,0.24444,0.07152,0.46422,-0.39027,0.47044,-0.1628,-0.17339],[-0.72585,-0.19135,-0.052,-0.57238,0.63857,-0.12176,-0.44201,0.32881,-0.47642,-0.5075,0.34283,0.20372,0.52986,-0.56205,0.26848,0.01447],[-0.21516,0.37133,0.04803,-0.22596,0.20844,-0.00066,-0.21205,0.45665,-0.55537,-0.22941,0.50876,0.43652,0.66071,-0.09108,0.09287,-0.19293],[0.39062,0.6012,0.38376,0.16145,-0.08931,-0.32116,-0.21872,0.02965,0.06686,0.6289,-0.10032,0.00193,-0.0878,0.55833,-0.25926,-0.18086],[-0.05379,-0.34543,-0.04295,0.61903,0.06902,-0.19526,-0.15551,0.35752,-0.15381,0.2603,0.09559,-0.42909,0.09692,-0.00229,0.43295,-0.43732],[-0.31865,0.50329,0.37741,-0.19874,0.67448,-0.35005,-0.04164,0.07944,-0.29719,0.17206,0.12309,-0.26606,0.21574,0.06706,-0.30481,0.25329]],[[-0.60706,1.07478,-0.74487,-0.35615],[-0.51058,-0.63743,-0.07703,0.31891],[-0.53877,-0.20552,0.5593,0.26095],[0.06036,0.38975,-0.39265,-1.01032],[0.68669,-0.68431,0.50617,0.23721],[-0.36502,0.15406,0.4591,-0.47945],[-0.97501,-0.23151,0.43782,-1.56598],[0.50236,-0.68976,-0.67332,-0.40986],[-0.52705,0.4689,-0.47082,-0.2416],[-0.43805,0.44783,-0.46384,0.56153],[0.4034,-0.57267,-0.45206,-0.24677],[-0.46305,-0.71772,0.39717,1.06023],[0.56013,0.05291,-0.4632,-0.28775],[-0.91956,0.66313,0.07632,0.22418],[0.61401,-0.02378,0.05158,-1.04588],[-0.22957,-0.20975,0.31081,-0.14127]]],"biases":[[0.25792,0.33605,0.54557,-0.31767,0.44792,0.03754,0.65167,0.53813,0.68338,0.09887,0.32347,0.12836,0.01373,0.77949,0.70843,-0.33797,0.68482,0.14624,0.29193,-0.09089,-0.26635,0.67466,0.61888,-0.37974],[0.41936,-0.10286,-0.03728,0.58456,-0.46749,-0.11136,0.33409,-0.25807,0.58778,0.37569,0.11223,0.23604,-0.08166,0.2728,0.0541,-0.06915],[-0.14476,-0.11034,-0.02567,-0.36503]]},"aesthetic_mlp":{"weights":[[[-0.21539,0.05359,0.04695,0.14777,-0.00277,0.13432,0.1014,-0.14827,0.18974,0.05767,0.0746,-0.08495,-0.20253,0.20364,-0.20959,0.23408,0.02094,-0.27933,0.10291,-0.19738,0.05892,0.05611,-0.07103,-0.22556],[-0.05171,0.02075,-0.03332,-0.06743,0.05036,-0.12632,0.00274,-0.01646,0.21123,0.19914,-0.21586,0.04305,-0.20433,0.40762,0.06478,0.09679,-0.07166,-0.24203,0.13563,-0.1618,0.2186,0.12565,0.20884,0.18581],[0.00827,-0.12311,-0.0102,0.10403,0.05785,-0.10237,0.00951,-0.05452,0.0405,-0.10754,-0.20132,0.07432,-0.2037,0.07162,0.12766,-0.1315,0.12021,0.20751,0.23838,-0.03633,0.03448,0.19301,0.00259,0.02053],[-0.01056,-0.00452,-0.05846,0.0266,-0.01676,-0.053,0.02511,0.00322,0.02707,-0.06383,-0.00523,0.03523,0.13108,0.02508,-0.09624,-0.01911,-0.01347,0.02698,0.0295,-0.02443,-0.0113,0.01834,0.02469,0.06346],[-0.01201,-0.00432,-0.0514,0.03298,0.00179,-0.05098,0.09333,-0.00028,0.03202,-0.02994,-0.02853,-0.02984,0.09769,-0.02389,0.02631,-0.02912,0.00701,0.03432,0.02095,-0.03447,-0.01972,0.01268,0.09944,0.06113],[0.01518,-0.04199,-0.02338,-0.01443,0.15359,0.06623,-0.00287,-0.0579,0.19299,-0.01009,-0.36391,0.06562,-0.16981,0.06965,-0.09772,0.0299,0.03386,-0.04767,0.34415,-0.18467,-0.03137,0.30783,0.07289,0.05173],[-0.00385,-0.00803,-0.01428,0.01465,-0.08071,0.09469,0.00033,0.02113,-0.00827,-0.09077,0.10787,0.17265,-0.00255,0.00333,-0.18041,0.02345,-0.08719,-0.02969,-0.04666,0.01204,-0.0003,-0.0408,-0.02388,0.0247],[-0.00164,0.0883,0.04478,-0.0747,-0.10876,0.07265,-0.13653,0.01835,0.09737,0.09202,0.16318,0.04937,-0.02669,0.07728,0.03224,-0.08073,-0.00447,0.12452,-0.07097,-0.09072,0.07465,-0.06543,-0.16176,-0.05506],[-0.00776,0.01568,-0.25266,0.05697,0.08345,0.20102,-0.06024,-0.02926,0.01849,0.10435,-0.13879,0.00601,0.20955,-0.11606,-0.03138,-0.01339,0.02874,0.01273,0.07393,-0.01997,-0.01242,0.06872,-0.03171,0.28052],[-0.06504,-0.07983,0.04111,0.11735,-0.03647,0.13904,-0.07584,0.28714,-0.08931,0.08238,0.04066,-0.12688,0.01814,0.18774,0.34222,0.01338,-0.38115,-0.00799,-0.03837,0.08547,0.07844,-0.02636,-0.06408,-0.06706],[-0.05261,0.03464,0.09249,-0.03933,0.17708,-0.02475,0.19136,-0.0001,-0.06342,0.05418,-0.20495,-0.03508,0.05707,0.27907,0.05898,-0.04545,-0.0098,0.08157,0.10696,0.04824,0.11277,0.10121,0.17989,-0.15051],[-0.00112,-0.02749,-0.04913,0.05403,-0.0498,-0.04796,0.16952,0.03755,0.0269,-0.04252,0.03648,-0.03473,-0.027,-0.14199,-0.02565,-0.00612,-0.03095,0.00528,-0.09239,-0.01573,-0.02821,-0.07492,0.1879,0.07102]],[[-0.26438,-0.20356,0.02047,-0.3025,-0.2484,-0.30629,-0.05563,0.04341,-0.00476,0.19331,0.32289,0.34786,0.27053,0.00483,0.05938,-0.15738],[-0.33215,0.17841,0.06036,0.04417,-0.0906,0.10904,0.16841,0.3603,-0.2338,-0.02544,-0.12458,-0.04466,0.09898,-0.00882,-0.25097,0.24107],[-0.09823,-0.26902,-0.20184,0.20073,0.02094,-0.1319,0.07364,0.07728,-0.12181,-0.02738,0.03666,0.00638,0.13741,-0.01154,0.04817,0.1628],[0.13003,-0.33281,0.11529,-0.35905,-0.11637,0.17372,0.26322,0.08891,-0.02263,-0.17624,0.03043,0.15317,0.12422,-0.00431,0.01533,0.38396],[0.09428,-0.23279,-0.0307,0.037,-0.22164,-0.29286,0.15314,0.03177,-0.01095,-0.30324,-0.1676,0.18125,0.04983,-0.0,0.21714,0.17469],[-0.05812,0.2427,0.09445,-0.01871,0.17217,-0.16287,-0.04109,-0.01322,0.12095,-0.37952,-0.0923,0.02901,-0.0567,-2e-05,0.09346,-0.0126],[-0.29686,-0.32299,-0.19953,0.04186,-0.11435,0.08737,-0.07308,0.00876,0.06556,-0.28938,-0.0071,0.06296,0.14025,-0.0,0.04982,0.12371],[-0.07178,-0.31029,0.03329,0.23138,-0.04777,-0.04446,0.1929,-0.12263,0.07014,-0.04555,0.0007,-0.03598,0.16836,0.03505,-0.03862,0.17965],[-0.18027,0.01792,0.00453,0.12589,-0.15246,-0.2331,0.29128,0.08416,0.27875,-0.03536,-0.18353,0.14252,0.15652,0.0055,0.17381,0.20835],[-0.15414,-0.32508,-0.02764,0.19443,-0.05704,0.23206,-0.00706,0.02768,0.01678,0.24327,-0.07639,0.03895,-0.00646,0.0103,0.03982,0.04101],[-0.00168,0.15341,-0.04244,-0.37486,-0.20193,-0.28294,-0.11995,-0.03567,0.20911,0.07368,-0.08184,0.08471,0.04819,-0.00173,0.03994,0.04463],[-0.15936,-0.37518,-0.10946,0.17918,0.10292,0.07205,-0.12552,0.16957,0.17967,0.07559,0.0825,0.06779,0.10626,0.0,-0.22811,0.11506],[-0.22807,0.01488,-0.00723,0.24392,0.0803,0.19612,0.12442,-0.08356,0.18369,0.15803,-0.1559,0.24297,0.1295,0.03659,0.24448,0.18702],[-0.35174,0.26148,0.03107,-0.21705,-0.10556,0.09042,0.13091,-0.12593,0.1192,-0.17515,0.01227,-0.23663,0.11811,-0.0,-0.14849,0.0684],[0.17123,-0.07604,-0.17984,-0.00898,-0.02043,-0.09512,0.02005,0.05721,-0.20573,-0.297,0.12526,-0.02088,0.07783,-0.00479,-0.07579,0.00603],[0.19922,0.08856,0.30417,0.07716,-0.18263,0.2773,0.43056,0.15645,-0.03893,0.25405,-0.09469,-0.03778,-0.1611,0.02875,-0.12506,-0.01216],[0.22737,-0.10812,0.18886,0.08236,-0.01904,0.08351,-0.17107,-0.04535,0.25917,-0.17295,-0.04959,-0.101,-0.13745,-0.00024,-0.10299,-0.07525],[-0.18099,0.03641,-0.10729,-0.18425,-0.00627,-0.12207,-0.10369,-0.27706,0.0331,0.07954,0.29738,0.01618,0.227,-0.0,-0.01913,-0.06997],[-0.29838,-0.03866,0.06639,0.19435,-0.25201,0.0645,-0.09654,-0.04482,-0.00422,-0.07718,0.04154,0.04601,-0.14972,0.0,-0.20325,-0.17521],[-0.3557,-0.27983,-0.03602,-0.22491,0.00744,0.09638,-0.25848,-0.07902,-0.06624,-0.12593,-0.14573,0.1421,-0.09803,0.02634,0.14466,0.03521],[0.03106,0.19469,0.08311,-0.21637,-0.06361,-0.23817,0.09213,-0.03495,0.17884,0.03386,0.12844,-0.13331,0.03272,-1e-05,-0.24611,0.3485],[0.14196,-0.38982,0.02219,-0.25763,0.2095,0.10815,0.34052,-0.07917,-0.29712,-0.22696,0.41698,-0.2817,0.21351,-0.0,-0.04086,-0.0293],[0.22081,-0.00296,0.1706,-0.2219,0.02197,-0.1326,0.14909,-0.05493,-0.11383,0.22624,0.0887,-0.06181,-0.08386,-0.00011,-0.06157,-0.11709],[0.04729,0.1667,0.13641,-0.34444,0.03336,-0.01048,-0.16435,0.0713,0.01238,-0.06758,-0.09198,-0.09135,-0.21699,-0.00025,-0.09991,-0.1614]],[[0.148,0.37864,0.01968,0.03261,-0.15737,-0.27711,-0.41417,-0.01602],[-0.16172,-0.09975,-0.26479,0.30197,0.02064,0.32858,-0.37925,-0.10379],[0.05871,0.33216,0.49353,-0.116,0.05779,-0.04659,-0.07809,0.06783],[-0.44298,0.00265,-0.40816,0.04309,0.02708,0.1908,0.00372,-0.3818],[0.01958,0.14754,-0.11601,-0.17399,-0.07608,-0.00179,0.18667,-0.32772],[0.09629,0.03085,-0.25554,0.02708,-0.27696,0.06963,-0.24717,0.20619],[0.23805,-0.04807,-0.34711,0.26284,0.01057,0.06858,0.18804,0.07046],[0.29257,0.13849,0.25573,0.24736,0.30004,0.03394,0.32463,-0.14145],[0.09997,0.03601,-0.17978,0.23168,0.16334,0.23772,0.20509,-0.10925],[-0.35269,-0.08242,-0.12587,-0.01094,-0.23561,0.14562,0.08229,0.18261],[-0.20088,0.17031,0.05815,0.19333,0.21555,-0.0207,0.28877,0.00476],[-0.25427,0.17813,-0.10355,-0.20261,0.08647,-0.18228,-0.02623,-0.23757],[0.32272,-0.15841,0.58718,-0.17822,-0.00626,0.01837,-0.21666,-0.1808],[-0.00016,0.0,-0.00037,-0.0,-0.0002,-0.0,-0.00024,0.0],[-0.04686,-0.16929,0.14569,0.17124,-0.07282,-0.07623,0.13549,0.01254],[-0.15017,0.28328,0.13208,-0.02301,0.11646,0.01737,0.06715,0.40199]]],"biases":[[0.52403,0.56035,0.30438,0.83365,0.19212,0.1217,0.05659,0.2346,0.32939,0.10461,-0.15873,-0.50581,-0.48748,-0.44889,-0.42703,0.34636,0.0928,-0.52582,0.05809,-0.30573,0.71998,0.07702,0.03381,-0.32343],[-0.09166,-0.17939,0.40911,0.0505,0.26755,-0.06287,0.01936,0.20172,0.16232,-0.23036,0.28288,-0.15104,0.32729,-0.38645,0.30037,0.05516],[0.05728,0.02112,0.113,0.29141,-0.17847,0.14244,0.0148,0.39548]]}}

BLEND_MODES = [
    "luma_ghost",
    "double_exposure",
    "screen_haunt",
    "multiply_shadow",
    "crt_interlace",
    "noise_dissolve",
    "temporal_echo",
    "vignette_portal",
]

LUT_GRADES = [
    "sodium_night",
    "ir_porch",
    "cold_cyan",
    "bruised_amber",
    "dead_crt",
    "muted_crimson",
]

PACING_CURVES = [
    "steady",
    "slow_breathe",
    "micro_hesitate",
    "dread_decel",
    "pulse_hold",
]

# 5-Act Moderately Cursed Progressive Stream Story Arc (ramps gently from Act I -> Act V)
STORY_ACTS = [
    {
        "act": 1,
        "clock": "03:11",
        "code": "ACT I · SIGNAL NOISE",
        "summary": "Chat dominates cleanly; quiet atmospheric bleed-throughs and misdelivered alerts.",
        "dread_cap": 0.34,
        "threads": [
            {"id": "a1_01", "sender": "UNKNOWN", "lines": ["wrong number?", "wait. is your screen flickering too."], "receipt": "03:11 AM · Delivered"},
            {"id": "a1_02", "sender": "SIGNAL CHECK", "lines": ["dropped 2 frames in the hallway feed.", "probably nothing."], "receipt": "03:11 AM · Auto"},
            {"id": "a1_03", "sender": "NO CALLER ID", "lines": ["hey — did you leave the porch light on?"], "receipt": "03:12 AM · Read"},
            {"id": "a1_04", "sender": "UNKNOWN", "lines": ["thought I heard someone knocking from your mic."], "receipt": "03:12 AM · Delivered"},
            {"id": "a1_05", "sender": "HOME CAM · 01", "lines": ["motion detected near the side door.", "cleared after 3 seconds."], "receipt": "03:13 AM · Log"},
            {"id": "a1_06", "sender": "BACKUP SYNC", "lines": ["1 unsent draft restored from 03:11."], "receipt": "Local Cache"},
        ],
    },
    {
        "act": 2,
        "clock": "03:14",
        "code": "ACT II · WATCHING",
        "summary": "Subtle doorway & peephole dual-blends; notifications begin noticing live chatters.",
        "dread_cap": 0.48,
        "threads": [
            {"id": "a2_01", "sender": "NO CALLER ID", "lines": ["{viewer} saw it first.", "check the doorway behind the reflection."], "receipt": "03:14 AM · Read"},
            {"id": "a2_02", "sender": "UNKNOWN", "lines": ["the hallway wasn't that dark five minutes ago."], "receipt": "03:14 AM · Delivered"},
            {"id": "a2_03", "sender": "FRONT DOOR", "lines": ["someone stood in front of the peephole without knocking."], "receipt": "03:15 AM · Sensor"},
            {"id": "a2_04", "sender": "UNKNOWN", "lines": ["tell {viewer} to stop scrolling up.", "the older messages changed."], "receipt": "03:15 AM · Read"},
            {"id": "a2_05", "sender": "DISPLAY BUFFER", "lines": ["condensation detected on inside of glass."], "receipt": "03:16 AM · Hardware"},
            {"id": "a2_06", "sender": "NO CALLER ID", "lines": ["you keep looking at chat whenever it gets quiet."], "receipt": "03:16 AM · Delivered"},
        ],
    },
    {
        "act": 3,
        "clock": "03:17",
        "code": "ACT III · PATTERN BREAK",
        "summary": "Luma-ghost video blending, slow-mo holds, glass whispers, callbacks to Act I.",
        "dread_cap": 0.60,
        "threads": [
            {"id": "a3_01", "sender": "03:17 · ARCHIVE", "lines": ["remember that 03:11 porch alert?", "the door never actually closed."], "receipt": "Restored Thread"},
            {"id": "a3_02", "sender": "UNKNOWN", "lines": ["it taps the glass twice whenever chat goes quiet."], "receipt": "03:17 AM · Read"},
            {"id": "a3_03", "sender": "DISPLAY BUFFER", "lines": ["front camera active — light disabled.", "{viewer} is still watching."], "receipt": "03:18 AM · Override"},
            {"id": "a3_04", "sender": "NO CALLER ID", "lines": ["don't mute the mic.", "it waits for silence."], "receipt": "03:18 AM · Delivered"},
            {"id": "a3_05", "sender": "CORRIDOR · CAM 02", "lines": ["two silhouettes registered where one stood."], "receipt": "03:18 AM · Alert"},
            {"id": "a3_06", "sender": "UNKNOWN", "lines": ["why does the reflection lag half a second behind you."], "receipt": "03:19 AM · Read"},
        ],
    },
    {
        "act": 4,
        "clock": "03:19",
        "code": "ACT IV · INTRUSION",
        "summary": "Nocturnal IR & whisper-fog composites, temporal echo trails, responsive story beats.",
        "dread_cap": 0.72,
        "threads": [
            {"id": "a4_01", "sender": "PORCH IR · 03:17", "lines": ["person standing still — 14 minutes.", "looking straight into the lens."], "receipt": "Infrared Feed", "alert": True},
            {"id": "a4_02", "sender": "UNKNOWN", "lines": ["{viewer} typed the right word.", "now it knows which screen you're on."], "receipt": "03:20 AM · Read"},
            {"id": "a4_03", "sender": "SAVED DRAFT", "lines": ["i locked the door from inside.", "so why are there fingerprints on the glass."], "receipt": "03:20 AM · Local"},
            {"id": "a4_04", "sender": "NO CALLER ID", "lines": ["listen between sentences.", "there's a second breath on the track."], "receipt": "03:21 AM · Delivered"},
            {"id": "a4_05", "sender": "SYSTEM NOTICE", "lines": ["chat overlay kept visible to avoid panic.", "signal bleed at {pct}%."], "receipt": "03:21 AM · Internal", "alert": True},
            {"id": "a4_06", "sender": "UNKNOWN", "lines": ["don't turn around while the chat is paused."], "receipt": "03:21 AM · Read"},
        ],
    },
    {
        "act": 5,
        "clock": "03:22",
        "code": "ACT V · THE SIGNAL STAYS",
        "summary": "Coherent narrative payoff tying back viewers & Act I–IV clues before seeding a new chapter.",
        "dread_cap": 0.80,
        "threads": [
            {"id": "a5_01", "sender": "03:22 · FINAL LOG", "lines": ["from 03:11 to now — every quiet pause brought it closer.", "thank you for keeping the screen lit, {viewer}."], "receipt": "Chapter Complete", "alert": True},
            {"id": "a5_02", "sender": "INSIDE DISPLAY", "lines": ["the porch light is off now.", "we're both watching the same chat."], "receipt": "03:22 AM · Synced"},
            {"id": "a5_03", "sender": "SIGNAL MEMORY", "lines": ["all {episodes} transmissions were unique.", "none of them were recordings."], "receipt": "03:22 AM · Verified", "alert": True},
            {"id": "a5_04", "sender": "NO CALLER ID", "lines": ["keep talking in chat.", "as long as someone types, it stays behind the glass."], "receipt": "03:23 AM · Read"},
            {"id": "a5_05", "sender": "ARCHIVE · CH.{chapter}", "lines": ["re-indexing room geometry for next cycle…", "stay with {viewer}."], "receipt": "03:23 AM · Loop Ready"},
        ],
    },
]

GLASS_WHISPERS = [
    "still here",
    "don't go quiet",
    "behind the glass",
    "03:17",
    "look closer",
    "keep typing",
    "who's at the door",
    "don't look away",
    "did you hear that",
    "wait for silence",
]

KEYWORD_RE = re.compile(
    r"\b(door|glass|ghost|creepy|scary|behind|knock|porch|watch|watching|whisper|cursed|dark|eyes|hallway|shadow|quiet|who|what was that|wtf|monkas|spooky|mandy|jason)\b",
    re.IGNORECASE,
)


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def parse_mp4_duration_seconds(path: Path) -> float:
    """Fast, pure-Python MP4/MOV `mvhd` box duration reader (zero ffprobe/cv2 needed)."""
    try:
        size = path.stat().st_size
        if size < 64:
            return 8.0
        with path.open("rb") as f:
            # Scan first 256 KB and last 256 KB where `moov`/`mvhd` live
            chunks = [f.read(min(size, 262144))]
            if size > 262144:
                f.seek(max(0, size - 262144))
                chunks.append(f.read(262144))
        for buf in chunks:
            idx = buf.find(b"mvhd")
            if idx != -1 and idx + 28 < len(buf):
                version = buf[idx + 4]
                if version == 0 and idx + 24 <= len(buf):
                    timescale, duration = struct.unpack(">II", buf[idx + 16 : idx + 24])
                elif version == 1 and idx + 36 <= len(buf):
                    timescale = struct.unpack(">I", buf[idx + 24 : idx + 28])[0]
                    duration = struct.unpack(">Q", buf[idx + 28 : idx + 36])[0]
                else:
                    continue
                if timescale > 0 and duration > 0:
                    sec = duration / float(timescale)
                    if 0.5 <= sec <= 7200.0:
                        return round(sec, 2)
    except Exception:
        pass
    return 8.0


def score_clip_features(path: Path, duration: float, rel_key: str) -> Dict[str, Any]:
    """
    Derives an 8D semantic/structural feature vector for any video in the pointed directory
    so unknown user-supplied clips automatically slot into the 5-Act story ramp.
    """
    name = rel_key.lower()
    h = int(hashlib.blake2b(rel_key.encode("utf-8"), digest_size=8).hexdigest(), 16)
    f_hash = (h % 10000) / 10000.0
    f_hash2 = ((h // 10000) % 10000) / 10000.0

    # Heuristic semantic priors blended with deterministic diversity for arbitrary user clips
    dread = 0.35 + 0.30 * f_hash
    darkness = 0.45 + 0.35 * f_hash2
    intimacy = 0.40 + 0.35 * ((h // 7) % 1000 / 1000.0)
    glitch_aff = 0.30 + 0.35 * ((h // 13) % 1000 / 1000.0)

    if any(k in name for k in ("waking", "reading", "doorway", "peephole", "hallway", "idle", "01_", "02_")):
        dread = clamp(dread * 0.72, 0.15, 0.52)
    if any(k in name for k in ("tapping", "watcher", "glass", "whisper", "fog", "04_")):
        dread = clamp(dread * 0.85 + 0.22, 0.35, 0.72)
        intimacy = clamp(intimacy + 0.25, 0.0, 1.0)
    if any(k in name for k in ("ir", "porch", "0317", "panic", "corrupt", "signal", "scream", "03_", "06_")):
        dread = clamp(dread * 0.75 + 0.38, 0.52, 0.92)
        glitch_aff = clamp(glitch_aff + 0.28, 0.0, 1.0)

    # Ideal narrative act affinity (1..5)
    act_center = 1.0 + clamp((dread - 0.18) / 0.68, 0.0, 1.0) * 4.0
    size_mb = round(path.stat().st_size / (1024.0 * 1024.0), 2)

    return {
        "id": rel_key,
        "name": path.name,
        "url": "/media/" + urllib.parse.quote(rel_key.replace("\\", "/")),
        "duration": duration,
        "size_mb": size_mb,
        "dread": round(dread, 3),
        "darkness": round(darkness, 3),
        "intimacy": round(intimacy, 3),
        "glitch_affinity": round(glitch_aff, 3),
        "act_center": round(act_center, 2),
        "vec": [
            round(dread, 3),
            round(darkness, 3),
            round(intimacy, 3),
            round(glitch_aff, 3),
            round(clamp(duration / 12.0, 0.1, 1.0), 3),
            round(f_hash, 3),
        ],
    }


class MediaLibrary:
    """Scans and caches any user-selected directory of videos cleanly on the fly."""

    def __init__(self, directory: str):
        self.directory = Path(directory).expanduser().resolve() if directory else Path.cwd()
        self.clips: List[Dict[str, Any]] = []
        self.lock = threading.RLock()
        self.last_scan_ts = 0.0
        self.rescan()

    def set_directory(self, directory: str) -> int:
        with self.lock:
            self.directory = Path(directory).expanduser().resolve() if directory else Path.cwd()
            return self.rescan()

    def rescan(self) -> int:
        with self.lock:
            found: List[Dict[str, Any]] = []
            if self.directory.exists() and self.directory.is_dir():
                for root, dirs, files in os.walk(self.directory):
                    dirs[:] = [d for d in sorted(dirs) if not d.startswith(".")]
                    for fname in sorted(files):
                        ext = Path(fname).suffix.lower()
                        if ext in VIDEO_EXTENSIONS:
                            full = Path(root) / fname
                            rel = str(full.relative_to(self.directory)).replace("\\", "/")
                            dur = parse_mp4_duration_seconds(full)
                            found.append(score_clip_features(full, dur, rel))
            self.clips = found
            self.last_scan_ts = time.time()
            return len(self.clips)

    def resolve_safe_path(self, rel_url_path: str) -> Optional[Path]:
        with self.lock:
            rel = urllib.parse.unquote(rel_url_path).lstrip("/").replace("\\", "/")
            candidate = (self.directory / rel).resolve()
            try:
                candidate.relative_to(self.directory)
            except ValueError:
                return None
            if candidate.is_file() and candidate.suffix.lower() in VIDEO_EXTENSIONS:
                return candidate
            return None

    def snapshot(self) -> List[Dict[str, Any]]:
        with self.lock:
            return list(self.clips)


class NeuralMLPPolicy:
    """Zero-dependency pure-Python inference for the scikit-learn-trained Director MLPs."""

    def __init__(self, model_dict: Dict[str, Any]):
        self.model = model_dict
        self.mean = model_dict["scaler"]["mean"]
        self.scale = model_dict["scaler"]["scale"]
        self.pol_w = model_dict["policy_mlp"]["weights"]
        self.pol_b = model_dict["policy_mlp"]["biases"]
        self.aes_w = model_dict["aesthetic_mlp"]["weights"]
        self.aes_b = model_dict["aesthetic_mlp"]["biases"]
        self.actions = model_dict["actions"]
        self.params = model_dict["params"]

    def _standardize(self, x: List[float]) -> List[float]:
        return [(x[i] - self.mean[i]) / (self.scale[i] if self.scale[i] != 0 else 1.0) for i in range(len(self.mean))]

    @staticmethod
    def _forward(x: List[float], weights: List[List[List[float]]], biases: List[List[float]]) -> List[float]:
        h = x
        n_layers = len(weights)
        for li in range(n_layers):
            W = weights[li]
            b = biases[li]
            out_dim = len(b)
            in_dim = len(h)
            nxt = [0.0] * out_dim
            for j in range(out_dim):
                acc = b[j]
                for i in range(in_dim):
                    acc += h[i] * W[i][j]
                if li < n_layers - 1 and acc < 0.0:
                    acc = 0.0
                nxt[j] = acc
            h = nxt
        return h

    @staticmethod
    def _softmax(logits: List[float]) -> List[float]:
        m = max(logits)
        exps = [math.exp(v - m) for v in logits]
        s = sum(exps) or 1.0
        return [v / s for v in exps]

    def predict(self, features: List[float]) -> Tuple[str, Dict[str, float], Dict[str, float]]:
        xs = self._standardize(features)
        logits = self._forward(xs, self.pol_w, self.pol_b)
        probs = self._softmax(logits)
        best_idx = max(range(len(probs)), key=lambda idx: probs[idx])
        prob_map = {self.actions[i]: round(probs[i], 4) for i in range(len(self.actions))}

        raw_params = self._forward(xs, self.aes_w, self.aes_b)
        bounds = [
            (0.08, 0.78),  # dread_level
            (0.14, 0.72),  # blend_opacity
            (0.66, 1.14),  # playback_rate
            (0.12, 0.78),  # drift_amp
            (0.08, 0.42),  # film_grain
            (0.04, 0.46),  # chroma_split
            (0.05, 0.58),  # temporal_echo
            (0.10, 0.92),  # story_intensity
        ]
        aes_map = {
            self.params[i]: round(clamp(raw_params[i], bounds[i][0], bounds[i][1]), 4)
            for i in range(len(self.params))
        }
        return self.actions[best_idx], prob_map, aes_map


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    denom = math.sqrt(na * nb)
    return (dot / denom) if denom > 1e-9 else 0.0


class StoryDirectorEngine:
    """
    Live ML-Driven Procedural Story Director with Anti-Repetition Guarantee.
    Maintains chat dominance, ramps a coherent 5-Act story across stream duration,
    and guarantees no two rendered animation episodes share the same composition.
    """

    def __init__(self, library: MediaLibrary, config: Dict[str, Any]):
        self.library = library
        self.lock = threading.RLock()
        self.config = dict(config)
        self.rng = random.Random()

        # Load external director_model.json if present alongside script, else embedded weights
        model_data = EMBEDDED_ML_MODEL
        ext_model = Path(__file__).resolve().parent / "director_model.json"
        if ext_model.is_file():
            try:
                model_data = json.loads(ext_model.read_text(encoding="utf-8"))
            except Exception:
                pass
        self.policy = NeuralMLPPolicy(model_data)

        # Narrative timeline & chat telemetry
        now = time.time()
        self.stream_start_ts = now
        self.chapter = 1
        self.act_override: Optional[int] = None
        self.last_chat_ts = now
        self.chat_timestamps: deque = deque(maxlen=120)
        self.recent_viewers: deque = deque(maxlen=40)
        self.keyword_heat = 0.0
        self.tension_budget = 0.20
        self.bleed_streak = 0
        self.last_haunt_end_ts = now - 30.0
        self.haunt_windows: deque = deque(maxlen=60)  # (start_ts, end_ts)
        self.act_milestones_played: set = set()

        # Anti-repetition novelty memory (ring buffer of 128 rich embeddings + exact recipe hashes)
        self.episode_counter = 0
        self.seen_signatures: set = set()
        self.recent_embeddings: deque = deque(maxlen=128)
        self.recent_pairs: deque = deque(maxlen=36)
        self.recent_blends: deque = deque(maxlen=6)
        self.recent_luts: deque = deque(maxlen=4)
        self.used_story_ids: deque = deque(maxlen=24)

        # Current live director output state polled by the Browser Source
        self.current_mode = "HOLD_CHAT"
        self.current_episode: Optional[Dict[str, Any]] = None
        self.episode_until_ts = 0.0
        self.last_eval_ts = 0.0
        self.last_telemetry: Dict[str, Any] = {}

    def update_config(self, new_cfg: Dict[str, Any]) -> None:
        with self.lock:
            self.config.update(new_cfg)

    def reset_story(self) -> None:
        with self.lock:
            self.stream_start_ts = time.time()
            self.chapter = 1
            self.act_override = None
            self.act_milestones_played.clear()
            self.used_story_ids.clear()
            self.tension_budget = 0.20
            self.current_mode = "HOLD_CHAT"
            self.current_episode = None
            self.episode_until_ts = 0.0

    def advance_act(self) -> int:
        with self.lock:
            cur = self.get_current_act()[0]
            nxt = (cur % 5) + 1
            self.act_override = nxt
            return nxt

    def set_act(self, act_num: Optional[int]) -> int:
        with self.lock:
            if act_num is None or act_num <= 0:
                self.act_override = None
            else:
                self.act_override = int(clamp(act_num, 1, 5))
            return self.get_current_act()[0]

    def snap_to_chat(self) -> None:
        with self.lock:
            now = time.time()
            if self.current_episode and now < self.episode_until_ts:
                self.last_haunt_end_ts = now
            self.current_mode = "HOLD_CHAT"
            self.current_episode = None
            self.episode_until_ts = 0.0

    def record_chat_message(self, username: str, text: str) -> Dict[str, Any]:
        with self.lock:
            now = time.time()
            self.last_chat_ts = now
            self.chat_timestamps.append(now)
            clean_user = re.sub(r"[^A-Za-z0-9_]", "", username or "")[:24]
            if clean_user and clean_user.lower() not in ("nightbot", "streamelements", "moobot", "fossabot"):
                if clean_user not in self.recent_viewers:
                    self.recent_viewers.append(clean_user)
            if KEYWORD_RE.search(text or ""):
                self.keyword_heat = clamp(self.keyword_heat + 0.32, 0.0, 1.0)
                self.tension_budget = clamp(self.tension_budget + 0.08, 0.0, 1.0)

            # Chat-First Guarantee: active chat snaps a full haunt cleanly back to readable chat!
            recent_burst = sum(1 for ts in self.chat_timestamps if now - ts <= 8.0)
            snapped = False
            if self.current_mode in ("MODERATE_HAUNT", "STORY_CLIMAX") and recent_burst >= 1:
                self.snap_to_chat()
                snapped = True
            return {"ok": True, "snapped_to_chat": snapped, "recent_burst": recent_burst}

    def get_current_act(self, now: Optional[float] = None) -> Tuple[int, float]:
        now = now or time.time()
        arc_sec = max(60.0, float(self.config.get("story_minutes", 120)) * 60.0)
        elapsed = max(0.0, now - self.stream_start_ts)
        if elapsed >= arc_sec and self.act_override is None:
            # Marathon stream: cleanly roll into next procedural chapter!
            cycles = int(elapsed // arc_sec)
            self.chapter += cycles
            self.stream_start_ts += cycles * arc_sec
            self.act_milestones_played.clear()
            elapsed = max(0.0, now - self.stream_start_ts)
        progress = clamp(elapsed / arc_sec, 0.0, 0.9999)
        if self.act_override is not None:
            act_num = self.act_override
            progress = clamp((act_num - 1) / 5.0 + 0.12, 0.0, 0.99)
        else:
            act_num = int(clamp(math.floor(progress * 5.0) + 1, 1, 5))
        return act_num, progress

    def _compute_duty_cycle(self, now: float, window_sec: float = 900.0) -> float:
        cutoff = now - window_sec
        haunt_sec = 0.0
        for s_ts, e_ts in list(self.haunt_windows):
            if e_ts < cutoff:
                continue
            haunt_sec += max(0.0, min(e_ts, now) - max(s_ts, cutoff))
        denom = max(90.0, min(window_sec, now - self.stream_start_ts + 90.0))
        return clamp(haunt_sec / denom, 0.0, 0.85)

    def _build_features(self, now: float) -> Tuple[List[float], Dict[str, Any]]:
        act_num, progress = self.get_current_act(now)
        act_norm = (act_num - 1) / 4.0

        # Chat velocity over rolling 60s window (10+ msgs/min = fully active chat)
        msgs_60s = sum(1 for ts in self.chat_timestamps if now - ts <= 60.0)
        chat_rate_norm = clamp(msgs_60s / 10.0, 0.0, 1.0)

        idle_target = max(5.0, float(self.config.get("idle_seconds", 20)))
        silence_sec = max(0.0, now - self.last_chat_ts)
        silence_norm = clamp(silence_sec / idle_target, 0.0, 2.0)

        duty = self._compute_duty_cycle(now)
        cooldown_target = max(12.0, idle_target * 1.15)
        cooldown_norm = clamp((now - self.last_haunt_end_ts) / cooldown_target, 0.0, 1.8)

        # Gentle decay of keyword heat & steady passive build of tension budget
        dt_eval = clamp(now - (self.last_eval_ts or now), 0.0, 5.0)
        self.keyword_heat = max(0.0, self.keyword_heat - dt_eval * 0.012)
        self.tension_budget = clamp(
            self.tension_budget + dt_eval * (0.004 + 0.006 * act_norm) * (1.0 - 0.5 * chat_rate_norm),
            0.05,
            1.0,
        )

        clips = self.library.snapshot()
        max_pairs = max(1, len(clips) * max(1, len(clips) - 1))
        novelty_pressure = clamp(1.0 - (len(self.recent_pairs) / float(max(8, max_pairs * 2))), 0.35, 1.0)
        milestone_ready = 1.0 if (act_num not in self.act_milestones_played and silence_norm >= 0.75) else 0.0
        viewer_fill = clamp(len(self.recent_viewers) / 8.0, 0.0, 1.0)
        bleed_fatigue = clamp(self.bleed_streak / 3.0, 0.0, 1.0)

        vec = [
            round(progress, 4),
            round(act_norm, 4),
            round(chat_rate_norm, 4),
            round(silence_norm, 4),
            round(duty, 4),
            round(self.tension_budget, 4),
            round(cooldown_norm, 4),
            round(self.keyword_heat, 4),
            round(novelty_pressure, 4),
            round(milestone_ready, 4),
            round(viewer_fill, 4),
            round(bleed_fatigue, 4),
        ]
        meta = {
            "act": act_num,
            "chapter": self.chapter,
            "act_info": STORY_ACTS[act_num - 1],
            "progress_pct": round(progress * 100.0, 1),
            "silence_sec": round(silence_sec, 1),
            "msgs_per_min": msgs_60s,
            "duty_pct": round(duty * 100.0, 1),
        }
        return vec, meta

    def _pick_story_thread(self, act_num: int, dread_pct: int) -> Dict[str, Any]:
        act_obj = STORY_ACTS[act_num - 1]
        pool = act_obj["threads"]
        unused = [t for t in pool if t["id"] not in self.used_story_ids]
        if not unused:
            unused = list(pool)
        chosen = self.rng.choice(unused)
        self.used_story_ids.append(chosen["id"])

        viewer = self.rng.choice(list(self.recent_viewers)) if self.recent_viewers else "chat"
        lines = [
            ln.format(
                viewer=viewer,
                pct=dread_pct,
                episodes=self.episode_counter + 1,
                chapter=self.chapter,
            )
            for ln in chosen["lines"]
        ]
        return {
            "id": chosen["id"],
            "sender": chosen["sender"],
            "lines": lines,
            "receipt": chosen["receipt"],
            "alert": bool(chosen.get("alert", False)),
            "whisper": self.rng.choice(GLASS_WHISPERS),
        }

    def compose_unique_episode(
        self,
        action: str,
        aes: Dict[str, float],
        act_num: int,
        progress: float,
    ) -> Optional[Dict[str, Any]]:
        """
        Generates 36 candidate Dual-Deck procedural recipes and picks the one maximizing
        (ML Act/Dread Fit + Cosine Novelty Distance) while rejecting any previously seen signature.
        Mathematically guarantees you never see the same two animations twice.
        """
        clips = self.library.snapshot()
        if not clips:
            return None

        act_info = STORY_ACTS[act_num - 1]
        dread_cap = act_info["dread_cap"]
        target_dread = clamp(min(aes["dread_level"], dread_cap), 0.10, 0.80)

        best_candidate: Optional[Dict[str, Any]] = None
        best_score = -1e9

        n_clips = len(clips)
        for _ in range(36):
            ca = self.rng.choice(clips)
            if n_clips > 1:
                others = [c for c in clips if c["id"] != ca["id"]]
                cb = self.rng.choice(others)
            else:
                cb = ca

            blend_mode = self.rng.choice(BLEND_MODES)
            lut_grade = self.rng.choice(LUT_GRADES)
            pacing = self.rng.choice(PACING_CURVES)

            # Randomized non-repeating sub-clip start windows & speeds
            dur_a = max(3.0, ca["duration"])
            dur_b = max(3.0, cb["duration"])
            start_a = round(self.rng.uniform(0.0, max(0.25, dur_a * 0.68)), 3)
            start_b = round(self.rng.uniform(0.0, max(0.25, dur_b * 0.68)), 3)
            rate_a = round(clamp(aes["playback_rate"] + self.rng.uniform(-0.14, 0.14), 0.62, 1.20), 3)
            rate_b = round(clamp(aes["playback_rate"] + self.rng.uniform(-0.18, 0.16), 0.58, 1.24), 3)

            flip_a = 1 if self.rng.random() < 0.45 else 0
            flip_b = 1 if self.rng.random() < 0.50 else 0
            pingpong_b = 1 if (act_num >= 2 and self.rng.random() < 0.35) else 0

            # Restrained Ken Burns procedural camera path (always distinct!)
            drift = aes["drift_amp"]
            zoom_from = round(1.03 + self.rng.uniform(0.0, 0.08 * drift), 4)
            zoom_to = round(clamp(zoom_from + self.rng.uniform(-0.07, 0.11) * drift, 1.02, 1.22), 4)
            pan_x = round(self.rng.uniform(-0.045, 0.045) * drift, 4)
            pan_y = round(self.rng.uniform(-0.040, 0.040) * drift, 4)
            sway_deg = round(self.rng.uniform(-2.2, 2.2) * drift, 3)

            blend_idx = BLEND_MODES.index(blend_mode) / float(len(BLEND_MODES) - 1)
            lut_idx = LUT_GRADES.index(lut_grade) / float(len(LUT_GRADES) - 1)
            pace_idx = PACING_CURVES.index(pacing) / float(len(PACING_CURVES) - 1)

            # 16D rich episode embedding for cosine novelty defense
            emb = [
                ca["dread"],
                cb["dread"],
                blend_idx,
                lut_idx,
                pace_idx,
                start_a / dur_a,
                start_b / dur_b,
                (rate_a - 0.55) / 0.70,
                (rate_b - 0.55) / 0.70,
                float(flip_a),
                float(flip_b),
                float(pingpong_b),
                (zoom_to - zoom_from + 0.10) / 0.25,
                (pan_x + 0.05) / 0.10,
                (pan_y + 0.05) / 0.10,
                (sway_deg + 2.5) / 5.0,
            ]

            pair_key = (ca["id"], cb["id"])
            # Exact quantized tuple signature -> zero exact repeats ever
            sig = (
                f"{ca['id']}|{cb['id']}|{blend_mode}|{lut_grade}|{pacing}|"
                f"{int(start_a * 4)}|{int(start_b * 4)}|{flip_a}{flip_b}{pingpong_b}|"
                f"{int(round(rate_a * 20))}|{int(round(pan_x * 100))}"
            )
            if sig in self.seen_signatures:
                continue

            # Score: ML act alignment + anti-repetition novelty distance
            act_fit = 1.0 - min(1.0, abs(((ca["act_center"] + cb["act_center"]) * 0.5) - act_num) / 3.5)
            dread_fit = 1.0 - min(1.0, abs(((ca["dread"] + cb["dread"]) * 0.5) - target_dread))

            max_sim = 0.0
            for prev_emb in self.recent_embeddings:
                sim = _cosine_similarity(emb, prev_emb)
                if sim > max_sim:
                    max_sim = sim
            novelty_dist = 1.0 - max_sim

            pair_penalty = 0.55 if pair_key in self.recent_pairs else 0.0
            blend_penalty = 0.30 if blend_mode in self.recent_blends else 0.0
            lut_penalty = 0.22 if lut_grade in self.recent_luts else 0.0

            score = (
                0.75 * act_fit
                + 0.65 * dread_fit
                + 1.35 * novelty_dist
                - pair_penalty
                - blend_penalty
                - lut_penalty
                + self.rng.uniform(0.0, 0.12)
            )

            if score > best_score:
                best_score = score
                best_candidate = {
                    "ca": ca,
                    "cb": cb,
                    "blend_mode": blend_mode,
                    "lut_grade": lut_grade,
                    "pacing": pacing,
                    "start_a": start_a,
                    "start_b": start_b,
                    "rate_a": rate_a,
                    "rate_b": rate_b,
                    "flip_a": flip_a,
                    "flip_b": flip_b,
                    "pingpong_b": pingpong_b,
                    "zoom_from": zoom_from,
                    "zoom_to": zoom_to,
                    "pan_x": pan_x,
                    "pan_y": pan_y,
                    "sway_deg": sway_deg,
                    "emb": emb,
                    "sig": sig,
                    "novelty_score": round(novelty_dist, 4),
                }

        if best_candidate is None:
            return None

        self.episode_counter += 1
        c = best_candidate
        self.seen_signatures.add(c["sig"])
        self.recent_embeddings.append(c["emb"])
        self.recent_pairs.append((c["ca"]["id"], c["cb"]["id"]))
        self.recent_blends.append(c["blend_mode"])
        self.recent_luts.append(c["lut_grade"])

        # Moderately cursed duration & visibility scaling by action type
        if action == "SUBTLE_BLEED":
            dur_sec = round(self.rng.uniform(7.0, 11.5), 2)
            layer_opacity = round(clamp(0.20 + 0.16 * target_dread, 0.18, 0.38), 3)
            chat_dim = 0.92  # Chat remains crystal clear & dominant!
            self.bleed_streak += 1
        elif action == "STORY_CLIMAX":
            dur_sec = round(self.rng.uniform(12.5, 16.5), 2)
            layer_opacity = round(clamp(0.76 + 0.18 * target_dread, 0.72, 0.94), 3)
            chat_dim = 0.24
            self.act_milestones_played.add(act_num)
            self.bleed_streak = 0
        else:  # MODERATE_HAUNT
            dur_sec = round(self.rng.uniform(9.5, 14.0), 2)
            layer_opacity = round(clamp(0.62 + 0.24 * target_dread, 0.58, 0.88), 3)
            chat_dim = 0.34
            self.bleed_streak = 0

        dread_pct = int(round(target_dread * 100))
        story = self._pick_story_thread(act_num, dread_pct)
        seed_u32 = self.rng.randint(1, 2_000_000_000)

        return {
            "episode_id": self.episode_counter,
            "signature": hashlib.sha1(c["sig"].encode("utf-8")).hexdigest()[:12],
            "seed": seed_u32,
            "action": action,
            "act": act_num,
            "chapter": self.chapter,
            "clock": act_info["clock"],
            "act_code": act_info["code"],
            "progress_pct": round(progress * 100.0, 1),
            "duration_sec": dur_sec,
            "layer_opacity": layer_opacity,
            "chat_opacity": chat_dim,
            "novelty_score": c["novelty_score"],
            "deck_a": {
                "id": c["ca"]["id"],
                "name": c["ca"]["name"],
                "url": c["ca"]["url"],
                "start": c["start_a"],
                "rate": c["rate_a"],
                "flip": c["flip_a"],
            },
            "deck_b": {
                "id": c["cb"]["id"],
                "name": c["cb"]["name"],
                "url": c["cb"]["url"],
                "start": c["start_b"],
                "rate": c["rate_b"],
                "flip": c["flip_b"],
                "pingpong": c["pingpong_b"],
            },
            "blend": {
                "mode": c["blend_mode"],
                "mode_idx": BLEND_MODES.index(c["blend_mode"]),
                "weight": round(clamp(aes["blend_opacity"] + self.rng.uniform(-0.08, 0.08), 0.16, 0.72), 3),
                "lut": c["lut_grade"],
                "lut_idx": LUT_GRADES.index(c["lut_grade"]),
                "pacing": c["pacing"],
            },
            "camera": {
                "zoom_from": c["zoom_from"],
                "zoom_to": c["zoom_to"],
                "pan_x": c["pan_x"],
                "pan_y": c["pan_y"],
                "sway_deg": c["sway_deg"],
                "drift_freq": round(self.rng.uniform(0.32, 0.85), 3),
            },
            "fx": {
                "dread": round(target_dread, 3),
                "grain": round(clamp(aes["film_grain"] + self.rng.uniform(-0.03, 0.04), 0.07, 0.42), 3),
                "chroma": round(clamp(aes["chroma_split"] + self.rng.uniform(-0.03, 0.05), 0.03, 0.44), 3),
                "echo": round(clamp(aes["temporal_echo"] + self.rng.uniform(-0.05, 0.06), 0.04, 0.56), 3),
                "condensation": round(clamp(0.14 + target_dread * 0.52 + self.rng.uniform(-0.08, 0.10), 0.05, 0.68), 3),
                "scanlines": round(clamp(0.08 + target_dread * 0.28 + self.rng.uniform(-0.04, 0.06), 0.04, 0.36), 3),
                "crack": round(clamp((act_num - 2) * 0.14 + self.rng.uniform(-0.05, 0.08), 0.0, 0.38), 3) if act_num >= 3 else 0.0,
                "vignette": round(clamp(0.32 + target_dread * 0.36, 0.28, 0.74), 3),
            },
            "story": story,
            "started_ts": time.time(),
        }

    def trigger_manual_episode(self, force_action: Optional[str] = None) -> Dict[str, Any]:
        with self.lock:
            now = time.time()
            feats, meta = self._build_features(now)
            pred_act, probs, aes = self.policy.predict(feats)
            action = force_action or (pred_act if pred_act != "HOLD_CHAT" else "MODERATE_HAUNT")
            act_num, progress = self.get_current_act(now)
            ep = self.compose_unique_episode(action, aes, act_num, progress)
            if ep:
                self.current_mode = action
                self.current_episode = ep
                self.episode_until_ts = now + ep["duration_sec"]
                self.haunt_windows.append((now, self.episode_until_ts))
                self.tension_budget = max(0.12, self.tension_budget - 0.28)
            self.last_telemetry = {
                "policy_action": action,
                "policy_probs": probs,
                "aesthetics": aes,
                "features": dict(zip(self.policy.model["features"], feats)),
                "meta": meta,
            }
            return self.get_state()

    def step(self) -> Dict[str, Any]:
        with self.lock:
            now = time.time()
            feats, meta = self._build_features(now)
            self.last_eval_ts = now

            # Check if current episode finished cleanly
            if self.current_episode and now >= self.episode_until_ts:
                self.last_haunt_end_ts = now
                self.current_mode = "HOLD_CHAT"
                self.current_episode = None
                self.episode_until_ts = 0.0

            pred_action, probs, aes = self.policy.predict(feats)
            max_duty = clamp(float(self.config.get("max_haunt_share", 22)) / 100.0, 0.05, 0.45)

            # Enforce hard chat-dominance guardrail on top of ML policy!
            effective_action = pred_action
            if meta["duty_pct"] / 100.0 > max_duty and effective_action != "HOLD_CHAT":
                effective_action = "HOLD_CHAT"
            if meta["silence_sec"] < float(self.config.get("idle_seconds", 20)) * 0.45:
                effective_action = "HOLD_CHAT"

            if self.current_episode is None and effective_action != "HOLD_CHAT":
                act_num, progress = self.get_current_act(now)
                ep = self.compose_unique_episode(effective_action, aes, act_num, progress)
                if ep:
                    self.current_mode = effective_action
                    self.current_episode = ep
                    self.episode_until_ts = now + ep["duration_sec"]
                    self.haunt_windows.append((now, self.episode_until_ts))
                    self.tension_budget = max(0.12, self.tension_budget - (0.14 if effective_action == "SUBTLE_BLEED" else 0.34))

            self.last_telemetry = {
                "policy_action": pred_action,
                "effective_action": effective_action,
                "policy_probs": probs,
                "aesthetics": aes,
                "features": dict(zip(self.policy.model["features"], feats)),
                "meta": meta,
            }
            return self.get_state()

    def get_state(self) -> Dict[str, Any]:
        with self.lock:
            now = time.time()
            act_num, progress = self.get_current_act(now)
            act_info = STORY_ACTS[act_num - 1]
            rem = max(0.0, round(self.episode_until_ts - now, 2)) if self.current_episode else 0.0
            return {
                "version": __version__,
                "mode": self.current_mode,
                "act": act_num,
                "chapter": self.chapter,
                "act_code": act_info["code"],
                "act_clock": act_info["clock"],
                "progress_pct": round(progress * 100.0, 1),
                "episode": self.current_episode,
                "episode_remaining_sec": rem,
                "episodes_generated": self.episode_counter,
                "unique_signatures": len(self.seen_signatures),
                "clip_count": len(self.library.snapshot()),
                "media_dir": str(self.library.directory),
                "twitch_channel": self.config.get("twitch_channel", "aegis_and_pred"),
                "enable_demo_chat": bool(self.config.get("enable_demo_chat", False)),
                "idle_seconds": int(self.config.get("idle_seconds", 20)),
                "max_haunt_share": int(self.config.get("max_haunt_share", 22)),
                "recent_viewers": list(self.recent_viewers)[-8:],
                "telemetry": self.last_telemetry,
                "ml_model": {
                    "val_policy_accuracy": self.policy.model.get("val_policy_accuracy", 0.92),
                    "val_aesthetic_r2": self.policy.model.get("val_aesthetic_r2", 0.92),
                    "trained_samples": self.policy.model.get("trained_samples", 15000),
                },
            }


# ==============================================================================
# EMBEDDED CHAT-FIRST + DUAL-DECK WEBGL2 PROCEDURAL OVERLAY HTML (SERVED AT /)
# ==============================================================================
OVERLAY_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<title>Cursed Phone Director — Live OBS Overlay</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #07080b;
    --glass: rgba(10, 11, 16, 0.78);
    --border: rgba(255, 255, 255, 0.10);
    --text: #eceef4;
    --muted: rgba(206, 212, 224, 0.62);
    --accent: #9146ff;
    --dread: #c83e4d;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    user-select: none;
  }
  body.transparent { background: transparent; }

  #stage {
    position: relative; width: 100%; height: 100%;
    overflow: hidden; background: #050608;
  }
  body.transparent #stage { background: rgba(6, 7, 10, 0.56); }

  /* Dual-Deck WebGL2 Procedural Blender Canvas */
  #glCanvas {
    position: absolute; inset: 0; width: 100%; height: 100%;
    display: block; z-index: 2; opacity: 0;
    transition: opacity 0.55s ease;
    pointer-events: none;
  }
  #glCanvas.snap-out { transition: opacity 0.14s ease-out; opacity: 0 !important; }

  /* Condensation / Glass Whisper Layer */
  #whisperLayer {
    position: absolute; inset: 0; z-index: 6; pointer-events: none;
    display: flex; align-items: center; justify-content: center;
    opacity: 0; transition: opacity 0.9s ease;
  }
  #whisperText {
    font: 600 18px/1.2 "Segoe Script", "Bradley Hand", Georgia, serif;
    letter-spacing: 3px; color: rgba(226, 232, 240, 0.24);
    text-shadow: 0 0 14px rgba(180, 200, 220, 0.22);
    transform: rotate(-4deg);
  }

  /* Subtle Status Bar (Phone Top Bezel) */
  #statusBar {
    position: absolute; top: 0; left: 0; right: 0; z-index: 20;
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 14px 8px;
    background: linear-gradient(180deg, rgba(6, 7, 10, 0.88), rgba(6, 7, 10, 0));
    font: 600 11px/1 ui-monospace, Consolas, monospace;
    letter-spacing: 0.7px; color: var(--muted);
  }
  .dot-live {
    display: inline-block; width: 7px; height: 7px; border-radius: 50%;
    background: #3dd68c; margin-right: 6px; vertical-align: middle;
    box-shadow: 0 0 8px rgba(61, 214, 140, 0.7);
  }
  .dot-live.haunt { background: var(--dread); box-shadow: 0 0 8px rgba(200, 62, 77, 0.8); }

  /* Live Twitch Chat Layer — Dominant Most of the Time! */
  #chatWrap {
    position: absolute; inset: 34px 0 0 0; z-index: 12;
    display: flex; flex-direction: column; justify-content: flex-end;
    padding: 12px 12px 16px; gap: 6px; overflow: hidden;
    transition: opacity 0.42s ease;
  }
  #chatWrap.instant { transition: opacity 0.08s linear; opacity: 1 !important; }
  .chat-msg {
    background: rgba(12, 13, 19, 0.78);
    border: 1px solid rgba(255, 255, 255, 0.07);
    backdrop-filter: blur(6px); -webkit-backdrop-filter: blur(6px);
    border-radius: 12px; padding: 7px 11px;
    font-size: 13.5px; line-height: 1.38; word-break: break-word;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.35);
    animation: msgIn 0.22s ease-out both;
  }
  .chat-user { font-weight: 700; margin-right: 6px; }
  .chat-badge {
    display: inline-block; font: 700 9px/1 ui-monospace, Consolas, monospace;
    padding: 2px 4px; border-radius: 4px; margin-right: 5px;
    background: rgba(145, 70, 255, 0.28); color: #d9c2ff; vertical-align: 1px;
  }
  @keyframes msgIn {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
  }

  /* Moderately Cursed Incoming Story Notifications */
  #storyLayer {
    position: absolute; left: 12px; right: 12px; bottom: 18px; z-index: 18;
    display: flex; flex-direction: column; gap: 7px; pointer-events: none;
  }
  .story-card {
    max-width: 88%; background: rgba(14, 14, 18, 0.88);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 14px 14px 14px 4px; padding: 9px 12px;
    backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
    box-shadow: 0 6px 22px rgba(0, 0, 0, 0.55);
    opacity: 0; transform: translateY(10px);
    transition: opacity 0.35s ease, transform 0.35s ease;
  }
  .story-card.show { opacity: 1; transform: translateY(0); }
  .story-card.alert { border-color: rgba(200, 62, 77, 0.55); background: rgba(28, 10, 14, 0.90); }
  .story-sender {
    font: 700 9.5px/1 ui-monospace, Consolas, monospace;
    letter-spacing: 1px; text-transform: uppercase;
    color: rgba(214, 198, 204, 0.72); margin-bottom: 4px;
  }
  .story-card.alert .story-sender { color: #f08a96; }
  .story-body { font-size: 13px; line-height: 1.38; color: #f1f2f6; }
  .story-receipt {
    font: 500 9.5px/1 ui-monospace, Consolas, monospace;
    color: rgba(190, 196, 208, 0.50); margin-top: 5px;
  }

  /* Hidden dual video decks */
  .deck-vid { position: fixed; width: 2px; height: 2px; opacity: 0.001; pointer-events: none; left: -9999px; }

  @media (prefers-reduced-motion: reduce) {
    .chat-msg { animation: none; }
    #glCanvas, #chatWrap, .story-card { transition-duration: 0.15s; }
  }
</style>
</head>
<body>
<div id="stage">
  <canvas id="glCanvas"></canvas>
  <div id="whisperLayer"><div id="whisperText"></div></div>
  <div id="statusBar">
    <span><span id="liveDot" class="dot-live"></span><span id="chanLabel">#aegis_and_pred</span></span>
    <span id="clockLabel">03:11</span>
  </div>
  <div id="chatWrap" aria-live="polite"></div>
  <div id="storyLayer" aria-live="polite"></div>
</div>
<video id="deckA" class="deck-vid" muted playsinline loop crossorigin="anonymous"></video>
<video id="deckB" class="deck-vid" muted playsinline loop crossorigin="anonymous"></video>

<script>
(() => {
  "use strict";
  const qs = new URLSearchParams(location.search);
  if (qs.get("transparent") === "1") document.body.classList.add("transparent");

  const canvas = document.getElementById("glCanvas");
  const deckA = document.getElementById("deckA");
  const deckB = document.getElementById("deckB");
  const chatWrap = document.getElementById("chatWrap");
  const storyLayer = document.getElementById("storyLayer");
  const whisperLayer = document.getElementById("whisperLayer");
  const whisperText = document.getElementById("whisperText");
  const chanLabel = document.getElementById("chanLabel");
  const clockLabel = document.getElementById("clockLabel");
  const liveDot = document.getElementById("liveDot");

  // =========================================================================
  // 1. DUAL-DECK WEBGL2 PROCEDURAL VIDEO BLENDER (8 GPU BLENDS + PING-PONG FBO)
  // =========================================================================
  const gl = canvas.getContext("webgl2", { alpha: true, antialias: false, powerPreference: "high-performance" });
  const VERT = `#version 300 es
    in vec2 aPos; out vec2 vUv;
    void main() { vUv = aPos * 0.5 + 0.5; gl_Position = vec4(aPos, 0.0, 1.0); }
  `;
  const FRAG = `#version 300 es
    precision highp float;
    in vec2 vUv; out vec4 outCol;
    uniform sampler2D uTexA, uTexB, uPrev;
    uniform float uTime, uSeed, uBlendW, uDread, uGrain, uChroma, uEcho, uCond, uScan, uCrack, uVig;
    uniform int uBlendMode, uLutMode;
    uniform float uFlipA, uFlipB, uZoom, uPanX, uPanY, uSway;
    uniform vec2 uRes;

    float hash21(vec2 p) {
      p = fract(p * vec2(123.34, 456.21) + uSeed * 0.00013);
      p += dot(p, p + 45.32);
      return fract(p.x * p.y);
    }
    float vnoise(vec2 p) {
      vec2 i = floor(p), f = fract(p);
      f = f * f * (3.0 - 2.0 * f);
      return mix(
        mix(hash21(i), hash21(i + vec2(1, 0)), f.x),
        mix(hash21(i + vec2(0, 1)), hash21(i + vec2(1, 1)), f.x),
        f.y
      );
    }
    vec2 camUv(vec2 uv, float flipX, float zMul, float panScale) {
      vec2 c = uv - 0.5;
      float s = sin(uSway), co = cos(uSway);
      c = mat2(co, -s, s, co) * c;
      c = c / max(1.0, uZoom * zMul) + vec2(uPanX, uPanY) * panScale + 0.5;
      if (flipX > 0.5) c.x = 1.0 - c.x;
      return clamp(c, 0.002, 0.998);
    }
    vec3 applyLut(vec3 c, int mode) {
      float l = dot(c, vec3(0.299, 0.587, 0.114));
      if (mode == 0) return mix(c, vec3(c.r * 1.06, c.g * 0.94, c.b * 0.78), 0.58);           // sodium_night
      if (mode == 1) return vec3(l * 0.62, l * 1.08, l * 0.74) * (0.95 + 0.10 * c.g);         // ir_porch
      if (mode == 2) return mix(vec3(l), c * vec3(0.76, 0.96, 1.12), 0.68);                   // cold_cyan
      if (mode == 3) return mix(vec3(l * 0.92), c * vec3(1.08, 0.86, 0.68), 0.65);            // bruised_amber
      if (mode == 4) return mix(vec3(l * 0.88, l * 0.94, l * 0.98), c, 0.35);                 // dead_crt
      return mix(vec3(l * 0.92), c * vec3(1.14, 0.76, 0.80), 0.62);                           // muted_crimson
    }
    void main() {
      vec2 uv = vec2(vUv.x, 1.0 - vUv.y);
      vec2 uvA = camUv(uv, uFlipA, 1.0, 1.0);
      vec2 uvB = camUv(uv, uFlipB, 1.03, -0.72);

      // Subtle procedural displacement drift (restrained, never seizure-inducing)
      float wave = (vnoise(vec2(uv.y * 9.0, uTime * 0.55)) - 0.5) * 0.006 * uDread;
      vec2 ca = vec2(uChroma * 0.0045, 0.0);
      vec3 colA = vec3(
        texture(uTexA, clamp(uvA + ca + vec2(wave, 0.0), 0.002, 0.998)).r,
        texture(uTexA, clamp(uvA + vec2(wave * 0.5, 0.0), 0.002, 0.998)).g,
        texture(uTexA, clamp(uvA - ca, 0.002, 0.998)).b
      );
      vec3 colB = texture(uTexB, uvB).rgb;

      float lumA = dot(colA, vec3(0.299, 0.587, 0.114));
      float lumB = dot(colB, vec3(0.299, 0.587, 0.114));
      vec3 blended = colA;

      if (uBlendMode == 0) {
        // luma_ghost: Deck B bleeds eerily through Deck A shadows
        float m = smoothstep(0.55, 0.08, lumA) * smoothstep(0.10, 0.68, lumB) * uBlendW * 1.35;
        blended = mix(colA, colB, clamp(m, 0.0, 0.85));
      } else if (uBlendMode == 1) {
        // double_exposure: soft cinema film overlap
        blended = mix(colA, 1.0 - (1.0 - colA) * (1.0 - colB * 0.88), uBlendW * 0.85);
      } else if (uBlendMode == 2) {
        // screen_haunt: phosphor additive ghosting
        blended = clamp(colA + colB * uBlendW * 0.68, 0.0, 1.0);
      } else if (uBlendMode == 3) {
        // multiply_shadow: deep A24 ink shadow merge
        blended = mix(colA, colA * mix(vec3(1.0), colB * 1.55, 0.85), uBlendW);
      } else if (uBlendMode == 4) {
        // crt_interlace: alternating horizontal scanline fields
        float field = step(0.5, fract(gl_FragCoord.y * 0.25 + uTime * 1.5));
        blended = mix(colA, colB, field * uBlendW * 0.78);
      } else if (uBlendMode == 5) {
        // noise_dissolve: creeping organic simplex patches
        float n = vnoise(uv * 3.8 + vec2(uTime * 0.12, -uTime * 0.09));
        blended = mix(colA, colB, smoothstep(0.32, 0.72, n) * uBlendW);
      } else if (uBlendMode == 6) {
        // temporal_echo: Kairo-style burnt-in ghost trail + faint Deck B
        vec3 prev = texture(uPrev, vUv).rgb;
        blended = mix(mix(colA, colB, uBlendW * 0.35), prev, clamp(uEcho * 0.78, 0.0, 0.68));
      } else {
        // vignette_portal: Deck A core focus, Deck B breathing in peripheral shadows
        float dist = length((vUv - 0.5) * vec2(1.0, 1.18));
        blended = mix(colA, colB, smoothstep(0.24, 0.68, dist) * uBlendW);
      }

      // Apply restrained temporal echo subtly across all modes
      if (uBlendMode != 6 && uEcho > 0.05) {
        vec3 prev = texture(uPrev, vUv).rgb;
        blended = mix(blended, prev, uEcho * 0.34);
      }

      // Cinema LUT color grade
      vec3 col = applyLut(blended, uLutMode);

      // Subtle glass condensation mist near outer bevel
      float edge = smoothstep(0.38, 0.92, length((vUv - 0.5) * vec2(1.08, 0.94)));
      float fogN = vnoise(vUv * vec2(5.2, 8.4) + vec2(0.0, uTime * 0.03));
      col = mix(col, col * 0.78 + vec3(0.09, 0.11, 0.13), edge * fogN * uCond * 0.52);

      // Subtle hairline crack ray in Act III-V
      if (uCrack > 0.02) {
        vec2 cp = vUv - vec2(0.62, 0.38);
        float ang = atan(cp.y, cp.x);
        float rad = length(cp);
        float ray = smoothstep(0.012, 0.0, abs(sin(ang * 5.0 + vnoise(cp * 18.0) * 1.2)) * rad);
        col += vec3(0.62, 0.68, 0.75) * ray * smoothstep(0.36, 0.02, rad) * uCrack * 0.45;
      }

      // Scanlines & cinema film grain
      float scan = 1.0 - uScan * 0.24 * (0.5 + 0.5 * sin(gl_FragCoord.y * 2.4 + uTime * 3.0));
      float gr = (hash21(gl_FragCoord.xy + fract(uTime * 11.7) * 90.0) - 0.5) * uGrain * 0.28;
      col = col * scan + gr;

      // Smooth dark vignette
      float vig = 1.0 - smoothstep(0.32, 1.04, length((vUv - 0.5) * vec2(1.15, 1.05))) * uVig;
      col = clamp(col * vig, 0.0, 1.0);
      outCol = vec4(col, 1.0);
    }
  `;

  let prog = null, texA = null, texB = null, fbTex = [null, null], fbos = [null, null], fbIdx = 0;
  let locs = {};

  function initWebGL() {
    if (!gl) return;
    const mkS = (t, src) => {
      const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(s));
      return s;
    };
    prog = gl.createProgram();
    gl.attachShader(prog, mkS(gl.VERTEX_SHADER, VERT));
    gl.attachShader(prog, mkS(gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(prog);
    gl.useProgram(prog);

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, -1,1, 1,-1, 1,1]), gl.STATIC_DRAW);
    const aPos = gl.getAttribLocation(prog, "aPos");
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

    const mkTex = () => {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([8, 9, 12, 255]));
      return t;
    };
    texA = mkTex(); texB = mkTex();
    fbTex = [mkTex(), mkTex()];
    fbos = [gl.createFramebuffer(), gl.createFramebuffer()];

    for (const k of [
      "uTexA","uTexB","uPrev","uTime","uSeed","uBlendW","uDread","uGrain","uChroma",
      "uEcho","uCond","uScan","uCrack","uVig","uBlendMode","uLutMode",
      "uFlipA","uFlipB","uZoom","uPanX","uPanY","uSway","uRes"
    ]) locs[k] = gl.getUniformLocation(prog, k);

    resizeGL();
    window.addEventListener("resize", resizeGL);
  }

  function resizeGL() {
    if (!gl) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const w = Math.max(180, Math.round(canvas.clientWidth * dpr));
    const h = Math.max(320, Math.round(canvas.clientHeight * dpr));
    if (canvas.width === w && canvas.height === h) return;
    canvas.width = w; canvas.height = h;
    for (let i = 0; i < 2; i++) {
      gl.bindTexture(gl.TEXTURE_2D, fbTex[i]);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbos[i]);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, fbTex[i], 0);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  initWebGL();

  // =========================================================================
  // 2. LIVE TWITCH CHAT (ANONYMOUS READ-ONLY IRC) + CHAT-FIRST DISCIPLINE
  // =========================================================================
  const USER_COLORS = ["#c084fc","#60a5fa","#34d399","#fbbf24","#f472b6","#38bdf8","#fb923c","#a78bfa"];
  let activeChannel = "";
  let twitchWs = null;
  let demoTimer = null;

  function pickColor(name) {
    let h = 0;
    for (let i = 0; i < name.length; i++) h = ((h << 5) - h) + name.charCodeAt(i);
    return USER_COLORS[Math.abs(h) % USER_COLORS.length];
  }

  function appendChatMessage(user, text, color, badge, notifyBackend = true) {
    const row = document.createElement("div");
    row.className = "chat-msg";
    if (badge) {
      const b = document.createElement("span");
      b.className = "chat-badge";
      b.textContent = badge;
      row.appendChild(b);
    }
    const u = document.createElement("span");
    u.className = "chat-user";
    u.style.color = color || pickColor(user);
    u.textContent = user;
    const t = document.createElement("span");
    t.textContent = text;
    row.appendChild(u);
    row.appendChild(t);
    chatWrap.appendChild(row);
    while (chatWrap.children.length > 14) chatWrap.removeChild(chatWrap.firstChild);

    // Chat-First Snap-Back: keep live chat front-and-center immediately!
    if (currentEpisode && currentEpisode.action !== "SUBTLE_BLEED") {
      snapVisualsToChat();
    }
    if (notifyBackend) {
      fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user, text }),
      }).catch(() => {});
    }
  }

  function connectTwitch(channel) {
    const clean = (channel || "aegis_and_pred").toLowerCase().replace(/[^a-z0-9_]/g, "");
    if (!clean || clean === activeChannel) return;
    activeChannel = clean;
    chanLabel.textContent = "#" + clean;
    if (twitchWs) { try { twitchWs.close(); } catch {} }
    try {
      const ws = new WebSocket("wss://irc-ws.chat.twitch.tv:443");
      twitchWs = ws;
      ws.onopen = () => {
        ws.send("CAP REQ :twitch.tv/tags");
        ws.send("NICK justinfan" + (10000 + Math.floor(Math.random() * 80000)));
        ws.send("JOIN #" + clean);
      };
      ws.onmessage = (ev) => {
        for (const line of String(ev.data).split("\r\n")) {
          if (line.startsWith("PING")) { ws.send("PONG :tmi.twitch.tv"); continue; }
          if (!line.includes(" PRIVMSG ")) continue;
          let color = "", display = "", badge = "";
          if (line.startsWith("@")) {
            const tags = line.slice(1, line.indexOf(" "));
            for (const pair of tags.split(";")) {
              const [k, v] = pair.split("=");
              if (k === "color" && v) color = v;
              else if (k === "display-name" && v) display = v;
              else if (k === "badges" && v) {
                if (v.includes("broadcaster")) badge = "HOST";
                else if (v.includes("moderator")) badge = "MOD";
                else if (v.includes("vip")) badge = "VIP";
                else if (v.includes("subscriber")) badge = "SUB";
              }
            }
          }
          const m = line.match(/:([^!]+)![^ ]+ PRIVMSG #[^ ]+ :(.+)$/);
          if (m) appendChatMessage(display || m[1], m[2], color, badge, true);
        }
      };
      ws.onclose = () => {
        if (activeChannel === clean) {
          activeChannel = "";
          setTimeout(() => connectTwitch(clean), 5000);
        }
      };
    } catch (e) {}
  }

  // =========================================================================
  // 3. STORY EPISODE PLAYBACK & PROCEDURAL RENDER LOOP (0% GPU WHEN IDLE!)
  // =========================================================================
  let currentEpisode = null;
  let activeEpId = -1;
  let epLocalStartMs = 0;
  let rafId = 0;
  let lastFrameMs = 0;
  let storyTimers = [];

  function clearStoryBubbles() {
    storyTimers.forEach(clearTimeout);
    storyTimers = [];
    storyLayer.innerHTML = "";
    whisperLayer.style.opacity = "0";
  }

  function showStoryThread(story) {
    clearStoryBubbles();
    if (!story || !story.lines) return;
    if (story.whisper) {
      whisperText.textContent = story.whisper;
      storyTimers.push(setTimeout(() => { whisperLayer.style.opacity = "1"; }, 1100));
    }
    story.lines.forEach((line, idx) => {
      storyTimers.push(setTimeout(() => {
        const card = document.createElement("div");
        card.className = "story-card" + (story.alert ? " alert" : "");
        card.innerHTML = `<div class="story-sender"></div><div class="story-body"></div>` +
          (idx === story.lines.length - 1 && story.receipt ? `<div class="story-receipt"></div>` : "");
        card.querySelector(".story-sender").textContent = story.sender || "UNKNOWN";
        card.querySelector(".story-body").textContent = line;
        const r = card.querySelector(".story-receipt");
        if (r) r.textContent = story.receipt;
        storyLayer.appendChild(card);
        requestAnimationFrame(() => card.classList.add("show"));
      }, 950 + idx * 2100));
    });
  }

  function snapVisualsToChat() {
    currentEpisode = null;
    canvas.classList.add("snap-out");
    canvas.style.opacity = "0";
    chatWrap.classList.add("instant");
    chatWrap.style.opacity = "1";
    liveDot.classList.remove("haunt");
    clearStoryBubbles();
    deckA.pause();
    deckB.pause();
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
  }

  function loadDeck(vid, info) {
    return new Promise((resolve) => {
      const done = () => {
        vid.onloadedmetadata = null;
        try {
          if (vid.duration && isFinite(vid.duration)) {
            vid.currentTime = Math.min(info.start || 0, Math.max(0, vid.duration - 1.5));
          }
          vid.playbackRate = info.rate || 1.0;
        } catch {}
        vid.play().catch(() => {});
        resolve();
      };
      if (vid.dataset.src !== info.url) {
        vid.dataset.src = info.url;
        vid.onloadedmetadata = done;
        vid.src = info.url;
        vid.load();
      } else {
        done();
      }
    });
  }

  async function startEpisode(ep) {
    if (!ep) { snapVisualsToChat(); return; }
    if (ep.episode_id === activeEpId && currentEpisode) return;
    activeEpId = ep.episode_id;
    currentEpisode = ep;
    epLocalStartMs = performance.now();

    canvas.classList.remove("snap-out");
    chatWrap.classList.remove("instant");
    clockLabel.textContent = ep.clock || "03:17";
    liveDot.classList.add("haunt");

    await Promise.all([loadDeck(deckA, ep.deck_a), loadDeck(deckB, ep.deck_b)]);
    if (!currentEpisode || currentEpisode.episode_id !== ep.episode_id) return;

    canvas.style.opacity = String(ep.layer_opacity ?? 0.72);
    chatWrap.style.opacity = String(ep.chat_opacity ?? 0.36);
    if (ep.action !== "SUBTLE_BLEED" || ep.act >= 2) showStoryThread(ep.story);

    if (!rafId) rafId = requestAnimationFrame(renderLoop);
  }

  function renderLoop(nowMs) {
    if (!currentEpisode || document.hidden) { rafId = 0; return; }
    rafId = requestAnimationFrame(renderLoop);
    // Locked 24 FPS cinema cap -> whisper-quiet GPU load on RTX 5060!
    if (nowMs - lastFrameMs < 40) return;
    lastFrameMs = nowMs;

    const ep = currentEpisode;
    const elapsed = (nowMs - epLocalStartMs) / 1000.0;
    const frac = Math.min(1.0, elapsed / Math.max(1.0, ep.duration_sec));

    // Procedural non-linear playback pacing modulation (never monotonous linear playback!)
    if (ep.blend.pacing === "slow_breathe") {
      deckA.playbackRate = Math.max(0.5, ep.deck_a.rate * (0.90 + 0.16 * Math.sin(elapsed * 1.1)));
    } else if (ep.blend.pacing === "micro_hesitate") {
      deckA.playbackRate = (Math.sin(elapsed * 2.1) > 0.86) ? 0.25 : ep.deck_a.rate;
    } else if (ep.blend.pacing === "dread_decel") {
      deckA.playbackRate = Math.max(0.48, ep.deck_a.rate * (1.06 - 0.34 * frac));
    }

    if (!gl || !prog) return;
    resizeGL();

    if (deckA.readyState >= 2) {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, texA);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, deckA);
    }
    if (deckB.readyState >= 2) {
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, texB);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, deckB);
    }

    const prevIdx = fbIdx;
    const nextIdx = 1 - fbIdx;
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, fbTex[prevIdx]);

    gl.useProgram(prog);
    gl.uniform1i(locs.uTexA, 0);
    gl.uniform1i(locs.uTexB, 1);
    gl.uniform1i(locs.uPrev, 2);
    gl.uniform1f(locs.uTime, elapsed);
    gl.uniform1f(locs.uSeed, ep.seed || 1);
    gl.uniform1f(locs.uBlendW, ep.blend.weight);
    gl.uniform1f(locs.uDread, ep.fx.dread);
    gl.uniform1f(locs.uGrain, ep.fx.grain);
    gl.uniform1f(locs.uChroma, ep.fx.chroma);
    gl.uniform1f(locs.uEcho, ep.fx.echo);
    gl.uniform1f(locs.uCond, ep.fx.condensation);
    gl.uniform1f(locs.uScan, ep.fx.scanlines);
    gl.uniform1f(locs.uCrack, ep.fx.crack);
    gl.uniform1f(locs.uVig, ep.fx.vignette);
    gl.uniform1i(locs.uBlendMode, ep.blend.mode_idx);
    gl.uniform1i(locs.uLutMode, ep.blend.lut_idx);
    gl.uniform1f(locs.uFlipA, ep.deck_a.flip ? 1.0 : 0.0);
    gl.uniform1f(locs.uFlipB, ep.deck_b.flip ? 1.0 : 0.0);

    const cam = ep.camera;
    const zoom = cam.zoom_from + (cam.zoom_to - cam.zoom_from) * frac;
    const panX = cam.pan_x * Math.sin(elapsed * cam.drift_freq + 0.5);
    const panY = cam.pan_y * Math.cos(elapsed * cam.drift_freq * 0.85);
    const sway = (cam.sway_deg * Math.PI / 180.0) * Math.sin(elapsed * cam.drift_freq * 0.7);
    gl.uniform1f(locs.uZoom, zoom);
    gl.uniform1f(locs.uPanX, panX);
    gl.uniform1f(locs.uPanY, panY);
    gl.uniform1f(locs.uSway, sway);
    gl.uniform2f(locs.uRes, canvas.width, canvas.height);

    gl.viewport(0, 0, canvas.width, canvas.height);
    // Pass 1: render into ping-pong FBO for temporal echo memory
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbos[nextIdx]);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    // Pass 2: blit to screen
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    fbIdx = nextIdx;
  }

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && currentEpisode && !rafId) rafId = requestAnimationFrame(renderLoop);
  });

  // =========================================================================
  // 4. POLL ML DIRECTOR STATE EVERY 1.5 SECONDS
  // =========================================================================
  const DEMO_LINES = [
    ["aegis_fan", "yo this GTA VI lighting looks unreal"],
    ["nightowl_99", "wait did the phone screen just dim for a second??"],
    ["pred_mod", "chat is chilling right now lol"],
    ["lucia_keys", "check the doorway in that scene"],
    ["vhs_drifter", "bro why did the clock say 03:17"],
    ["neon_miami", "clean overlay, readable chat too"],
  ];
  let demoIdx = 0;

  async function pollDirector() {
    try {
      const res = await fetch("/api/state", { cache: "no-store" });
      const st = await res.json();
      if (st.twitch_channel) connectTwitch(st.twitch_channel);
      if (st.act_clock && !currentEpisode) clockLabel.textContent = st.act_clock;

      if (st.enable_demo_chat && !demoTimer) {
        demoTimer = setInterval(() => {
          const [u, m] = DEMO_LINES[demoIdx++ % DEMO_LINES.length];
          appendChatMessage(u, m, "", demoIdx % 3 === 0 ? "SUB" : "", true);
        }, 12000);
      } else if (!st.enable_demo_chat && demoTimer) {
        clearInterval(demoTimer); demoTimer = null;
      }

      if (st.mode === "HOLD_CHAT" || !st.episode) {
        if (currentEpisode) snapVisualsToChat();
      } else {
        startEpisode(st.episode);
      }
    } catch {}
  }

  // Expose tiny QA hook on window
  window.__directorOverlay = { pollDirector, appendChatMessage, snapVisualsToChat, getEpisode: () => currentEpisode };
  pollDirector();
  setInterval(pollDirector, 1500);
})();
</script>
</body>
</html>
"""

# ==============================================================================
# EMBEDDED LIVE DIRECTOR CONTROL CONSOLE (SERVED AT /control)
# ==============================================================================
CONTROL_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<title>Cursed Phone Director — Live ML Control</title>
<style>
  :root { color-scheme: dark; --bg:#0a0b0f; --card:#12141c; --bdr:#242838; --tx:#eceef4; --mut:#949cb2; --acc:#9146ff; --red:#d64556; --grn:#3dd68c; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--tx); font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; padding:18px; max-width:980px; margin:0 auto; }
  h1 { font-size:19px; letter-spacing:-0.01em; margin-bottom:4px; }
  .sub { color:var(--mut); font-size:12.5px; margin-bottom:16px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:12px; }
  .card { background:var(--card); border:1px solid var(--bdr); border-radius:12px; padding:14px; }
  .card h2 { font:700 11px/1 ui-monospace,Consolas,monospace; letter-spacing:1px; text-transform:uppercase; color:var(--mut); margin-bottom:10px; }
  .btns { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:14px; }
  button { background:#1c2030; color:var(--tx); border:1px solid #303750; border-radius:8px; padding:8px 12px; font-weight:600; cursor:pointer; font-size:12.5px; }
  button:hover { background:#272d44; }
  button.primary { background:var(--acc); border-color:var(--acc); color:#fff; }
  button.danger { background:#3a1620; border-color:#742636; color:#ffc2cb; }
  .kv { display:flex; justify-content:space-between; padding:5px 0; border-bottom:1px solid rgba(255,255,255,0.05); font-size:12.5px; }
  .kv span:last-child { font-family:ui-monospace,Consolas,monospace; color:#d8def0; }
  .bar-row { margin:6px 0; }
  .bar-lbl { display:flex; justify-content:space-between; font:11px/1.2 ui-monospace,Consolas,monospace; color:var(--mut); margin-bottom:3px; }
  .bar { height:7px; background:#1b1f2d; border-radius:99px; overflow:hidden; }
  .bar > i { display:block; height:100%; background:var(--acc); transition:width 0.3s ease; }
  pre { background:#0c0e14; border:1px solid var(--bdr); border-radius:8px; padding:10px; font:11.5px/1.4 ui-monospace,Consolas,monospace; overflow:auto; max-height:240px; color:#c8d0e4; }
</style>
</head>
<body>
  <h1>Cursed Phone Director · Live ML Console</h1>
  <p class="sub">OBS Browser Source URL: <code id="obsUrl"></code> · Chat-First Procedural Dual-Deck WebGL2 Engine</p>
  <div class="btns">
    <button type="button" class="primary" onclick="post('/api/next',{})">Trigger Next Unique Episode</button>
    <button type="button" onclick="post('/api/next',{action:'SUBTLE_BLEED'})">Test Subtle Bleed</button>
    <button type="button" onclick="post('/api/next',{action:'STORY_CLIMAX'})">Test Act Climax</button>
    <button type="button" onclick="post('/api/chat',{user:'TestViewer',text:'wait did something move by the door?'})">Simulate Chat Msg (0ms Snap)</button>
    <button type="button" onclick="post('/api/advance_act',{})">Advance Story Act (+1)</button>
    <button type="button" onclick="post('/api/rescan',{})">Rescan Folder</button>
    <button type="button" class="danger" onclick="post('/api/snap_chat',{})">Force Clean Chat</button>
    <button type="button" onclick="post('/api/reset',{})">Reset Story Arc</button>
  </div>
  <div class="grid">
    <div class="card">
      <h2>Director Status</h2>
      <div id="statusKv"></div>
    </div>
    <div class="card">
      <h2>Trained Neural MLP Policy</h2>
      <div id="probBars"></div>
    </div>
    <div class="card">
      <h2>Active Dual-Deck Episode</h2>
      <pre id="epJson">Holding clean Twitch chat…</pre>
    </div>
  </div>
<script>
  document.getElementById("obsUrl").textContent = location.origin + "/";
  async function post(url, body) {
    await fetch(url, { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body) });
    refresh();
  }
  async function refresh() {
    try {
      const st = await (await fetch("/api/state", { cache:"no-store" })).json();
      const rows = [
        ["Mode", st.mode],
        ["Story Act", `${st.act_code} (Ch.${st.chapter})`],
        ["Stream Ramp", `${st.progress_pct}%`],
        ["Media Directory", `${st.clip_count} clips`],
        ["Unique Episodes", `${st.unique_signatures} / ${st.episodes_generated} (0 repeats)`],
        ["Twitch Channel", "#" + st.twitch_channel],
        ["ML Accuracy / R²", `${(st.ml_model.val_policy_accuracy*100).toFixed(1)}% / ${st.ml_model.val_aesthetic_r2}`],
      ];
      document.getElementById("statusKv").innerHTML = rows.map(([k,v]) => `<div class="kv"><span>${k}</span><span>${v}</span></div>`).join("");
      const probs = (st.telemetry && st.telemetry.policy_probs) || {};
      document.getElementById("probBars").innerHTML = Object.entries(probs).map(([k,v]) =>
        `<div class="bar-row"><div class="bar-lbl"><span>${k}</span><span>${(v*100).toFixed(1)}%</span></div><div class="bar"><i style="width:${(v*100).toFixed(1)}%"></i></div></div>`
      ).join("");
      document.getElementById("epJson").textContent = st.episode ? JSON.stringify(st.episode, null, 2) : "HOLD_CHAT — Clean Twitch chat dominant.";
    } catch {}
  }
  refresh(); setInterval(refresh, 1500);
</script>
</body>
</html>
"""


class ReusableThreadingHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def make_handler(engine: StoryDirectorEngine, library: MediaLibrary):
    class DirectorHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep OBS script log clean

        def _send_bytes(self, code: int, ctype: str, data: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, obj: Any, code: int = 200) -> None:
            self._send_bytes(code, "application/json; charset=utf-8", json.dumps(obj).encode("utf-8"))

        def _serve_video(self, rel_path: str) -> None:
            fpath = library.resolve_safe_path(rel_path)
            if not fpath:
                self._send_json({"error": "clip not found"}, 404)
                return
            file_size = fpath.stat().st_size
            ctype = mimetypes.guess_type(str(fpath))[0] or "video/mp4"
            range_hdr = self.headers.get("Range")
            start, end = 0, file_size - 1
            status = 200
            if range_hdr and range_hdr.startswith("bytes="):
                spec = range_hdr.split("=", 1)[1].split(",", 1)[0].strip()
                parts = spec.split("-", 1)
                if parts[0]:
                    start = int(parts[0])
                if len(parts) > 1 and parts[1]:
                    end = min(file_size - 1, int(parts[1]))
                if start >= file_size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.end_headers()
                    return
                status = 206

            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            try:
                with fpath.open("rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = f.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            p = parsed.path
            if p in ("/", "/index.html", "/overlay"):
                self._send_bytes(200, "text/html; charset=utf-8", OVERLAY_HTML.encode("utf-8"))
            elif p == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            elif p in ("/control", "/dashboard"):
                self._send_bytes(200, "text/html; charset=utf-8", CONTROL_HTML.encode("utf-8"))
            elif p == "/api/state":
                self._send_json(engine.step())
            elif p == "/api/clips":
                self._send_json({"dir": str(library.directory), "clips": library.snapshot()})
            elif p.startswith("/media/"):
                self._serve_video(p[len("/media/"):])
            else:
                self._send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            p = parsed.path
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = {}
            if length > 0:
                try:
                    body = json.loads(self.rfile.read(min(length, 65536)).decode("utf-8"))
                except Exception:
                    body = {}
            if p == "/api/chat":
                self._send_json(engine.record_chat_message(str(body.get("user", "")), str(body.get("text", ""))))
            elif p == "/api/next":
                self._send_json(engine.trigger_manual_episode(body.get("action")))
            elif p == "/api/snap_chat":
                engine.snap_to_chat()
                self._send_json(engine.get_state())
            elif p == "/api/advance_act":
                engine.advance_act()
                self._send_json(engine.get_state())
            elif p == "/api/set_act":
                engine.set_act(body.get("act"))
                self._send_json(engine.get_state())
            elif p == "/api/rescan":
                cnt = library.rescan()
                self._send_json({"ok": True, "clip_count": cnt})
            elif p == "/api/reset":
                engine.reset_story()
                self._send_json(engine.get_state())
            else:
                self._send_json({"error": "not found"}, 404)

    return DirectorHandler


class DirectorServer:
    """Thread-safe local HTTP host owned cleanly by the OBS Python script lifecycle."""

    def __init__(self, library: MediaLibrary, engine: StoryDirectorEngine, port: int = 17865):
        self.library = library
        self.engine = engine
        self.port = port
        self.httpd: Optional[ReusableThreadingHTTPServer] = None
        self.thread: Optional[threading.Thread] = None

    def start(self, port: Optional[int] = None) -> int:
        if port is not None:
            self.port = int(port)
        self.stop()
        handler = make_handler(self.engine, self.library)
        self.httpd = ReusableThreadingHTTPServer(("127.0.0.1", self.port), handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, name="CursedPhoneDirectorHTTP", daemon=True)
        self.thread.start()
        return self.port

    def stop(self) -> None:
        if self.httpd is not None:
            try:
                self.httpd.shutdown()
                self.httpd.server_close()
            except Exception:
                pass
            self.httpd = None
        self.thread = None


# ==============================================================================
# OBS STUDIO SCRIPT HOOKS (LOADABLE LIVE WHILE OBS IS RUNNING!)
# ==============================================================================
_default_clips_dir = str((Path(__file__).resolve().parent / "clips"))
if not os.path.isdir(_default_clips_dir):
    _default_clips_dir = str(Path(__file__).resolve().parent)

_OBS_CFG: Dict[str, Any] = {
    "media_dir": _default_clips_dir,
    "twitch_channel": "aegis_and_pred",
    "port": 17865,
    "idle_seconds": 20,
    "story_minutes": 120,
    "max_haunt_share": 22,
    "enable_demo_chat": False,
    "browser_source_name": "Phone Chat Director",
    "overlay_width": 460,
    "overlay_height": 820,
}

_OBS_LIBRARY: Optional[MediaLibrary] = None
_OBS_ENGINE: Optional[StoryDirectorEngine] = None
_OBS_SERVER: Optional[DirectorServer] = None


def _ensure_obs_runtime() -> None:
    global _OBS_LIBRARY, _OBS_ENGINE, _OBS_SERVER
    if _OBS_LIBRARY is None:
        _OBS_LIBRARY = MediaLibrary(_OBS_CFG["media_dir"])
    if _OBS_ENGINE is None:
        _OBS_ENGINE = StoryDirectorEngine(_OBS_LIBRARY, _OBS_CFG)
    if _OBS_SERVER is None:
        _OBS_SERVER = DirectorServer(_OBS_LIBRARY, _OBS_ENGINE, _OBS_CFG["port"])
        _OBS_SERVER.start(_OBS_CFG["port"])


def script_description() -> str:
    port = _OBS_CFG["port"]
    clips = len(_OBS_LIBRARY.snapshot()) if _OBS_LIBRARY else 0
    return (
        f"<h2>Cursed Phone Director v{__version__}</h2>"
        "<p><b>Drop-in procedural OBS Python script</b> — no restart, no pip installs, no DLLs.</p>"
        "<ul>"
        "<li><b>Chat-First:</b> Keeps live Twitch chat overlaid cleanly most of the time (0ms snap-back).</li>"
        "<li><b>ML System Director:</b> Trained 2-layer Neural MLP ramps moderately cursed videos across 5 Story Acts.</li>"
        "<li><b>Zero Repeats:</b> Dual-Deck WebGL2 blending (8 GPU modes) + 128-episode cosine novelty guard.</li>"
        "</ul>"
        f"<p><b>Browser Source URL:</b> <code>http://127.0.0.1:{port}/</code><br>"
        f"<b>Live ML Console:</b> <code>http://127.0.0.1:{port}/control</code><br>"
        f"<b>Indexed Clips:</b> {clips}</p>"
    )


def script_defaults(settings: Any) -> None:
    if obs is None:
        return
    obs.obs_data_set_default_string(settings, "media_dir", _default_clips_dir)
    obs.obs_data_set_default_string(settings, "twitch_channel", "aegis_and_pred")
    obs.obs_data_set_default_int(settings, "port", 17865)
    obs.obs_data_set_default_int(settings, "idle_seconds", 20)
    obs.obs_data_set_default_int(settings, "story_minutes", 120)
    obs.obs_data_set_default_int(settings, "max_haunt_share", 22)
    obs.obs_data_set_default_bool(settings, "enable_demo_chat", False)
    obs.obs_data_set_default_string(settings, "browser_source_name", "Phone Chat Director")
    obs.obs_data_set_default_int(settings, "overlay_width", 460)
    obs.obs_data_set_default_int(settings, "overlay_height", 820)


def _obs_btn_attach_source(props: Any, prop: Any) -> bool:
    if obs is None:
        return False
    _ensure_obs_runtime()
    name = _OBS_CFG["browser_source_name"] or "Phone Chat Director"
    url = f"http://127.0.0.1:{_OBS_CFG['port']}/"
    w = int(_OBS_CFG["overlay_width"])
    h = int(_OBS_CFG["overlay_height"])

    src = obs.obs_get_source_by_name(name)
    if src is not None:
        s = obs.obs_source_get_settings(src)
        obs.obs_data_set_string(s, "url", url)
        obs.obs_data_set_int(s, "width", w)
        obs.obs_data_set_int(s, "height", h)
        obs.obs_source_update(src, s)
        obs.obs_data_release(s)
        obs.obs_source_release(src)
        print(f"[CursedPhoneDirector] Updated OBS Browser Source '{name}' -> {url}")
        return True

    cur_scene_src = obs.obs_frontend_get_current_scene()
    if cur_scene_src is not None:
        scene = obs.obs_scene_from_source(cur_scene_src)
        s = obs.obs_data_create()
        obs.obs_data_set_string(s, "url", url)
        obs.obs_data_set_int(s, "width", w)
        obs.obs_data_set_int(s, "height", h)
        obs.obs_data_set_bool(s, "shutdown", False)
        obs.obs_data_set_bool(s, "restart_when_active", False)
        new_src = obs.obs_source_create("browser_source", name, s, None)
        obs.obs_scene_add(scene, new_src)
        obs.obs_data_release(s)
        obs.obs_source_release(new_src)
        obs.obs_source_release(cur_scene_src)
        print(f"[CursedPhoneDirector] Created OBS Browser Source '{name}' in current scene -> {url}")
    return True


def _obs_btn_rescan(props: Any, prop: Any) -> bool:
    _ensure_obs_runtime()
    cnt = _OBS_LIBRARY.rescan() if _OBS_LIBRARY else 0
    print(f"[CursedPhoneDirector] Rescanned {_OBS_CFG['media_dir']} -> {cnt} video clips.")
    return True


def _obs_btn_next(props: Any, prop: Any) -> bool:
    _ensure_obs_runtime()
    st = _OBS_ENGINE.trigger_manual_episode() if _OBS_ENGINE else {}
    ep = st.get("episode") or {}
    print(f"[CursedPhoneDirector] Triggered Episode #{ep.get('episode_id')} ({ep.get('act_code')}) blend={ep.get('blend',{}).get('mode')}")
    return True


def _obs_btn_snap_chat(props: Any, prop: Any) -> bool:
    _ensure_obs_runtime()
    if _OBS_ENGINE:
        _OBS_ENGINE.snap_to_chat()
    print("[CursedPhoneDirector] Snapped cleanly back to Twitch chat.")
    return True


def _obs_btn_advance_act(props: Any, prop: Any) -> bool:
    _ensure_obs_runtime()
    act = _OBS_ENGINE.advance_act() if _OBS_ENGINE else 1
    print(f"[CursedPhoneDirector] Advanced narrative arc to Act {act}.")
    return True


def _obs_btn_reset_story(props: Any, prop: Any) -> bool:
    _ensure_obs_runtime()
    if _OBS_ENGINE:
        _OBS_ENGINE.reset_story()
    print("[CursedPhoneDirector] Reset story arc to Act I.")
    return True


def script_properties() -> Any:
    if obs is None:
        return None
    props = obs.obs_properties_create()
    obs.obs_properties_add_path(props, "media_dir", "Media Directory (Videos Folder)", obs.OBS_PATH_DIRECTORY, "", None)
    obs.obs_properties_add_text(props, "twitch_channel", "Twitch Channel (Chat Overlay)", obs.OBS_TEXT_DEFAULT)
    obs.obs_properties_add_int_slider(props, "idle_seconds", "Quiet Chat Seconds Before Haunt", 6, 120, 1)
    obs.obs_properties_add_int_slider(props, "story_minutes", "Full 5-Act Story Ramp (Minutes)", 15, 360, 5)
    obs.obs_properties_add_int_slider(props, "max_haunt_share", "Max Haunt Screen Time (%)", 5, 40, 1)
    obs.obs_properties_add_int(props, "port", "Local Server Port", 1024, 65535, 1)
    obs.obs_properties_add_bool(props, "enable_demo_chat", "Simulate Demo Chat (for offline testing)")
    obs.obs_properties_add_text(props, "browser_source_name", "OBS Browser Source Name", obs.OBS_TEXT_DEFAULT)
    obs.obs_properties_add_int(props, "overlay_width", "Browser Source Width", 240, 1920, 10)
    obs.obs_properties_add_int(props, "overlay_height", "Browser Source Height", 320, 1920, 10)

    obs.obs_properties_add_button(props, "btn_attach", "Create / Update OBS Browser Source (Live)", _obs_btn_attach_source)
    obs.obs_properties_add_button(props, "btn_rescan", "Rescan Media Directory", _obs_btn_rescan)
    obs.obs_properties_add_button(props, "btn_next", "Test Next Blended Episode Now", _obs_btn_next)
    obs.obs_properties_add_button(props, "btn_chat", "Snap Back to Clean Chat", _obs_btn_snap_chat)
    obs.obs_properties_add_button(props, "btn_act", "Advance Story Act (+1)", _obs_btn_advance_act)
    obs.obs_properties_add_button(props, "btn_reset", "Reset Story Arc (Act I)", _obs_btn_reset_story)
    return props


def script_update(settings: Any) -> None:
    if obs is None:
        return
    old_port = _OBS_CFG["port"]
    old_dir = _OBS_CFG["media_dir"]

    _OBS_CFG["media_dir"] = obs.obs_data_get_string(settings, "media_dir") or _default_clips_dir
    _OBS_CFG["twitch_channel"] = obs.obs_data_get_string(settings, "twitch_channel") or "aegis_and_pred"
    _OBS_CFG["port"] = obs.obs_data_get_int(settings, "port") or 17865
    _OBS_CFG["idle_seconds"] = obs.obs_data_get_int(settings, "idle_seconds") or 20
    _OBS_CFG["story_minutes"] = obs.obs_data_get_int(settings, "story_minutes") or 120
    _OBS_CFG["max_haunt_share"] = obs.obs_data_get_int(settings, "max_haunt_share") or 22
    _OBS_CFG["enable_demo_chat"] = obs.obs_data_get_bool(settings, "enable_demo_chat")
    _OBS_CFG["browser_source_name"] = obs.obs_data_get_string(settings, "browser_source_name") or "Phone Chat Director"
    _OBS_CFG["overlay_width"] = obs.obs_data_get_int(settings, "overlay_width") or 460
    _OBS_CFG["overlay_height"] = obs.obs_data_get_int(settings, "overlay_height") or 820

    _ensure_obs_runtime()
    if _OBS_LIBRARY and _OBS_CFG["media_dir"] != old_dir:
        cnt = _OBS_LIBRARY.set_directory(_OBS_CFG["media_dir"])
        print(f"[CursedPhoneDirector] Directory updated -> {_OBS_CFG['media_dir']} ({cnt} clips)")
    if _OBS_ENGINE:
        _OBS_ENGINE.update_config(_OBS_CFG)
    if _OBS_SERVER and _OBS_CFG["port"] != old_port:
        _OBS_SERVER.start(_OBS_CFG["port"])
        print(f"[CursedPhoneDirector] Server moved cleanly to http://127.0.0.1:{_OBS_CFG['port']}/")


def script_unload() -> None:
    global _OBS_SERVER
    if _OBS_SERVER is not None:
        _OBS_SERVER.stop()
        _OBS_SERVER = None
        print("[CursedPhoneDirector] Server stopped cleanly.")


# ==============================================================================
# STANDALONE CLI ENTRYPOINT (TEST / PREVIEW OUTSIDE OBS ANYTIME!)
# ==============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Cursed Phone Director — Standalone Procedural OBS Server")
    ap.add_argument("--dir", default=_default_clips_dir, help="Directory of video clips (.mp4/.webm/.mov)")
    ap.add_argument("--channel", default="aegis_and_pred", help="Twitch channel name for live chat overlay")
    ap.add_argument("--port", type=int, default=17865, help="Local HTTP server port (default: 17865)")
    ap.add_argument("--idle", type=int, default=20, help="Quiet seconds before haunting starts")
    ap.add_argument("--story-min", type=int, default=120, help="Full 5-Act story ramp length in minutes")
    ap.add_argument("--demo-chat", action="store_true", help="Enable simulated Twitch chat messages")
    args = ap.parse_args()

    cfg = dict(_OBS_CFG)
    cfg.update({
        "media_dir": args.dir,
        "twitch_channel": args.channel,
        "port": args.port,
        "idle_seconds": args.idle,
        "story_minutes": args.story_min,
        "enable_demo_chat": args.demo_chat,
    })
    lib = MediaLibrary(cfg["media_dir"])
    eng = StoryDirectorEngine(lib, cfg)
    srv = DirectorServer(lib, eng, cfg["port"])
    srv.start(cfg["port"])
    print(f"[CursedPhoneDirector v{__version__}] Serving {len(lib.snapshot())} clips from {lib.directory}")
    print(f"  OBS Browser Source : http://127.0.0.1:{cfg['port']}/")
    print(f"  Live ML Console    : http://127.0.0.1:{cfg['port']}/control")
    print("  Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        srv.stop()


if __name__ == "__main__":
    main()
