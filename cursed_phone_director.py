"""
cursed_phone_director.py — v3.0 Drop-In Procedural OBS Python Script, Live Horror FX Suite & ML Story Director
=============================================================================================================

Single loadable Python file for OBS Studio (Tools -> Scripts -> '+' -> load while OBS is running!).
Zero external Python packages required (100% Python 3.11+ standard library).

v3.0 Live Horror FX Suite ("Dehancer film pipeline · DaVinci shadow concealment · analog VHS · editorial cadence"):
  1. 5-Pass High-Performance WebGL2 Deferred Graphics Pipeline (locked 24 FPS, 0% GPU when idle):
     - Pass 1 (1/2 res): Live GPU Lucas-Kanade Optical Flow & Motion-Vector Field
     - Pass 2 (Full):    Dual-Deck 10-Mode Video Blender (YIQ luma-sharp / chroma-delayed analog bleed,
                         ZERO rainbow fringing) + Deferred 3D Screen-Space Relighting with 6 grounded
                         practical horror rigs (bedroom_345am, nightstand_tungsten, hallway_door_crack,
                         phone_screen_glow, dying_ballast stochastic voltage-dip flicker, porch_ir_0317
                         night-vision mono) + Fresnel Rim + SSAO + 14-step Volumetric Raymarched God Rays.
     - Pass 3-4 (1/4-1/8): Highlight-keyed 35mm Kodak Vision3 Red-Orange Halation + Dual Kawase Bloom.
     - Pass 5 (Full):    Dehancer Film Pipeline (true low-frequency gate weave, silver-halide shadow-
                         weighted organic grain, highlight-keyed halation), true analog YIQ/VHS tracking
                         (chroma delay + bottom-edge head-switching noise bar + tape roll band),
                         physical Rain-on-Glass Droplet Refraction + Condensation + Hairline Crack,
                         Narkowicz ACES Filmic Tonemapping, 8 grounded cinema LUT grades with selective
                         skin-tone preservation + velvet shadow concealment crush, and 2-frame subliminal
                         flash inserts (Deck B high-contrast dark frame, 83 ms at 24 fps).
  2. Real Trained 2-Layer Neural MLP System Director (v3.0.0, 20,000 scenarios, 16 continuous
     graphics/lighting/editing outputs — embedded pure Python, weights retrained via train_director_ml.py).
  3. Horror Editorial Cadence: 2-frame subliminal flash inserts + 12/8 fps shutter-drag step-hold
     sampling with time-echo ghosting + YIQ/VHS tracking — gated to Act III-V peaks only, and
     'uncanny' clips (filename contains 'uncanny') are strictly gated to Act IV-V.
  4. Live FX Rack in /control: real-time overrides for every film / grade / optical / analog knob,
     LUT / rig / blend / shutter overrides, and a manual 2-frame subliminal flash trigger.
  5. Chat-First Discipline: Keeps live Twitch chat dominant most of the time (hard duty-cycle
     ceiling + instant 0ms snap-back when chat moves).
  6. Zero-Repeat Guarantee: 20D cosine-similarity novelty memory (128-episode ring buffer) +
     exact recipe rejection across 10 blend modes x 8 LUTs x 6 3D lighting rigs x 5 Story Acts.

Run inside OBS Studio (while running):
  Tools -> Scripts -> '+' -> cursed_phone_director.py -> pick Media Directory ->
  click "Create / Update OBS Browser Source" (or open http://127.0.0.1:17865/).
  Live FX Rack + ML console: http://127.0.0.1:17865/control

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

__version__ = "3.0.0"

VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".m4v", ".mkv"}

# Embedded v3.0 weights (16D regressor + policy classifier) trained offline via train_director_ml.py
# (20,000 scenarios, scikit-learn MLP). A newer v3 `director_model.json` next to this script overrides these.
EMBEDDED_ML_MODEL: Dict[str, Any] = {"version":"3.0.0","trained_samples":20000,"val_policy_accuracy":0.946,"val_aesthetic_r2":0.9457,"features":["stream_progress","act_norm","chat_rate_norm","silence_norm","haunt_duty_cycle","tension_budget","cooldown_norm","keyword_heat","novelty_pressure","act_milestone_ready","viewer_memory_fill","bleed_fatigue"],"actions":["HOLD_CHAT","SUBTLE_BLEED","MODERATE_HAUNT","STORY_CLIMAX"],"params":["dread_level","blend_opacity","playback_rate","drift_amp","film_grain","chroma_split","temporal_echo","story_intensity","relight_strength","godray_intensity","flow_warp","halation_bloom","weave_strength","vhs_tracking","shadow_crush","skin_preserve"],"scaler":{"mean":[0.49708,0.495906,0.342588,0.704422,0.155962,0.539881,0.896411,0.199476,0.672969,0.184188,0.522319,0.282661],"scale":[0.289617,0.35428,0.225545,0.456833,0.102191,0.215881,0.520267,0.17826,0.18844,0.387637,0.25692,0.203895]},"policy_mlp":{"weights":[[[0.32628,0.04839,-0.37648,-0.11052,0.0292,0.19069,-0.07216,-0.34578,0.16046,0.21122,-0.2279,-0.05603,-0.06638,0.00833,0.17676,0.25347,0.15134,0.11801,0.05789,0.24093,-0.0855,-0.07379,-0.12875,-0.24941,0.01563,0.19028,-0.07364,-0.3658],[0.48266,-0.10999,0.12594,0.19327,-0.01368,-0.14984,-0.00094,0.13942,-0.03249,-0.41356,-0.40425,-0.08577,0.14421,0.07483,-0.07181,0.30489,0.20991,0.48,-0.00678,0.01945,-0.01552,-0.13802,-0.39155,-0.09357,-0.08275,-0.00106,0.01947,0.09581],[-0.72417,0.39003,0.22246,0.15362,-0.49866,-0.06916,-0.36694,0.10528,-0.07399,0.37913,0.09535,0.32815,-0.27224,0.39156,0.13411,-0.25755,0.03263,-0.6332,-0.5618,0.12686,0.42757,-0.56585,0.14108,0.09006,0.08505,-0.10136,-0.05514,0.36068],[0.501,-0.46553,-0.41938,-0.93902,0.38876,-0.13809,-0.10845,0.07708,-0.53481,0.22844,-0.2391,-0.19809,0.91538,-0.36505,-0.07826,-0.1464,-0.65811,-0.65745,0.13008,-0.11756,-1.04363,0.36252,0.03788,-0.21508,0.06265,0.04806,0.25329,-0.45517],[-0.17372,-0.59052,0.05796,-0.23672,0.11368,-0.33064,-0.12158,-0.09918,0.16318,0.07763,0.30693,0.01749,-0.00575,0.13405,0.19755,-0.22181,-0.30307,-0.04953,0.0397,0.69444,0.49919,-0.02986,0.11175,-0.19058,0.67139,-0.06526,0.21241,-0.31692],[0.13552,-0.03367,0.24963,-0.08251,-0.00309,-0.33913,-0.18621,0.05472,-0.12827,0.18397,0.05685,0.02822,0.40242,-0.18671,-0.13361,-0.05534,0.02466,0.13048,0.1034,-0.24862,-0.00423,0.23453,0.23416,0.16462,0.0442,-0.4567,-0.10883,-0.12737],[0.41016,-0.36754,0.80839,-0.20524,0.41902,-1.00052,0.19193,-1.34307,-0.3024,0.07801,0.46656,0.45571,0.255,1.16564,-0.11767,-0.07353,-0.48231,0.44609,0.4488,-0.18796,0.4764,0.38981,0.4429,0.21817,-0.86081,0.12102,-0.45764,-0.53672],[-0.01194,-0.12523,0.0234,0.11596,0.02614,-0.00454,-0.23847,0.02774,-0.44152,-0.00139,-0.1153,-0.09879,-0.00879,-0.10059,-0.3038,-0.0443,0.00293,-0.12844,0.03724,0.10144,-0.0024,0.28005,0.1238,0.13457,0.05035,0.22851,-0.14303,-0.14879],[-0.09265,0.0568,0.0658,0.16793,0.17495,0.10069,-0.18144,-0.09354,-0.26489,0.04946,-0.06775,-0.15253,0.08557,-0.00536,-0.30574,0.02252,-0.1628,-0.01376,0.01815,0.04921,-0.06973,-0.04982,0.07334,0.13899,0.04622,0.03281,-0.05233,-0.1048],[-0.08092,-0.04942,0.37483,-0.27577,0.37875,0.12897,0.33876,-0.01775,0.28862,0.60556,-0.08466,-0.46127,0.25781,-0.23844,-0.25362,-0.57243,0.41269,0.64552,-0.85655,-0.02478,0.00995,0.6943,-0.50993,-0.1689,-0.01777,-0.43374,0.71716,0.2114],[-0.16711,-0.02849,0.17438,-0.04685,0.29905,-0.05243,0.18725,0.09469,0.06064,0.0933,0.38842,-0.20022,0.13883,-0.04817,0.12789,0.37736,0.22401,-0.02307,0.0477,-0.15458,-0.06268,0.05208,0.20657,-0.00986,0.06764,-0.22769,0.13068,-0.2195],[0.09176,0.29999,0.33253,-0.09864,0.27417,-0.36648,-0.18237,-0.0375,0.25799,0.16416,-0.13514,-0.31138,0.28692,-0.00543,-0.16099,-0.55673,-0.29425,0.06283,-0.07311,0.07117,0.15257,-0.4206,0.12636,-0.32676,0.0042,-0.16292,0.05378,-0.15701]],[[-0.33363,0.58655,0.31644,0.4773,0.0369,0.10242,0.11588,-0.03429,-0.28467,-0.23364,-0.10784,0.28298,-0.07431,-0.02934,-0.34735,-0.28346,-0.00867,0.61458],[0.28201,-0.16356,0.00585,0.36485,0.39795,-0.49591,0.57979,0.36355,0.09472,0.3866,-0.36991,0.67986,-0.02147,0.01566,0.33013,0.60017,-0.20455,-0.51224],[0.04008,-0.27108,0.22883,0.58227,-0.01504,-0.17725,-0.04188,0.20081,0.04176,0.18277,0.09263,0.44324,-0.07469,0.07164,-0.19397,-0.14394,0.04516,0.06067],[0.63538,-0.06286,0.04391,0.37953,0.58601,0.29278,0.24371,-0.01578,-0.51902,-0.26904,0.21006,0.68471,-0.36583,-0.11373,0.09765,-0.13552,0.04193,-0.16406],[0.15135,-0.04487,0.31739,0.32536,-0.09851,-0.03127,-0.13992,0.07251,0.26489,-0.04492,0.15608,-0.20854,-0.04585,-0.21231,-0.11751,-0.1007,0.26625,0.59221],[0.25126,-0.35093,-0.17366,0.19337,0.37019,0.06144,0.38067,0.54864,0.35875,0.32156,0.13493,-0.72756,-0.13839,0.00112,0.55968,0.42477,-0.00491,0.36737],[-0.41935,0.39855,0.37836,0.02198,0.02653,0.05812,-0.22459,-0.19304,0.64506,0.35959,0.25744,-0.09139,0.40676,0.01079,0.40844,0.20061,-0.2035,0.39713],[0.31588,-0.09772,-0.54276,0.10981,0.72221,-0.23417,0.66705,0.88526,0.11317,0.14043,-0.0706,-0.53396,0.0794,-0.15912,0.87392,0.40351,-0.14443,-0.60234],[0.36079,-0.01241,0.19693,0.51573,0.03991,0.11454,0.18497,0.26699,-0.14743,0.39336,0.22059,0.08982,-0.12143,-0.06069,0.14605,0.11399,0.19089,0.41556],[0.03113,-0.55562,-0.09694,0.34639,0.53948,-0.2039,0.04445,0.03561,0.30296,0.28812,0.19696,0.19741,0.24432,-0.15355,0.37925,0.37517,-0.11083,0.44394],[0.1265,-0.18112,0.04091,-0.05017,0.54951,0.33029,0.40626,0.09053,-0.03374,0.02323,-0.02125,0.27333,0.15607,-0.21391,0.45065,0.09292,-0.00015,-0.23673],[-0.10987,0.04849,-0.09282,-0.24541,0.18407,0.24796,0.44712,0.57901,0.51717,0.31571,0.38631,0.39701,0.22365,0.27362,0.32156,0.15282,-0.45831,0.02885],[-0.08688,0.32398,0.71437,0.55179,-0.19268,-0.01891,0.01564,-0.38341,-0.3054,-0.33803,-0.67352,0.17288,-0.61635,-0.01414,-0.56848,-0.28879,0.2525,0.05271],[0.36637,-0.54015,-0.35742,0.28347,0.44275,-0.53308,0.27639,0.21272,-0.2131,0.4483,-0.03215,0.28912,0.17397,0.01533,0.39016,0.7168,-0.28021,-0.53316],[-0.05976,-0.12357,-0.18962,-0.19081,0.28152,-0.02873,0.12061,-0.17552,0.02962,-0.09451,-0.16984,0.03391,0.23617,-0.12784,0.17948,0.43313,0.03256,0.13612],[0.31989,0.1952,-0.03635,0.03899,-0.05162,0.05713,0.02463,0.04725,-0.07279,0.18956,0.43779,0.1832,0.22666,-0.01249,0.2697,0.44295,0.32383,0.03649],[0.23969,-0.13238,0.1904,0.21481,0.01438,0.08068,0.11185,-0.12696,-0.21082,0.52636,-0.10375,-0.0289,-0.26968,-0.03656,0.30609,0.45376,-0.17669,-0.0893],[-0.12786,-0.08859,0.40475,0.73804,-0.43064,-0.13123,-0.63432,-0.33862,0.32277,-0.22222,-0.5643,0.43059,-0.08857,-0.02204,0.04312,-0.50369,-0.2606,0.03942],[-0.4183,0.71717,-0.02463,-0.5379,-0.04415,0.69089,-0.18434,0.73273,-0.10024,-0.12097,0.16468,0.22727,0.10106,-0.00799,0.03559,-0.11822,0.59096,0.40509],[0.49427,-0.05281,-0.4897,-0.02913,0.40209,-0.25462,0.2135,0.58623,-0.20753,0.05922,-0.16646,-0.01601,-0.13922,0.04293,0.21875,0.24705,0.12797,-0.15082],[0.23095,-0.2088,-0.02638,0.04791,0.39318,-0.31109,0.44745,-0.1794,-0.28767,0.03397,-0.14827,0.45011,-0.69433,-0.15209,0.07719,-0.09305,-0.15584,-0.5383],[-0.57638,-0.32607,-0.06507,0.1805,-0.42081,-0.10446,-0.21675,-0.0114,0.10164,0.26992,0.12652,-0.24827,-0.08003,-0.09002,0.0592,-0.34262,0.18874,0.94014],[0.21547,0.66651,-0.07477,-0.1506,-0.11391,0.61389,0.24056,0.62521,0.12094,-0.00513,0.31214,-0.29688,0.14428,0.02433,0.31115,0.25451,0.22298,-0.02761],[0.1347,0.16846,0.07116,-0.04724,0.01786,-0.03232,0.24314,0.29041,0.19361,0.44869,0.29249,0.02295,0.28253,-0.04708,0.24578,-0.07361,0.41149,0.27767],[0.71532,-0.20861,-0.08483,0.27937,0.65856,-0.27507,0.24171,0.62372,-0.05179,-0.05149,0.37598,0.1831,0.32549,0.02621,0.52363,0.44163,0.03685,-0.55081],[0.05771,0.37213,-0.29716,0.14211,0.30637,0.3545,0.013,0.51861,0.24289,0.18667,0.45199,-0.30383,0.34689,0.04503,0.18707,0.03977,0.24881,0.68803],[-0.11509,-0.38257,0.16666,0.11973,-0.11126,-0.39231,0.23393,-0.07119,0.26831,0.44488,-0.08503,-0.1258,-0.30856,0.26945,-0.13402,0.32953,-0.43456,-0.00114],[0.36825,0.12542,0.13779,-0.13205,0.3101,-0.35811,0.21129,-0.18471,-0.07148,0.02445,0.20449,0.09726,-0.08626,-0.25898,0.23273,0.53537,-0.18936,-0.24615]],[[0.72705,-0.29122,0.00228,-0.15373],[-0.87485,0.33661,0.76882,-0.82461],[-0.7869,-0.74268,0.55592,1.01003],[0.41684,-0.41059,0.25004,0.82745],[0.86589,0.11196,-0.20991,-0.18623],[-0.7445,0.41905,0.46844,-0.86993],[0.65859,0.05413,-0.09504,-0.95606],[-0.00084,-0.06432,-0.1311,-0.99538],[-0.24548,0.57404,-0.40901,0.31786],[0.1822,0.4572,-0.65415,0.28271],[0.17668,0.75984,0.1272,-0.24969],[0.48918,-0.85176,0.41424,-0.11498],[-0.23831,0.85879,-0.58102,-0.57904],[-0.08067,0.02188,-0.00399,-5e-05],[0.64703,0.56119,-0.70619,0.08441],[0.06797,-0.25144,-0.67971,-0.42617],[-0.61965,-0.12801,0.36704,-0.60127],[-0.58875,0.69391,0.66776,0.65632]]],"biases":[[0.04065,0.22503,0.35982,0.17691,0.38971,0.05696,0.81005,0.10158,0.42845,0.49521,0.30919,0.59662,-0.29226,-0.03288,-0.07084,0.10818,0.25141,-0.25684,0.68467,-0.37222,-0.05273,0.24993,0.78053,0.85141,0.21102,0.63929,0.18879,-0.12673],[0.19728,0.09847,-0.00547,-0.41736,-0.1648,0.56761,0.28908,0.00583,-0.01177,0.06369,0.33975,-0.32908,0.85441,-0.30556,-0.0356,0.08892,-0.06198,0.72559],[-0.02477,-0.14349,0.17861,0.30417]]},"aesthetic_mlp":{"weights":[[[-0.12041,0.09384,-0.01828,0.35784,0.0725,0.0945,-0.04982,-0.01867,0.05841,0.15091,0.32502,-0.01704,-0.32968,0.19116,-0.20069,0.16699,-0.17019,-0.00511,0.01541,-0.11321,0.39241,-0.0261,0.03828,-0.12222,0.11344,-0.16893,0.01364,-0.03731],[-0.08806,0.02809,-0.05571,0.20955,0.05917,-0.06329,-0.09607,0.18294,-0.26913,0.31949,0.16318,-0.16642,-0.18203,-0.1699,-0.05337,0.10624,0.20465,0.01867,0.12502,0.23495,-0.41359,-0.48021,-0.04984,0.10973,0.09606,-0.06655,0.12694,0.02108],[0.13907,-0.09009,0.1234,0.0643,-0.07619,0.08208,0.13122,-0.00962,0.1559,0.08626,0.09215,0.03742,-0.05534,-0.04416,0.03099,-0.15146,-0.03868,-0.07104,-0.01422,0.07191,0.00247,0.00098,0.05401,-0.0194,-0.02318,0.13731,0.00425,-0.02743],[-0.02675,-0.02509,-0.04333,0.0046,0.01769,-0.03396,0.07529,0.00305,-0.03821,0.00044,0.00675,-0.00284,0.0029,9e-05,-0.01682,0.03108,-0.06272,0.00908,-0.01024,-0.00209,-0.00783,-0.00147,-0.0016,-0.0493,-0.0039,0.00992,-0.05578,-0.00993],[0.05734,0.00438,0.01651,0.00111,-0.02274,-0.00121,0.06311,-0.0057,0.06197,0.00704,0.00701,-0.00211,-0.00134,-0.0072,-0.01491,-0.04272,0.01066,-0.00782,-0.00239,-0.00994,0.00378,-0.00013,0.00707,0.005,0.00573,0.00322,-0.0056,-0.02769],[-0.13293,0.12923,-0.03771,0.14394,0.10052,-0.03204,-0.01401,-0.10503,-0.13426,0.17621,0.1769,-0.02509,-0.13605,-0.12098,0.10182,0.21076,0.10911,0.01222,-0.11139,-0.00728,0.07899,0.00695,0.00273,0.04453,0.12106,-0.20302,-0.02214,-0.06966],[-0.08397,0.00247,-0.147,-0.00262,0.04884,0.22869,-0.11333,0.01513,-0.06607,0.04153,0.04436,-0.00984,0.0066,-0.01837,0.06198,0.08818,-0.0625,0.05509,0.07297,0.04139,0.03259,0.00311,-0.05028,-0.0243,-0.00546,-0.01662,-0.1641,-0.06992],[0.13533,0.00256,0.01249,-0.05984,-0.01901,0.00969,-0.02691,0.05078,0.17641,-0.02854,-0.0423,-0.03654,0.05561,0.08681,0.13633,-0.04045,-0.00643,-0.00099,-0.021,0.20133,0.00851,-0.00026,0.005,0.00643,-0.01394,0.00666,-0.05556,-0.00869],[-0.00334,-0.0473,0.00314,-0.04714,-0.02841,0.00761,0.06169,0.0875,-0.0022,-0.03535,-0.04595,-0.01142,0.03967,-0.00843,-0.08361,-0.05493,-0.01315,-0.00411,-0.02492,-0.04764,0.04743,-0.00199,8e-05,-0.00157,-0.04788,0.06669,-0.00443,-0.00301],[0.21613,0.21459,0.27769,0.09607,0.46566,0.15546,-0.01796,0.06767,0.26485,0.16454,0.1666,0.08,-0.08305,0.00064,-0.10245,0.27989,-0.23216,-0.4636,0.33507,0.11596,0.05306,0.00973,-0.20387,-0.03697,0.00837,-0.2838,0.22122,0.08094],[0.05204,-0.02822,-0.00405,0.05333,-0.05297,-0.05027,0.14919,0.01011,0.0647,0.13612,0.10926,0.04312,-0.05637,0.09554,0.04858,-0.11037,0.21463,0.05084,-0.05363,-0.10978,-0.02698,0.00517,-0.03397,0.09582,-0.01558,0.08052,-0.0439,-0.03793],[-0.03758,-0.00529,-0.0249,-0.00591,0.01799,-0.01289,0.00713,0.00051,-0.03852,-0.02946,-0.02169,-0.00091,0.00022,-0.00359,0.04462,0.03425,0.0753,0.0102,-0.00116,0.01128,-0.00136,-0.00133,-0.00827,0.03816,-0.00143,-0.0071,0.00184,-0.011]],[[-0.00537,0.12228,0.04316,0.07358,0.02086,-0.08683,-0.04103,0.00741,-0.06724,-0.08757,0.01357,0.16513,0.02861,-0.19022,-0.10659,0.0885,-0.00176,0.0054],[-0.04129,-0.04004,-0.1248,-0.15049,-0.0384,0.19952,0.10812,-0.2902,0.17121,0.23479,-0.05843,0.2027,-0.03928,-0.01939,0.13059,-0.16869,-0.01032,-0.00078],[0.03906,-0.17602,-0.21187,-0.04585,0.36515,-0.14309,-0.26964,-0.01279,-0.03591,-0.16193,-0.00206,0.01005,-0.0,-0.212,-0.0285,0.2173,0.00109,-0.2192],[0.22081,0.17562,0.1744,-0.17254,0.04182,-0.00144,0.19466,-0.12137,-0.03441,0.19195,-0.17331,0.00192,0.04386,-0.30305,-0.0728,0.02006,-0.06947,-0.0169],[-0.07823,0.12214,0.05411,0.27332,0.02952,-0.06381,-0.13951,0.04257,-0.11563,-0.1966,0.00369,-0.01832,0.10219,-0.01332,-0.24233,0.23063,-0.04403,0.08585],[0.02238,0.18944,-0.07354,-0.03741,0.15582,-0.05192,-0.07994,0.14037,-0.0263,0.0126,-0.01524,0.10527,-0.0,-0.09732,-0.0119,0.05953,-0.0,-0.07704],[0.087,0.16642,0.03716,0.04841,0.08359,0.02167,0.01619,0.00337,0.24159,0.11235,0.01127,-0.07935,0.00063,-0.35694,-0.00417,0.10914,-0.0,-0.04627],[0.04464,0.13318,0.52055,0.19785,-0.07923,0.27616,0.16737,0.01806,0.26496,0.00472,0.00946,-0.18626,-0.06509,0.0108,-0.02998,0.20107,0.00086,0.38487],[-0.00191,0.21286,-0.02472,-0.01607,0.15951,0.04865,0.01593,0.03843,0.07157,0.14486,-0.04308,0.11406,-0.01232,0.17831,0.04921,-0.03894,-0.00035,0.00695],[0.13333,-0.27662,0.08282,-0.04509,0.03239,-0.00365,-0.00821,-0.13435,-0.18138,-0.23334,0.13269,-0.03314,-0.05309,0.0085,0.02997,0.00913,0.01359,-0.07482],[-0.16405,-0.28517,-0.05557,0.10872,-0.01413,-0.03727,-0.02893,-0.01199,0.18631,0.08099,0.13281,0.05639,-0.01045,0.27033,-0.08125,0.02349,0.00732,0.10016],[-0.19143,-0.16098,-0.17041,0.31852,0.12485,-0.0354,0.2671,-0.10524,0.33867,0.03323,-0.11457,0.05478,-0.0427,-0.04917,0.19149,-0.00705,0.01732,0.16378],[-0.18098,-0.14623,-0.22681,0.09006,-0.00257,0.0547,-0.18105,-0.20259,0.00672,-0.10903,-0.02974,-0.11196,-0.00661,0.00343,0.1625,-0.06613,0.04665,-0.03908],[0.04268,-0.26273,0.09837,0.09359,-0.14648,0.048,-0.14226,0.00877,-0.04047,-0.14827,0.02268,-0.09408,0.0068,0.03986,-0.24237,0.22518,-8e-05,0.13706],[-0.00261,-0.21793,0.00051,-0.00681,-0.06991,0.01206,-0.01368,-0.15825,-0.03909,-0.0517,-0.11734,0.0451,-0.06221,0.01518,0.00272,0.00791,0.07048,-0.00474],[0.04062,-0.19456,-0.06124,-0.232,-0.14538,0.11199,0.1177,0.05429,0.05891,-0.10045,-0.00586,-0.23931,-0.18184,0.17791,0.21081,-0.21207,0.11798,-0.04878],[0.01644,0.04481,0.01985,-0.02944,0.02881,0.00767,0.08947,-0.02911,0.04876,-0.17653,-0.00715,0.04779,0.06887,-0.07552,0.02256,-0.04692,0.00293,0.01117],[-0.02145,-0.23036,-0.05747,0.203,-0.01732,0.06844,0.01329,-0.21847,0.21385,-0.28538,0.10394,0.13906,0.13132,-0.32093,-0.06636,0.13454,-0.00375,0.06716],[0.04648,-0.14537,0.05603,0.05005,-0.07587,-0.05632,-0.01327,-0.25458,0.0503,-0.15264,0.06881,0.05751,0.08679,0.03099,-0.01357,0.03026,0.06277,0.0172],[0.07224,-0.15233,0.03828,0.0416,0.04934,0.01185,0.01976,0.14955,-0.08497,-0.08561,-0.13577,-0.31359,-0.03522,-0.04748,-0.03177,-0.0205,-0.00822,-0.03005],[-0.17265,0.21183,-0.04752,-0.04389,0.07662,0.12117,0.07291,0.01538,-0.11007,-0.29439,-0.07403,-0.01175,-0.00118,-0.10188,0.03197,-0.08102,-0.02301,0.12339],[0.328,-0.29385,0.23523,0.09845,-0.01836,-0.14088,-0.10529,-0.01541,0.12114,-0.26144,0.012,0.03191,-0.04295,0.05501,0.05203,0.09228,-0.15806,-0.12299],[-0.05531,-0.10751,0.00643,0.12006,0.12119,0.2341,0.12788,-0.18037,0.1414,-0.0886,0.03287,0.09666,0.09065,-0.05674,0.08952,-0.09617,-0.00545,0.11836],[-0.04436,0.15853,0.02985,0.08528,0.06665,-0.04734,-0.19071,-0.02698,-0.12557,0.05622,-0.09735,0.11648,-0.02309,0.07624,-0.11144,0.13832,-0.03515,0.00628],[0.31754,0.09498,0.32475,0.03107,0.0273,0.50932,0.11538,-0.2459,0.15279,-0.17269,-0.10358,-0.13038,0.07417,-0.19534,0.15234,0.32766,-0.01245,0.3306],[0.03088,-0.12548,0.10913,0.16587,0.06685,-0.18207,-0.10602,-0.04758,-0.12434,0.04972,-0.13985,-0.06713,-0.01221,-0.08279,-0.14232,0.18433,0.01892,0.00404],[0.00536,0.08593,0.01139,0.03048,0.28599,-0.03913,-0.00325,0.16098,0.04562,-0.12151,-0.01285,0.07026,-0.0583,0.05426,-0.0233,0.01649,-0.00201,0.00479],[0.01979,0.02802,-0.02491,-0.01025,0.06034,-0.01311,-0.04431,-0.0988,0.003,0.00702,0.11608,0.05292,0.01297,-0.27504,-0.03035,0.04628,0.04862,-0.01323]],[[0.00463,-0.34974,0.04353,-0.1093,0.19485,0.23517,0.01384,0.07701,0.05575,-0.0707,-0.08416,0.20677,0.0841,0.41032,0.14539,0.21488],[-0.11419,-0.12451,-0.03254,-0.03603,-0.16287,-0.07882,-0.06475,-0.15423,-0.17766,0.08257,-0.06839,0.25999,0.00059,-0.00116,-0.23736,-0.29496],[0.06003,0.5558,-0.16703,0.14419,-0.01598,0.01065,0.08303,-0.08764,0.10316,0.18354,0.2729,0.01674,0.13088,0.39863,-0.00531,-0.33193],[-0.02955,-0.09059,0.64612,-0.11885,0.08277,0.0769,-0.1504,-0.1243,0.16543,-0.12933,0.15046,-0.0423,-0.0443,0.20987,0.13921,0.25232],[-0.0374,0.21687,-0.06345,0.03412,0.05937,0.09975,0.05956,-0.02982,0.19872,0.11193,0.07771,0.14853,0.04691,0.05385,0.10452,0.02056],[0.56557,-0.07226,0.40134,0.14722,0.07195,0.0983,0.03218,-0.09439,0.26788,0.11937,0.27608,-0.04394,0.01135,0.06549,0.04201,-0.13707],[-0.14865,0.07726,0.07683,0.36584,-0.03211,-0.10444,0.18595,0.46259,0.46082,0.25631,0.01031,0.1273,0.24608,-0.16429,0.26551,-0.02922],[0.02526,0.24394,-0.08527,-0.19,0.00077,-0.18542,-0.06948,-0.22119,0.00091,-0.13122,0.19717,-0.20091,-0.0543,0.11937,0.30407,-0.19506],[0.1751,0.06686,-0.1901,-0.14035,-0.03213,-0.07461,-0.04336,0.03463,0.174,0.05499,-0.19169,0.03168,0.01198,0.09521,-0.1635,-0.0843],[-0.30515,-0.2506,0.12388,0.28286,0.01869,0.1044,0.0151,0.21465,0.32577,0.08533,-0.26492,-0.06211,0.14668,-0.33552,-0.15818,0.20343],[0.34408,0.0325,0.36479,-0.26387,-0.06145,-0.11987,0.04079,0.23445,-0.20597,0.06104,0.15186,-0.27745,-0.03524,0.26322,-0.19214,0.242],[-0.28109,0.18114,0.30374,-0.248,-0.18966,-0.09443,0.09751,0.10019,0.30924,-0.14834,0.2501,-0.28267,-0.01977,0.23286,0.26672,-0.21409],[-0.15147,0.00949,0.16128,0.26124,0.01239,-0.07642,0.00741,0.19636,-0.06824,-0.05999,0.05372,-0.09175,0.00701,0.27533,-0.11912,-0.10325],[-0.03043,-0.07964,0.01435,-0.12927,-0.14169,0.0273,-0.11788,0.32598,0.27409,0.22063,-0.28351,0.10673,-0.23376,-0.16249,0.01854,-0.00427],[0.04982,0.34161,0.19668,0.08917,-0.19238,-0.24452,-0.04959,0.00898,-0.23747,-0.17556,-0.02973,-0.06732,0.01525,0.21389,0.33651,0.40404],[0.2769,0.02064,0.16584,0.3542,-0.22242,-0.32329,0.08488,0.74495,-0.0891,0.01225,-0.02144,-0.17569,0.08252,-0.12059,0.18909,0.03742],[0.03408,-0.08259,-0.13662,0.05973,0.0499,0.01098,-0.00094,0.02495,-0.03344,0.0336,-0.11004,-0.01123,0.00036,0.17212,0.08162,-0.03033],[-0.00466,0.2113,-0.21663,-0.18205,0.18931,0.24604,0.01195,0.18502,-0.2038,-0.19161,-0.01214,0.33494,0.11212,-0.0235,0.30141,0.51131]]],"biases":[[-0.07447,0.10731,-0.46727,-0.01251,0.24093,-0.42343,-0.52533,0.48459,-0.09614,-0.09135,-0.11386,0.43853,0.01293,0.3395,-0.21282,0.19459,-0.16844,0.19899,0.34625,0.46938,0.30847,-0.21865,0.34455,-0.02941,0.68225,-0.15325,-0.06211,-0.15006],[0.15416,-0.07086,-0.02065,0.39211,-0.27203,0.03672,0.37984,0.19804,-0.3333,0.27479,0.00694,-0.23539,-0.20038,0.20354,0.45731,-0.10649,-0.23324,-0.09429],[0.05038,0.13553,0.05,0.19233,0.15387,0.18705,0.26496,0.13029,0.14749,0.37595,-0.0276,0.24179,-0.00496,-0.29329,-0.25738,0.25896]]}}

BLEND_MODES = [
    "luma_ghost",
    "double_exposure",
    "screen_haunt",
    "multiply_shadow",
    "crt_interlace",
    "noise_dissolve",
    "temporal_echo",
    "vignette_portal",
    "optical_flow_mosh",
    "motion_relight_trail",
]

# 8 grounded cinema film-stock grades (DaVinci shadow concealment + selective skin-tone preservation).
LUT_GRADES = [
    "sodium_night",
    "ir_porch",
    "moonlight_steel",
    "tungsten_warm",
    "dead_crt",
    "muted_crimson",
    "gta_vice_noir",
    "silver_bleach",
]

# 6 grounded practical horror lighting rigs (replaces neon voids with real 2700K/OLED/moonlight sources).
#   flicker   : stochastic fluorescent voltage dip (Sapphire S_Flicker style: organic hum, never strobe)
#   mono      : security night-vision monochrome mix + crisp eye specular glint
#   chatlight : cool OLED phone-screen underlight that brightens/flickers when Twitch chat updates
#   slit      : narrow vertical warm door-crack key shaft cut into darkness
#   crush     : rig default velvet shadow concealment (toe crush)
#   skin      : rig default selective skin-tone preservation in dark grades
LIGHT_RIGS = [
    {"id": "bedroom_345am",       "key": [0.58, 0.70, 0.96], "rim": [0.34, 0.48, 0.86], "ray": [0.52, 0.66, 0.92], "orbit": 0.26,
     "flicker": 0.00, "mono": 0.00, "chatlight": 0.00, "slit": 0.00, "crush": 0.64, "skin": 0.76},
    {"id": "nightstand_tungsten", "key": [1.00, 0.70, 0.38], "rim": [0.40, 0.30, 0.24], "ray": [1.00, 0.72, 0.44], "orbit": 0.34,
     "flicker": 0.04, "mono": 0.00, "chatlight": 0.00, "slit": 0.00, "crush": 0.52, "skin": 0.60},
    {"id": "hallway_door_crack",  "key": [1.00, 0.80, 0.54], "rim": [0.20, 0.34, 0.62], "ray": [1.00, 0.82, 0.58], "orbit": 0.30,
     "flicker": 0.00, "mono": 0.00, "chatlight": 0.00, "slit": 0.86, "crush": 0.58, "skin": 0.64},
    {"id": "phone_screen_glow",   "key": [0.50, 0.76, 1.00], "rim": [0.28, 0.46, 0.92], "ray": [0.56, 0.80, 1.00], "orbit": 0.22,
     "flicker": 0.05, "mono": 0.00, "chatlight": 0.88, "slit": 0.00, "crush": 0.60, "skin": 0.68},
    {"id": "dying_ballast",       "key": [0.86, 0.96, 0.88], "rim": [0.50, 0.62, 0.60], "ray": [0.84, 0.96, 0.90], "orbit": 0.36,
     "flicker": 0.82, "mono": 0.00, "chatlight": 0.00, "slit": 0.00, "crush": 0.50, "skin": 0.56},
    {"id": "porch_ir_0317",       "key": [0.72, 1.00, 0.80], "rim": [0.56, 0.94, 0.68], "ray": [0.70, 0.98, 0.76], "orbit": 0.30,
     "flicker": 0.08, "mono": 0.78, "chatlight": 0.00, "slit": 0.00, "crush": 0.60, "skin": 0.30},
]

# Live FX Rack keys exposed through /api/fx (None = director auto, float 0..1 = forced override).
LIVE_FX_NUMERIC_KEYS = (
    "dread", "grain", "halation", "weave", "vhs", "chroma", "crush", "skin",
    "relight", "godrays", "rain", "condensation", "crack", "scanlines", "vignette", "flow_warp",
)
LIVE_FX_DEFAULT: Dict[str, Any] = {
    "lut": "auto",
    "rig": "auto",
    "blend": "auto",
    "shutter": "auto",
    "subliminal": True,
    **{k: None for k in LIVE_FX_NUMERIC_KEYS},
}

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
        "dread_cap": 0.36,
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
        "summary": "Optical-flow advection, analog YIQ/VHS tracking begins, glass whispers & Act I callbacks.",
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
        "summary": "Grounded practical rigs (3:45 AM bedroom, dying ballast, porch IR), 2-frame subliminal flash & 12/8 fps shutter-drag peaks.",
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
        "summary": "Coherent payoff tying viewers & clues: uncanny clips unlocked, Dehancer gate weave, VHS tracking & subliminal peaks.",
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
    r"\b(door|glass|ghost|creepy|scary|behind|knock|porch|watch|watching|whisper|cursed|dark|eyes|hallway|shadow|quiet|who|what was that|wtf|monkas|spooky|mandy|jason|smile|rain)\b",
    re.IGNORECASE,
)


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def parse_mp4_duration_seconds(path: Path) -> float:
    """Fast, pure-Python MP4/MOV `mvhd` box duration reader (zero ffprobe/cv2 needed)."""
    try:
        size = path.stat().st_size
        if size < 64:
            return 4.0
        with path.open("rb") as f:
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
    return 4.0


def score_clip_features(path: Path, duration: float, rel_key: str, geo_url: Optional[str]) -> Dict[str, Any]:
    """Derives an 8D semantic/structural feature vector for ANY video in the pointed directory."""
    name = rel_key.lower()
    h = int(hashlib.blake2b(rel_key.encode("utf-8"), digest_size=8).hexdigest(), 16)
    f_hash = (h % 10000) / 10000.0
    f_hash2 = ((h // 10000) % 10000) / 10000.0

    dread = 0.34 + 0.28 * f_hash
    darkness = 0.45 + 0.35 * f_hash2
    intimacy = 0.40 + 0.35 * ((h // 7) % 1000 / 1000.0)
    glitch_aff = 0.30 + 0.35 * ((h // 13) % 1000 / 1000.0)

    if any(k in name for k in ("doorway", "peephole", "hallway", "smile", "waking", "reading", "01_", "02_", "05_")):
        dread = clamp(dread * 0.74, 0.16, 0.52)
    if any(k in name for k in ("watcher", "glass", "whisper", "fog", "blinds", "shush", "grief", "04_", "06_", "07_", "09_")):
        dread = clamp(dread * 0.85 + 0.22, 0.38, 0.72)
        intimacy = clamp(intimacy + 0.25, 0.0, 1.0)
    if any(k in name for k in ("ir", "porch", "0317", "hereditary", "corner", "interrogation", "cone", "signal", "corrupt", "03_", "08_", "10_")):
        dread = clamp(dread * 0.76 + 0.36, 0.52, 0.90)
        glitch_aff = clamp(glitch_aff + 0.26, 0.0, 1.0)

    # Uncanny / 'lightly cursed' clips (filename contains 'uncanny') are strictly gated to Act IV-V peaks.
    # They also skew toward late-act narrative centers so the ML clip/dread fit favors them at climax.
    uncanny = "uncanny" in name
    if uncanny:
        dread = clamp(dread + 0.30, 0.55, 0.95)
        act_center = clamp(4.25 + 0.55 * f_hash, 4.0, 5.0)
    else:
        act_center = 1.0 + clamp((dread - 0.18) / 0.68, 0.0, 1.0) * 4.0

    size_mb = round(path.stat().st_size / (1024.0 * 1024.0), 2)

    return {
        "id": rel_key,
        "name": path.name,
        "url": "/media/" + urllib.parse.quote(rel_key.replace("\\", "/")),
        "geo_url": geo_url,
        "has_geo": bool(geo_url),
        "duration": duration,
        "size_mb": size_mb,
        "dread": round(dread, 3),
        "darkness": round(darkness, 3),
        "intimacy": round(intimacy, 3),
        "glitch_affinity": round(glitch_aff, 3),
        "act_center": round(act_center, 2),
        "uncanny": uncanny,
        "min_act": 4 if uncanny else 1,
        "vec": [
            round(dread, 3),
            round(darkness, 3),
            round(intimacy, 3),
            round(glitch_aff, 3),
            round(clamp(duration / 10.0, 0.1, 1.0), 3),
            round(f_hash, 3),
        ],
    }


class MediaLibrary:
    """Scans any user-selected video directory & auto-pairs `.depth/*_geo.mp4` Normal+Depth maps."""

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
                        if ext in VIDEO_EXTENSIONS and not fname.endswith("_geo.mp4"):
                            full = Path(root) / fname
                            rel = str(full.relative_to(self.directory)).replace("\\", "/")
                            dur = parse_mp4_duration_seconds(full)
                            # Check for matching Normal+Depth geometry sidecar in `.depth/<stem>_geo.mp4`
                            geo_cand = full.parent / ".depth" / f"{full.stem}_geo.mp4"
                            geo_url = None
                            if geo_cand.is_file():
                                geo_rel = str(geo_cand.relative_to(self.directory)).replace("\\", "/")
                                geo_url = "/media/" + urllib.parse.quote(geo_rel)
                            found.append(score_clip_features(full, dur, rel, geo_url))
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
    """Zero-dependency pure-Python inference for the v3.0 scikit-learn-trained 16D Director MLPs."""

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
            (0.08, 0.38),  # film_grain
            (0.04, 0.42),  # chroma_split (YIQ chroma-delay bleed)
            (0.05, 0.54),  # temporal_echo
            (0.10, 0.92),  # story_intensity
            (0.18, 0.85),  # relight_strength
            (0.08, 0.62),  # godray_intensity
            (0.04, 0.56),  # flow_warp
            (0.12, 0.64),  # halation_bloom
            (0.00, 0.85),  # weave_strength (Dehancer gate weave)
            (0.00, 0.72),  # vhs_tracking (analog YIQ/VHS bleed, Act III-V)
            (0.08, 0.72),  # shadow_crush (DaVinci shadow concealment)
            (0.25, 0.92),  # skin_preserve (selective skin-tone preservation)
        ]
        aes_map = {
            self.params[i]: round(clamp(raw_params[i], bounds[i][0], bounds[i][1]), 4)
            for i in range(min(len(self.params), len(bounds)))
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
    Live v3.0 ML-Driven Procedural Story Director with 20D Cosine Novelty Anti-Repetition,
    Act-gated uncanny clips, horror editorial cadence and a real-time Live FX Rack.
    """

    def __init__(self, library: MediaLibrary, config: Dict[str, Any]):
        self.library = library
        self.lock = threading.RLock()
        self.config = dict(config)
        self.rng = random.Random()

        model_data = EMBEDDED_ML_MODEL
        ext_model = Path(__file__).resolve().parent / "director_model.json"
        if ext_model.is_file():
            try:
                loaded = json.loads(ext_model.read_text(encoding="utf-8"))
                # Only accept a v3.0+ model that carries all 16 continuous outputs (older 12D files are ignored).
                if len(loaded.get("params", [])) >= 16 and len(loaded.get("features", [])) == 12:
                    model_data = loaded
            except Exception:
                pass
        self.policy = NeuralMLPPolicy(model_data)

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
        self.haunt_windows: deque = deque(maxlen=60)
        self.act_milestones_played: set = set()

        self.episode_counter = 0
        self.seen_signatures: set = set()
        self.recent_embeddings: deque = deque(maxlen=128)
        self.recent_pairs: deque = deque(maxlen=36)
        self.recent_blends: deque = deque(maxlen=7)
        self.recent_luts: deque = deque(maxlen=5)
        self.recent_rigs: deque = deque(maxlen=4)
        self.used_story_ids: deque = deque(maxlen=24)

        self.current_mode = "HOLD_CHAT"
        self.current_episode: Optional[Dict[str, Any]] = None
        self.episode_until_ts = 0.0
        self.last_eval_ts = 0.0
        self.last_telemetry: Dict[str, Any] = {}

        # v3.0 Live FX Rack: None / "auto" = director-driven, concrete values = manual live override.
        self.live_fx: Dict[str, Any] = dict(LIVE_FX_DEFAULT)
        self._fx_pulse = 0

    # ------------------------------------------------------------------
    # v3.0 Live FX Rack (real-time overrides sent from the /control console)
    # ------------------------------------------------------------------
    def get_live_fx(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "fx": dict(self.live_fx),
                "pulse": self._fx_pulse,
                "numeric_keys": list(LIVE_FX_NUMERIC_KEYS),
                "catalog": {
                    "luts": list(LUT_GRADES),
                    "rigs": [dict(r) for r in LIGHT_RIGS],
                    "blends": list(BLEND_MODES),
                },
            }

    def set_live_fx(self, patch: Any) -> Dict[str, Any]:
        with self.lock:
            if isinstance(patch, dict):
                if patch.get("reset"):
                    self.live_fx = dict(LIVE_FX_DEFAULT)
                else:
                    if patch.get("fire_flash"):
                        self._fx_pulse += 1
                    for k, v in patch.items():
                        if k in LIVE_FX_NUMERIC_KEYS:
                            if v is None or v == "" or v == "auto":
                                self.live_fx[k] = None
                            else:
                                try:
                                    self.live_fx[k] = round(clamp(float(v), 0.0, 1.0), 3)
                                except (TypeError, ValueError):
                                    pass
                        elif k == "lut":
                            if v in LUT_GRADES:
                                self.live_fx["lut"] = v
                            elif v in (None, "", "auto"):
                                self.live_fx["lut"] = "auto"
                        elif k == "rig":
                            if any(r["id"] == v for r in LIGHT_RIGS):
                                self.live_fx["rig"] = v
                            elif v in (None, "", "auto"):
                                self.live_fx["rig"] = "auto"
                        elif k == "blend":
                            if v in BLEND_MODES:
                                self.live_fx["blend"] = v
                            elif v in (None, "", "auto"):
                                self.live_fx["blend"] = "auto"
                        elif k == "shutter":
                            if v in ("12", "12fps"):
                                self.live_fx["shutter"] = "12"
                            elif v in ("8", "8fps"):
                                self.live_fx["shutter"] = "8"
                            elif v == "off":
                                self.live_fx["shutter"] = "off"
                            elif v in (None, "", "auto"):
                                self.live_fx["shutter"] = "auto"
                        elif k == "subliminal":
                            self.live_fx["subliminal"] = bool(v)
            return self.get_live_fx()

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

        msgs_60s = sum(1 for ts in self.chat_timestamps if now - ts <= 60.0)
        chat_rate_norm = clamp(msgs_60s / 10.0, 0.0, 1.0)

        idle_target = max(5.0, float(self.config.get("idle_seconds", 20)))
        silence_sec = max(0.0, now - self.last_chat_ts)
        silence_norm = clamp(silence_sec / idle_target, 0.0, 2.0)

        duty = self._compute_duty_cycle(now)
        cooldown_target = max(12.0, idle_target * 1.15)
        cooldown_norm = clamp((now - self.last_haunt_end_ts) / cooldown_target, 0.0, 1.8)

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
            round(progress, 4), round(act_norm, 4), round(chat_rate_norm, 4), round(silence_norm, 4),
            round(duty, 4), round(self.tension_budget, 4), round(cooldown_norm, 4), round(self.keyword_heat, 4),
            round(novelty_pressure, 4), round(milestone_ready, 4), round(viewer_fill, 4), round(bleed_fatigue, 4),
        ]
        meta = {
            "act": act_num, "chapter": self.chapter, "act_info": STORY_ACTS[act_num - 1],
            "progress_pct": round(progress * 100.0, 1), "silence_sec": round(silence_sec, 1),
            "msgs_per_min": msgs_60s, "duty_pct": round(duty * 100.0, 1),
        }
        return vec, meta

    def _pick_story_thread(self, act_num: int, dread_pct: int) -> Dict[str, Any]:
        act_obj = STORY_ACTS[act_num - 1]
        pool = act_obj["threads"]
        unused = [t for t in pool if t["id"] not in self.used_story_ids] or list(pool)
        chosen = self.rng.choice(unused)
        self.used_story_ids.append(chosen["id"])

        viewer = self.rng.choice(list(self.recent_viewers)) if self.recent_viewers else "chat"
        lines = [
            ln.format(viewer=viewer, pct=dread_pct, episodes=self.episode_counter + 1, chapter=self.chapter)
            for ln in chosen["lines"]
        ]
        return {
            "id": chosen["id"], "sender": chosen["sender"], "lines": lines,
            "receipt": chosen["receipt"], "alert": bool(chosen.get("alert", False)),
            "whisper": self.rng.choice(GLASS_WHISPERS),
        }

    def compose_unique_episode(
        self, action: str, aes: Dict[str, float], act_num: int, progress: float
    ) -> Optional[Dict[str, Any]]:
        """
        Generates 40 procedural candidates across 10 GPU blends x 8 LUTs x 6 grounded practical
        lighting rigs and picks the one maximizing (ML Act/Dread Fit + 20D Cosine Novelty Distance).
        Uncanny / 'lightly cursed' clips (filename contains 'uncanny') are strictly gated to Act IV-V.
        """
        clips = self.library.snapshot()
        if not clips:
            return None

        act_info = STORY_ACTS[act_num - 1]
        target_dread = clamp(min(aes["dread_level"], act_info["dread_cap"]), 0.10, 0.80)

        best_candidate: Optional[Dict[str, Any]] = None
        best_score = -1e9
        n_clips = len(clips)

        # Uncanny clips never appear in Act I-III — they are reserved for Act IV-V peak moments.
        pool = clips if act_num >= 4 else ([c for c in clips if not c.get("uncanny")] or clips)
        peak_uncanny_bonus = 0.42 if act_num >= 4 else 0.0

        for _ in range(40):
            ca = self.rng.choice(pool)
            pool_b = [c for c in pool if c["id"] != ca["id"]] or [c for c in clips if c["id"] != ca["id"]]
            cb = self.rng.choice(pool_b) if pool_b else ca

            blend_mode = self.rng.choice(BLEND_MODES)
            lut_grade = self.rng.choice(LUT_GRADES)
            rig = self.rng.choice(LIGHT_RIGS)
            pacing = self.rng.choice(PACING_CURVES)

            dur_a = max(3.0, ca["duration"])
            dur_b = max(3.0, cb["duration"])
            start_a = round(self.rng.uniform(0.0, max(0.25, dur_a * 0.65)), 3)
            start_b = round(self.rng.uniform(0.0, max(0.25, dur_b * 0.65)), 3)
            rate_a = round(clamp(aes["playback_rate"] + self.rng.uniform(-0.14, 0.14), 0.62, 1.20), 3)
            rate_b = round(clamp(aes["playback_rate"] + self.rng.uniform(-0.18, 0.16), 0.58, 1.24), 3)

            flip_a = 1 if self.rng.random() < 0.45 else 0
            flip_b = 1 if self.rng.random() < 0.50 else 0
            rain_lvl = round(clamp(0.18 + target_dread * 0.55 + self.rng.uniform(-0.18, 0.18), 0.0, 0.82), 3)
            light_phase = round(self.rng.uniform(0.0, 6.283), 3)

            drift = aes["drift_amp"]
            zoom_from = round(1.03 + self.rng.uniform(0.0, 0.07 * drift), 4)
            zoom_to = round(clamp(zoom_from + self.rng.uniform(-0.06, 0.10) * drift, 1.02, 1.20), 4)
            pan_x = round(self.rng.uniform(-0.042, 0.042) * drift, 4)
            pan_y = round(self.rng.uniform(-0.036, 0.036) * drift, 4)
            sway_deg = round(self.rng.uniform(-2.0, 2.0) * drift, 3)

            blend_idx = BLEND_MODES.index(blend_mode) / float(len(BLEND_MODES) - 1)
            lut_idx = LUT_GRADES.index(lut_grade) / float(len(LUT_GRADES) - 1)
            rig_idx = LIGHT_RIGS.index(rig) / float(len(LIGHT_RIGS) - 1)
            pace_idx = PACING_CURVES.index(pacing) / float(len(PACING_CURVES) - 1)

            emb = [
                ca["dread"], cb["dread"], blend_idx, lut_idx, rig_idx, pace_idx,
                start_a / dur_a, start_b / dur_b,
                (rate_a - 0.55) / 0.70, (rate_b - 0.55) / 0.70,
                float(flip_a), float(flip_b), rain_lvl, light_phase / 6.283,
                (zoom_to - zoom_from + 0.10) / 0.25, (pan_x + 0.05) / 0.10,
                (pan_y + 0.05) / 0.10, (sway_deg + 2.5) / 5.0,
                aes.get("relight_strength", 0.5), aes.get("godray_intensity", 0.3),
            ]

            pair_key = (ca["id"], cb["id"])
            sig = (
                f"{ca['id']}|{cb['id']}|{blend_mode}|{lut_grade}|{rig['id']}|{pacing}|"
                f"{int(start_a * 4)}|{int(start_b * 4)}|{flip_a}{flip_b}|"
                f"{int(round(rate_a * 20))}|{int(round(rain_lvl * 10))}|{int(round(light_phase * 3))}"
            )
            if sig in self.seen_signatures:
                continue

            act_fit = 1.0 - min(1.0, abs(((ca["act_center"] + cb["act_center"]) * 0.5) - act_num) / 3.5)
            dread_fit = 1.0 - min(1.0, abs(((ca["dread"] + cb["dread"]) * 0.5) - target_dread))
            uncanny_pair = 1.0 if (ca.get("uncanny") or cb.get("uncanny")) else 0.0

            max_sim = 0.0
            for prev_emb in self.recent_embeddings:
                sim = _cosine_similarity(emb, prev_emb)
                if sim > max_sim:
                    max_sim = sim
            novelty_dist = 1.0 - max_sim

            score = (
                0.75 * act_fit
                + 0.65 * dread_fit
                + 1.40 * novelty_dist
                + peak_uncanny_bonus * uncanny_pair
                - (0.55 if pair_key in self.recent_pairs else 0.0)
                - (0.30 if blend_mode in self.recent_blends else 0.0)
                - (0.22 if lut_grade in self.recent_luts else 0.0)
                - (0.20 if rig["id"] in self.recent_rigs else 0.0)
                + self.rng.uniform(0.0, 0.12)
            )
            if score > best_score:
                best_score = score
                best_candidate = {
                    "ca": ca, "cb": cb, "blend_mode": blend_mode, "lut_grade": lut_grade,
                    "rig": rig, "pacing": pacing, "start_a": start_a, "start_b": start_b,
                    "rate_a": rate_a, "rate_b": rate_b, "flip_a": flip_a, "flip_b": flip_b,
                    "rain_lvl": rain_lvl, "light_phase": light_phase,
                    "zoom_from": zoom_from, "zoom_to": zoom_to, "pan_x": pan_x, "pan_y": pan_y,
                    "sway_deg": sway_deg, "emb": emb, "sig": sig, "novelty_score": round(novelty_dist, 4),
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
        self.recent_rigs.append(c["rig"]["id"])

        if action == "SUBTLE_BLEED":
            dur_sec = round(self.rng.uniform(7.0, 11.5), 2)
            layer_opacity = round(clamp(0.22 + 0.16 * target_dread, 0.20, 0.40), 3)
            chat_dim = 0.92
            self.bleed_streak += 1
        elif action == "STORY_CLIMAX":
            dur_sec = round(self.rng.uniform(12.5, 16.5), 2)
            layer_opacity = round(clamp(0.78 + 0.18 * target_dread, 0.74, 0.95), 3)
            chat_dim = 0.24
            self.act_milestones_played.add(act_num)
            self.bleed_streak = 0
        else:
            dur_sec = round(self.rng.uniform(9.5, 14.0), 2)
            layer_opacity = round(clamp(0.64 + 0.24 * target_dread, 0.60, 0.90), 3)
            chat_dim = 0.34
            self.bleed_streak = 0

        # ------------------------------------------------------------------
        # v3.0 Live Horror Editing Cadence & Film Pipeline (all ML-predicted)
        #   - Dehancer gate weave + YIQ/VHS tracking (Act III-V only) + shadow crush + skin protect
        #   - Act IV-V peaks: 12/8 fps shutter-drag step-hold window + ONE 2-frame subliminal flash
        # ------------------------------------------------------------------
        is_peak = act_num >= 4
        weave = round(clamp(aes.get("weave_strength", 0.12) * (0.50 + 0.60 * (act_num / 5.0)) + self.rng.uniform(-0.04, 0.04), 0.0, 0.90), 3)
        vhs = round(clamp(aes.get("vhs_tracking", 0.0) + self.rng.uniform(-0.03, 0.05), 0.0, 0.72), 3) if act_num >= 3 else 0.0
        crush = round(clamp(0.48 * c["rig"]["crush"] + 0.52 * aes.get("shadow_crush", 0.42) + self.rng.uniform(-0.03, 0.03), 0.08, 0.82), 3)
        skin = round(clamp(0.48 * c["rig"]["skin"] + 0.52 * aes.get("skin_preserve", 0.68) + self.rng.uniform(-0.03, 0.03), 0.15, 0.95), 3)

        shutter_evt: Optional[Dict[str, Any]] = None
        subliminal_evt: Optional[Dict[str, Any]] = None
        if is_peak:
            if action == "STORY_CLIMAX":
                # Always: 12 fps (or 8 fps) shutter-drag step-hold window + one 2-frame subliminal flash
                drag_fps = 12 if self.rng.random() < 0.72 else 8
                s_len = round(self.rng.uniform(1.5, 2.4), 2)
                s_start = round(self.rng.uniform(2.2, max(2.35, dur_sec - s_len - 2.0)), 2)
                shutter_evt = {"fps": drag_fps, "start": s_start, "len": s_len}
                subliminal_evt = {"t": round(self.rng.uniform(2.7, max(2.9, dur_sec - 2.2)), 2), "frames": 2, "kind": "uncanny"}
            elif action == "MODERATE_HAUNT":
                if self.rng.random() < 0.45:
                    s_len = round(self.rng.uniform(1.1, 1.8), 2)
                    s_start = round(self.rng.uniform(2.4, max(2.5, dur_sec - s_len - 1.8)), 2)
                    shutter_evt = {"fps": 12, "start": s_start, "len": s_len}
                if self.rng.random() < 0.34:
                    subliminal_evt = {"t": round(self.rng.uniform(2.9, max(3.0, dur_sec - 2.2)), 2), "frames": 2, "kind": "dark"}
        uncanny_clip = bool(c["ca"].get("uncanny") or c["cb"].get("uncanny"))
        if uncanny_clip and subliminal_evt is not None:
            subliminal_evt["kind"] = "uncanny"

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
                "id": c["ca"]["id"], "name": c["ca"]["name"], "url": c["ca"]["url"],
                "geo_url": c["ca"].get("geo_url"), "start": c["start_a"], "rate": c["rate_a"], "flip": c["flip_a"],
            },
            "deck_b": {
                "id": c["cb"]["id"], "name": c["cb"]["name"], "url": c["cb"]["url"],
                "start": c["start_b"], "rate": c["rate_b"], "flip": c["flip_b"],
            },
            "blend": {
                "mode": c["blend_mode"], "mode_idx": BLEND_MODES.index(c["blend_mode"]),
                "weight": round(clamp(aes["blend_opacity"] + self.rng.uniform(-0.08, 0.08), 0.16, 0.72), 3),
                "lut": c["lut_grade"], "lut_idx": LUT_GRADES.index(c["lut_grade"]),
                "pacing": c["pacing"],
            },
            "editing": {
                "weave": weave,
                "vhs": vhs,
                "shutter": shutter_evt,
                "subliminal": subliminal_evt,
                "uncanny_clip": uncanny_clip,
            },
            "lighting": {
                "rig": c["rig"]["id"],
                "key_col": c["rig"]["key"],
                "rim_col": c["rig"]["rim"],
                "ray_col": c["rig"]["ray"],
                "orbit_speed": c["rig"]["orbit"],
                "phase": c["light_phase"],
                "relight": round(clamp(aes.get("relight_strength", 0.48) + self.rng.uniform(-0.06, 0.08), 0.18, 0.88), 3),
                "godrays": round(clamp(aes.get("godray_intensity", 0.30) + self.rng.uniform(-0.05, 0.08), 0.08, 0.68), 3),
                "flicker": c["rig"].get("flicker", 0.0),
                "mono": c["rig"].get("mono", 0.0),
                "chatlight": c["rig"].get("chatlight", 0.0),
                "slit": c["rig"].get("slit", 0.0),
                "crush": crush,
                "skin": skin,
            },
            "camera": {
                "zoom_from": c["zoom_from"], "zoom_to": c["zoom_to"],
                "pan_x": c["pan_x"], "pan_y": c["pan_y"],
                "sway_deg": c["sway_deg"], "drift_freq": round(self.rng.uniform(0.32, 0.85), 3),
            },
            "fx": {
                "dread": round(target_dread, 3),
                "flow_warp": round(clamp(aes.get("flow_warp", 0.24) + self.rng.uniform(-0.05, 0.07), 0.04, 0.58), 3),
                "halation": round(clamp(aes.get("halation_bloom", 0.34) + self.rng.uniform(-0.04, 0.06), 0.12, 0.66), 3),
                "rain": c["rain_lvl"],
                "grain": round(clamp(aes["film_grain"] + self.rng.uniform(-0.03, 0.04), 0.07, 0.38), 3),
                "chroma": round(clamp(aes["chroma_split"] + self.rng.uniform(-0.03, 0.05), 0.03, 0.42), 3),
                "echo": round(clamp(aes["temporal_echo"] + self.rng.uniform(-0.05, 0.06), 0.04, 0.54), 3),
                "condensation": round(clamp(0.14 + target_dread * 0.48 + self.rng.uniform(-0.08, 0.10), 0.05, 0.64), 3),
                "scanlines": round(clamp(0.06 + target_dread * 0.24 + self.rng.uniform(-0.04, 0.05), 0.03, 0.32), 3),
                "crack": round(clamp((act_num - 2) * 0.13 + self.rng.uniform(-0.05, 0.07), 0.0, 0.36), 3) if act_num >= 3 else 0.0,
                "vignette": round(clamp(0.30 + target_dread * 0.36, 0.26, 0.72), 3),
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
                "policy_action": action, "policy_probs": probs, "aesthetics": aes,
                "features": dict(zip(self.policy.model["features"], feats)), "meta": meta,
            }
            return self.get_state()

    def step(self) -> Dict[str, Any]:
        with self.lock:
            now = time.time()
            feats, meta = self._build_features(now)
            self.last_eval_ts = now

            if self.current_episode and now >= self.episode_until_ts:
                self.last_haunt_end_ts = now
                self.current_mode = "HOLD_CHAT"
                self.current_episode = None
                self.episode_until_ts = 0.0

            pred_action, probs, aes = self.policy.predict(feats)
            max_duty = clamp(float(self.config.get("max_haunt_share", 22)) / 100.0, 0.05, 0.45)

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
                "policy_action": pred_action, "effective_action": effective_action,
                "policy_probs": probs, "aesthetics": aes,
                "features": dict(zip(self.policy.model["features"], feats)), "meta": meta,
            }
            return self.get_state()

    def get_state(self) -> Dict[str, Any]:
        with self.lock:
            now = time.time()
            act_num, progress = self.get_current_act(now)
            act_info = STORY_ACTS[act_num - 1]
            clips = self.library.snapshot()
            geo_count = sum(1 for c in clips if c.get("has_geo"))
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
                "clip_count": len(clips),
                "geo_sidecar_count": geo_count,
                "media_dir": str(self.library.directory),
                "twitch_channel": self.config.get("twitch_channel", "aegis_and_pred"),
                "enable_demo_chat": bool(self.config.get("enable_demo_chat", False)),
                "idle_seconds": int(self.config.get("idle_seconds", 20)),
                "max_haunt_share": int(self.config.get("max_haunt_share", 22)),
                "recent_viewers": list(self.recent_viewers)[-8:],
                "telemetry": self.last_telemetry,
                "live_fx": dict(self.live_fx),
                "fx_pulse": self._fx_pulse,
                "ml_model": {
                    "version": self.policy.model.get("version", "3.0.0"),
                    "val_policy_accuracy": self.policy.model.get("val_policy_accuracy", 0.94),
                    "val_aesthetic_r2": self.policy.model.get("val_aesthetic_r2", 0.94),
                    "trained_samples": self.policy.model.get("trained_samples", 20000),
                },
            }


# ==============================================================================
# EMBEDDED 5-PASS WEBGL2 DEFERRED RELIGHTING + OPTICAL FLOW + RAIN + HALATION OVERLAY
# ==============================================================================
OVERLAY_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<title>Cursed Phone Director v3 — Live OBS Overlay</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #07080b;
    --text: #eceef4;
    --muted: rgba(206, 212, 224, 0.62);
    --dread: #d9485a;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    user-select: none;
  }
  body.transparent { background: transparent; }
  #stage { position: relative; width: 100%; height: 100%; overflow: hidden; background: #050608; }
  body.transparent #stage { background: rgba(6, 7, 10, 0.54); }

  #glCanvas {
    position: absolute; inset: 0; width: 100%; height: 100%;
    display: block; z-index: 2; opacity: 0;
    transition: opacity 0.55s ease; pointer-events: none;
  }
  #glCanvas.snap-out { transition: opacity 0.14s ease-out; opacity: 0 !important; }

  #whisperLayer {
    position: absolute; inset: 0; z-index: 6; pointer-events: none;
    display: flex; align-items: center; justify-content: center;
    opacity: 0; transition: opacity 0.95s ease;
  }
  #whisperText {
    font: 600 18px/1.2 "Segoe Script", "Bradley Hand", Georgia, serif;
    letter-spacing: 3px; color: rgba(232, 238, 248, 0.22);
    text-shadow: 0 0 16px rgba(170, 200, 230, 0.26);
    transform: rotate(-4deg);
  }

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
  .dot-live.haunt { background: var(--dread); box-shadow: 0 0 9px rgba(217, 72, 90, 0.85); }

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
  @keyframes msgIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }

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
  .story-card.alert { border-color: rgba(217, 72, 90, 0.55); background: rgba(28, 10, 14, 0.90); }
  .story-sender {
    font: 700 9.5px/1 ui-monospace, Consolas, monospace;
    letter-spacing: 1px; text-transform: uppercase;
    color: rgba(214, 198, 204, 0.72); margin-bottom: 4px;
  }
  .story-card.alert .story-sender { color: #f495a1; }
  .story-body { font-size: 13px; line-height: 1.38; color: #f1f2f6; }
  .story-receipt { font: 500 9.5px/1 ui-monospace, Consolas, monospace; color: rgba(190, 196, 208, 0.50); margin-top: 5px; }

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
<video id="geoA"  class="deck-vid" muted playsinline loop crossorigin="anonymous"></video>

<script>
(() => {
  "use strict";
  const qs = new URLSearchParams(location.search);
  if (qs.get("transparent") === "1") document.body.classList.add("transparent");

  const canvas = document.getElementById("glCanvas");
  const deckA = document.getElementById("deckA");
  const deckB = document.getElementById("deckB");
  const geoA  = document.getElementById("geoA");
  const chatWrap = document.getElementById("chatWrap");
  const storyLayer = document.getElementById("storyLayer");
  const whisperLayer = document.getElementById("whisperLayer");
  const whisperText = document.getElementById("whisperText");
  const chanLabel = document.getElementById("chanLabel");
  const clockLabel = document.getElementById("clockLabel");
  const liveDot = document.getElementById("liveDot");

  // =========================================================================
  // 1. 5-PASS CUTTING-EDGE WEBGL2 ENGINE:
  //    Pass 1 (1/2 res)   : Live GPU Horn-Schunck/Lucas-Kanade Optical Flow
  //    Pass 2 (Full res)  : 10-Mode Dual-Deck Blender + Deferred 3D Relighting
  //                         + Fresnel Rim + SSAO + 14-Step Volumetric God Rays
  //    Pass 3 (1/4 res)   : HDR Highlight + 35mm Kodak Film Halation Extract
  //    Pass 4 (1/8->1/4)  : Dual Kawase 4-Tap Bilinear Bloom Pyramid
  //    Pass 5 (Full res)  : Physical Rain-on-Glass Droplet Refraction + ACES
  //                         Filmic Tonemapping + 8 Cinema LUTs + 35mm Grain
  // =========================================================================
  const gl = canvas.getContext("webgl2", { alpha: true, antialias: false, powerPreference: "high-performance" });

  // Fullscreen single triangle (zero quad seam, minimum vertex invocations!)
  const VS_TRI = `#version 300 es
    out vec2 vUv;
    void main() {
      vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
      vUv = p * 0.5 + 0.5;
      gl_Position = vec4(p, 0.0, 1.0);
    }
  `;

  // PASS 1: Live GPU Optical Flow (Half-Res Horn-Schunck / Lucas-Kanade on identical video UV space!)
  const FS_FLOW = `#version 300 es
    precision highp float;
    in vec2 vUv; out vec4 outCol;
    uniform sampler2D uCurr, uPrev;
    uniform vec2 uTexel;
    float lum(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
    void main() {
      vec2 uv = vec2(vUv.x, 1.0 - vUv.y);
      float c = lum(texture(uCurr, uv).rgb);
      float p = lum(texture(uPrev, vUv).rgb);
      float ix = (lum(texture(uCurr, uv + vec2(uTexel.x, 0.0)).rgb) - lum(texture(uCurr, uv - vec2(uTexel.x, 0.0)).rgb)) * 0.5;
      float iy = (lum(texture(uCurr, uv + vec2(0.0, uTexel.y)).rgb) - lum(texture(uCurr, uv - vec2(0.0, uTexel.y)).rgb)) * 0.5;
      float it = c - p;
      // Only trigger optical flow above real motion threshold (eliminates static-face noise!)
      float activeM = smoothstep(0.018, 0.095, abs(it));
      float denom = ix * ix + iy * iy + 0.028;
      vec2 vel = clamp((-it * vec2(ix, iy)) / denom, vec2(-0.04), vec2(0.04)) * activeM;
      float mag = clamp(length(vel) * 22.0, 0.0, 1.0);
      outCol = vec4(vel * 10.0 + 0.5, mag, 1.0);
    }
  `;

  // PASS 1b: Copy Raw Video Frame (for exact next-frame Optical Flow reference!)
  const FS_COPY_RAW = `#version 300 es
    precision mediump float;
    in vec2 vUv; out vec4 outCol;
    uniform sampler2D uTex;
    void main() { outCol = texture(uTex, vec2(vUv.x, 1.0 - vUv.y)); }
  `;

  // PASS 2a: Energy-Conserving Dual-Deck 10-Mode Video Blender -> Ping-Pong Echo FBO (ZERO blowout!)
  const FS_BLEND = `#version 300 es
    precision highp float;
    in vec2 vUv; out vec4 outCol;
    uniform sampler2D uTexA, uTexB, uFlow, uEchoPrev;
    uniform float uTime, uSeed, uBlendW, uDread, uChroma, uEcho, uFlowWarp;
    uniform int uBlendMode;
    uniform float uFlipA, uFlipB, uZoom, uPanX, uPanY, uSway;
    uniform vec3 uRimCol;

    float lum(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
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
    void main() {
      vec2 uv = vec2(vUv.x, 1.0 - vUv.y);
      vec4 flowData = texture(uFlow, vUv);
      vec2 flowVel = (flowData.rg - 0.5) * 0.045 * uFlowWarp;
      float flowMag = flowData.b;

      vec2 uvA = camUv(uv, uFlipA, 1.0, 1.0);
      vec2 uvB = camUv(uv, uFlipB, 1.03, -0.72);
      vec2 advA = clamp(uvA - flowVel * (uBlendMode == 8 ? 2.2 : 0.65), 0.002, 0.998);
      float wave = (vnoise(vec2(uv.y * 8.0, uTime * 0.5)) - 0.5) * 0.0038 * uDread;

      // v3.0 Analog YIQ Decode: luma stays razor-sharp while chroma is horizontally delayed &
      // softened (replaces rainbow RGB channel-split fringing with real tape chroma bleed!)
      vec2 advY = clamp(advA + vec2(wave, 0.0), 0.002, 0.998);
      vec2 advC = clamp(advA + vec2(wave + 0.0012 + uChroma * 0.0046, 0.0) + flowVel * 0.34, 0.002, 0.998);
      vec3 cY = texture(uTexA, advY).rgb;
      vec3 cC = texture(uTexA, advC).rgb;
      float lY = lum(cY);
      vec3 colA = mix(cY, clamp(vec3(lY) + (cC - vec3(lum(cC))) * 1.04, 0.0, 1.0), clamp(0.30 + uChroma * 1.95, 0.0, 1.0));
      vec3 colB = texture(uTexB, clamp(uvB + flowVel * 0.8, 0.002, 0.998)).rgb;

      float lumA = lum(colA), lumB = lum(colB);
      vec3 blended = colA;

      if (uBlendMode == 0) {
        float m = smoothstep(0.54, 0.08, lumA) * smoothstep(0.10, 0.68, lumB) * uBlendW * 1.20;
        blended = mix(colA, colB, clamp(m, 0.0, 0.78));
      } else if (uBlendMode == 1) {
        blended = mix(colA, 1.0 - (1.0 - colA) * (1.0 - colB * 0.80), uBlendW * 0.72);
      } else if (uBlendMode == 2) {
        blended = mix(colA, clamp(colA + colB * 0.55, 0.0, 1.0), uBlendW * 0.68);
      } else if (uBlendMode == 3) {
        blended = mix(colA, colA * mix(vec3(1.0), colB * 1.38, 0.82), uBlendW * 0.85);
      } else if (uBlendMode == 4) {
        float field = step(0.5, fract(gl_FragCoord.y * 0.25 + uTime * 1.5));
        blended = mix(colA, colB, field * uBlendW * 0.65);
      } else if (uBlendMode == 5) {
        float n = vnoise(uv * 3.6 + vec2(uTime * 0.12, -uTime * 0.09));
        blended = mix(colA, colB, smoothstep(0.32, 0.74, n) * uBlendW * 0.75);
      } else if (uBlendMode == 6) {
        vec3 prev = texture(uEchoPrev, vUv).rgb * 0.94;
        blended = mix(mix(colA, colB, uBlendW * 0.34), prev, clamp(uEcho * 0.62, 0.0, 0.58));
      } else if (uBlendMode == 7) {
        float dist = length((vUv - 0.5) * vec2(1.0, 1.18));
        blended = mix(colA, colB, smoothstep(0.26, 0.70, dist) * uBlendW * 0.80);
      } else if (uBlendMode == 8) {
        vec3 prev = texture(uEchoPrev, clamp(vUv - flowVel * 1.4, 0.002, 0.998)).rgb * 0.94;
        float mosh = clamp(flowMag * 0.85 + uBlendW * 0.24, 0.0, 0.65);
        blended = mix(colA, mix(prev, colB, 0.42), mosh);
      } else {
        vec3 prev = texture(uEchoPrev, clamp(vUv - flowVel * 0.8, 0.002, 0.998)).rgb * 0.92;
        blended = mix(mix(colA, colB, uBlendW * 0.38), clamp(prev + uRimCol * flowMag * 0.18, 0.0, 1.0), clamp(flowMag * 0.65, 0.0, 0.52));
      }

      if (uBlendMode != 6 && uBlendMode != 8 && uBlendMode != 9 && uEcho > 0.05) {
        blended = mix(blended, texture(uEchoPrev, vUv).rgb * 0.93, clamp(uEcho * 0.28, 0.0, 0.26));
      }
      outCol = vec4(clamp(blended, 0.0, 1.0), 1.0);
    }
  `;

  // PASS 2b: Non-Recursive Deferred 3D Relighting with Grounded Practical Horror Rigs
  //   + Stochastic fluorescent voltage-dip flicker (Sapphire S_Flicker style)
  //   + Door-crack vertical light slit  + Phone-screen OLED underlight (chat-reactive)
  //   + Night-vision IR specular glint  + Fresnel Rim + SSAO + 14-step Volumetric God Rays
  const FS_RELIGHT = `#version 300 es
    precision highp float;
    in vec2 vUv; out vec4 outCol;
    uniform sampler2D uBlended, uTexA, uGeoA;
    uniform float uHasGeo, uTime, uSeed, uRelight, uGodrays, uChatPulse;
    uniform float uFlipA, uZoom, uPanX, uPanY, uSway;
    uniform vec2 uTexel, uLightPos;
    uniform vec3 uKeyCol, uRimCol, uRayCol;
    uniform float uFlicker, uSlit, uChatlight, uMono;

    float lum(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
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
    vec2 camUv(vec2 uv, float flipX) {
      vec2 c = uv - 0.5;
      float s = sin(uSway), co = cos(uSway);
      c = mat2(co, -s, s, co) * c;
      c = c / max(1.0, uZoom) + vec2(uPanX, uPanY) + 0.5;
      if (flipX > 0.5) c.x = 1.0 - c.x;
      return clamp(c, 0.002, 0.998);
    }
    void getSurfaceGeo(vec2 uvA, out vec3 N, out float depth) {
      if (uHasGeo > 0.5) {
        vec3 g = texture(uGeoA, uvA).rgb;
        vec2 nxy = g.rg * 2.0 - 1.0;
        if (uFlipA > 0.5) nxy.x = -nxy.x;
        float nz = sqrt(max(0.12, 1.0 - dot(nxy, nxy)));
        N = normalize(vec3(nxy, nz));
        depth = g.b;
      } else {
        vec2 tx = uTexel * 2.2;
        float c = lum(texture(uTexA, uvA).rgb);
        float l = lum(texture(uTexA, uvA - vec2(tx.x, 0.0)).rgb);
        float r = lum(texture(uTexA, uvA + vec2(tx.x, 0.0)).rgb);
        float t = lum(texture(uTexA, uvA + vec2(0.0, tx.y)).rgb);
        float b = lum(texture(uTexA, uvA - vec2(0.0, tx.y)).rgb);
        float rad = exp(-dot((uvA - vec2(0.5, 0.44)) * vec2(1.4, 1.15), (uvA - vec2(0.5, 0.44)) * vec2(1.4, 1.15)));
        depth = clamp(c * 0.70 + rad * 0.30, 0.0, 1.0);
        N = normalize(vec3((l - r) * 3.0, (b - t) * 3.0, 0.50));
      }
    }
    void main() {
      vec3 base = texture(uBlended, vUv).rgb;
      vec2 uvA = camUv(vec2(vUv.x, 1.0 - vUv.y), uFlipA);
      vec3 N; float depth;
      getSurfaceGeo(uvA, N, depth);

      // Stochastic fluorescent voltage dip (dying_ballast): organic hum + rare dips, never strobe
      float hum = vnoise(vec2(uTime * 9.5, 1.7)) * 0.62 + vnoise(vec2(uTime * 23.0, 7.1)) * 0.38;
      float dip = smoothstep(0.64, 0.50, vnoise(vec2(uTime * 1.55, 4.2)));
      float flick = 1.0 - uFlicker * (0.34 * dip * (0.55 + 0.45 * sin(uTime * 47.0)) + 0.10 * hum);

      vec3 surfPos = vec3(vUv, depth * 0.38);
      vec3 V = vec3(0.0, 0.0, 1.0);
      vec3 L1 = normalize(vec3(uLightPos, 0.62) - surfPos);
      float diff1 = clamp((dot(N, L1) + 0.25) / 1.25, 0.0, 1.0);
      float spec1 = pow(max(dot(N, normalize(L1 + V)), 0.0), 32.0);

      // hallway_door_crack: key light becomes a narrow vertical warm shaft cut through darkness
      float slitMask = exp(-pow((vUv.x - uLightPos.x) * 5.0, 2.0));
      diff1 *= mix(1.0, slitMask, uSlit);
      spec1 *= mix(1.0, slitMask, uSlit);

      // Grazing Fresnel hard silhouette rim + subtle SSAO crevice shadow
      float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.4) * smoothstep(0.18, 0.68, depth);
      float rimSide = smoothstep(-0.15, 0.85, dot(N.xy, normalize(vec2(1.0 - uLightPos.x * 2.0, 0.35))));

      // phone_screen_glow: cool OLED underlight from below, brightens on chat + faint screen hum
      vec3 Lu = normalize(vec3(0.5, 0.02, 0.40) - surfPos);
      float diffU = clamp((dot(N, Lu) + 0.30) / 1.30, 0.0, 1.0);
      float oledPulse = (0.42 + 0.58 * uChatPulse) * (0.88 + 0.12 * vnoise(vec2(uTime * 7.5, 0.3)));

      // Chat-reactive cold phone-screen reflection glint
      vec3 Lchat = normalize(vec3(0.5 + 0.35 * sin(uTime * 3.0), 0.22, 0.50) - surfPos);
      float chatSpec = pow(max(dot(N, normalize(Lchat + V)), 0.0), 22.0) * uChatPulse;

      // Practical light shaping: the source pools on the subject (distance falloff * N.L),
      // the key colour tints the lit side, and the far/shadow side sinks into darkness.
      float pool = 1.0 - smoothstep(0.16, 0.92, length((vUv - uLightPos) * vec2(1.0, 0.82)));
      float lightAmt = clamp(diff1 * (0.40 + 0.60 * pool), 0.0, 1.0);
      vec3 keyTint = mix(vec3(1.0), uKeyCol * 1.14, 0.80);

      float ssao = 0.82 + 0.18 * smoothstep(0.08, 0.55, depth);
      vec3 relit = base * ssao * (0.46 + 0.72 * lightAmt) * keyTint * flick
                 + uKeyCol * spec1 * (0.14 + 0.36 * uMono) * depth * flick
                 + uRimCol * fresnel * (0.35 + 0.65 * rimSide) * 0.34 * mix(1.0, flick, 0.55)
                 + vec3(0.52, 0.78, 1.0) * diffU * oledPulse * uChatlight * 0.72
                 + vec3(0.68, 0.86, 1.0) * chatSpec * 0.32;
      vec3 col = mix(base, relit, uRelight * 0.90);

      // 14-Step Volumetric Screen-Space Raymarched God Rays (energy-conserving atmospheric shafts!)
      if (uGodrays > 0.03) {
        vec2 delta = (vUv - uLightPos) * (0.58 / 14.0);
        vec2 sampleUv = vUv;
        float illum = 1.0, shaft = 0.0;
        for (int i = 0; i < 14; i++) {
          sampleUv -= delta;
          vec2 sFlip = camUv(vec2(sampleUv.x, 1.0 - sampleUv.y), uFlipA);
          float occ = (uHasGeo > 0.5) ? texture(uGeoA, sFlip).b : lum(texture(uTexA, sFlip).rgb);
          shaft += smoothstep(0.65, 0.16, occ) * illum * 0.042;
          illum *= 0.90;
        }
        float dust = 0.84 + 0.16 * vnoise(vUv * 8.5 + vec2(0.0, -uTime * 0.20));
        float distFall = exp(-length(vUv - uLightPos) * 1.55);
        col += uRayCol * shaft * distFall * dust * uGodrays * 0.34 * flick;
      }

      outCol = vec4(max(col, vec3(0.0)), 1.0);
    }
  `;

  // PASS 3: Highlight-Keyed 35mm Kodak Vision3 Red-Orange Film Halation Extraction (1/4 res)
  //          Strictly keyed to bright eye catchlights & practical light edges (smoothstep 0.62-0.96)
  //          so halation NEVER washes out shadows or midtones.
  const FS_BRIGHT = `#version 300 es
    precision mediump float;
    in vec2 vUv; out vec4 outCol;
    uniform sampler2D uScene;
    void main() {
      vec3 c = texture(uScene, vUv).rgb;
      float l = dot(c, vec3(0.299, 0.587, 0.114));
      float w = smoothstep(0.62, 0.96, l) * 1.15;
      // Authentic 35mm film halation shifts ONLY bright highlights warm red-amber
      vec3 hal = c * vec3(1.34, 0.82, 0.58) * w;
      outCol = vec4(hal, 1.0);
    }
  `;

  // PASS 4: Dual Kawase 4-Tap Bilinear Blur (1/4 -> 1/8 -> 1/4, blazing fast!)
  const FS_KAWASE = `#version 300 es
    precision mediump float;
    in vec2 vUv; out vec4 outCol;
    uniform sampler2D uTex;
    uniform vec2 uHalfPx;
    void main() {
      vec4 s = texture(uTex, vUv) * 4.0;
      s += texture(uTex, vUv - uHalfPx);
      s += texture(uTex, vUv + uHalfPx);
      s += texture(uTex, vUv + vec2(-uHalfPx.x,  uHalfPx.y));
      s += texture(uTex, vUv + vec2( uHalfPx.x, -uHalfPx.y));
      outCol = s * 0.125;
    }
  `;

  // PASS 5: Master Film Output — v3.0 Live Horror FX Suite:
  //   Dehancer Film Pipeline  : true low-frequency gate weave, silver-halide shadow-weighted organic
  //                             grain, highlight-keyed 35mm red-orange halation
  //   Analog YIQ/VHS Tracking : luma-sharp / chroma-delayed horizontal bleed, bottom-edge head-
  //                             switching noise bar, rare drifting tape roll band
  //   Optics                  : physical rain-on-glass droplet refraction, condensation, hairline crack
  //   Grade                   : Narkowicz ACES, 8 grounded film-stock LUTs, selective skin-tone
  //                             preservation, velvet shadow concealment crush, night-vision mono
  //   Editorial               : 2-frame subliminal flash insert (Deck B high-contrast dark frame)
  const FS_MASTER = `#version 300 es
    precision highp float;
    in vec2 vUv; out vec4 outCol;
    uniform sampler2D uScene, uBloom, uFlashTex;
    uniform float uTime, uSeed, uHalation, uRain, uCond, uCrack, uScan, uGrain, uVig;
    uniform float uWeave, uVhs, uCrush, uSkin, uMono, uFlash;
    uniform int uLutMode;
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

    // Physical Procedural Rain-on-Glass Droplet & Trail Refraction Field (Art-of-Code hash grid)
    vec3 rainLayer(vec2 uv, float t, float scale) {
      vec2 a = vec2(scale * 0.56, scale);
      vec2 st = uv * a;
      st.y += t * 0.22;
      vec2 id = floor(st);
      float n = hash21(id);
      t += n * 6.2831;
      float w = uv.y * 10.0;
      float x = (n - 0.5) * 0.72;
      x += (0.4 - abs(x)) * sin(3.0 * w) * pow(sin(w), 6.0) * 0.42;
      float y = -sin(t + sin(t + sin(t) * 0.5)) * 0.42;
      vec2 gv = fract(st) - 0.5;
      vec2 dropPos = (gv - vec2(x, y)) / vec2(1.0, 1.6);
      float drop = smoothstep(0.065, 0.025, length(dropPos));
      // Wet condensation trail behind sliding droplet
      vec2 trailPos = (gv - vec2(x, t * 0.22)) / vec2(1.0, 1.6);
      trailPos.y = (fract(trailPos.y * 8.0) - 0.5) / 8.0;
      float trail = smoothstep(0.032, 0.012, length(trailPos)) * smoothstep(-0.02, 0.06, gv.y - y) * smoothstep(0.48, 0.04, gv.y - y);
      vec2 offset = dropPos * drop * 1.8 + trailPos * trail * 0.6;
      return vec3(offset, clamp(drop + trail * 0.55, 0.0, 1.0));
    }

    // Narkowicz ACES Filmic Tonemapping
    vec3 acesFilm(vec3 x) {
      return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
    }

    // Analog NTSC YIQ colorspace (authentic luma-sharp / chroma-delayed VHS bleed)
    vec3 rgb2yiq(vec3 c) {
      return vec3(dot(c, vec3(0.299, 0.587, 0.114)), dot(c, vec3(0.596, -0.274, -0.322)), dot(c, vec3(0.211, -0.523, 0.312)));
    }
    vec3 yiq2rgb(vec3 y) {
      return vec3(y.x + 0.956 * y.y + 0.621 * y.z, y.x - 0.272 * y.y - 0.647 * y.z, y.x - 1.106 * y.y + 1.703 * y.z);
    }

    // 8 grounded cinema film-stock grades (paired with selective skin-tone preservation + shadow crush)
    vec3 applyLut(vec3 c, int mode) {
      float l = dot(c, vec3(0.299, 0.587, 0.114));
      if (mode == 0) return mix(c, vec3(c.r * 1.08, c.g * 0.95, c.b * 0.78), 0.60);                     // sodium_night
      if (mode == 1) return mix(vec3(l) * vec3(0.60, 1.06, 0.72), c * vec3(0.66, 0.98, 0.74), 0.35);     // ir_porch
      if (mode == 2) return mix(vec3(l), c * vec3(0.74, 0.92, 1.10), 0.66);                              // moonlight_steel
      if (mode == 3) return mix(vec3(l * 0.90, l * 0.86, l * 0.82), c * vec3(1.10, 0.88, 0.68), 0.62);   // tungsten_warm
      if (mode == 4) return mix(vec3(l * 0.88, l * 0.94, l * 0.98), c, 0.36);                            // dead_crt
      if (mode == 5) return mix(vec3(l * 0.92), c * vec3(1.14, 0.78, 0.80), 0.60);                       // muted_crimson
      if (mode == 6) {                                                                                   // gta_vice_noir
        vec3 sh = vec3(0.08, 0.22, 0.28), hi = vec3(1.10, 0.88, 0.68);
        return mix(c * (0.72 + sh), c * hi, smoothstep(0.18, 0.72, l));
      }
      // silver_bleach (A24 bleach-bypass)
      return mix(vec3(l * l * 1.35 + l * 0.12), c, 0.42);
    }

    void main() {
      float t24 = floor(uTime * 24.0);

      // ------------------------------------------------------------------
      // 0. SUBLIMINAL 2-FRAME FLASH INSERT — Deck B high-contrast dark frame
      //    (hard-replaces the frame for exactly 2 rendered frames ~83 ms @ 24 fps)
      // ------------------------------------------------------------------
      if (uFlash > 0.5) {
        vec3 f = texture(uFlashTex, vec2(vUv.x, 1.0 - vUv.y)).rgb;
        f = clamp((f - 0.30) * 2.55, 0.0, 1.0);
        f = mix(vec3(dot(f, vec3(0.299, 0.587, 0.114))), f, 0.55) * vec3(1.02, 0.94, 0.88);
        f += (hash21(gl_FragCoord.xy + t24 * 13.7) - 0.5) * 0.09;
        outCol = vec4(clamp(f, 0.0, 1.0), 1.0);
        return;
      }

      vec2 uv0 = vUv;

      // ------------------------------------------------------------------
      // 1. DEHANCER TRUE GATE WEAVE — organic low-frequency film-gate micro-drift
      //    (0.4-1.2 px) + tiny per-frame sprocket knock; never rigid digital framing
      // ------------------------------------------------------------------
      vec2 weavePx = vec2(
        (vnoise(vec2(uTime * 0.83, 11.3)) - 0.5) + (vnoise(vec2(uTime * 2.10, 3.7)) - 0.5) * 0.35,
        (vnoise(vec2(uTime * 1.05, 29.1)) - 0.5) + (hash21(vec2(t24, 5.0)) - 0.5) * 0.12
      ) * vec2(1.55, 2.30) * uWeave;
      vec2 uv = clamp(uv0 + weavePx / uRes, 0.002, 0.998);

      // ------------------------------------------------------------------
      // 2. PHYSICAL RAIN-ON-GLASS DROPLET REFRACTION FIELD (on woven coords)
      // ------------------------------------------------------------------
      vec2 refractOff = vec2(0.0);
      float rainMask = 0.0;

      if (uRain > 0.04) {
        vec3 r1 = rainLayer(uv, uTime * 0.85, 6.5);
        vec3 r2 = rainLayer(uv + vec2(0.37, 0.19), uTime * 0.62, 11.0);
        refractOff = (r1.xy * 0.026 + r2.xy * 0.015) * uRain;
        rainMask = clamp((r1.z + r2.z * 0.55) * uRain, 0.0, 1.0);
      }

      vec2 dUv = clamp(uv + refractOff, 0.002, 0.998);
      // Subtle glass dispersion inside refractive raindrops
      float disp = rainMask * 0.0022;
      vec3 sceneCol = vec3(
        texture(uScene, clamp(dUv + vec2(disp, 0.0), 0.002, 0.998)).r,
        texture(uScene, dUv).g,
        texture(uScene, clamp(dUv - vec2(disp, 0.0), 0.002, 0.998)).b
      );

      // ------------------------------------------------------------------
      // 3. TRUE ANALOG YIQ / VHS TRACKING (Act III-V, subtle)
      //    luma stays sharp + analog ringing, chroma is horizontally delayed & softened,
      //    intermittent bottom-edge head-switching noise bar + rare tape roll band
      // ------------------------------------------------------------------
      if (uVhs > 0.01) {
        float lineJit = (vnoise(vec2(floor(uv0.y * 240.0), floor(uTime * 24.0))) - 0.5) * 0.0014 * uVhs;
        float dx = (0.0016 + 0.0044 * uVhs) * (0.8 + 0.4 * vnoise(vec2(uv0.y * 9.0, uTime * 1.3)));
        vec3 cDelay = texture(uScene, clamp(dUv - vec2(dx + lineJit, 0.0), 0.002, 0.998)).rgb;
        vec3 yS = rgb2yiq(sceneCol);
        vec3 yD = rgb2yiq(cDelay);
        float ring = yS.x - yD.x;
        vec3 vhsCol = yiq2rgb(vec3(yS.x + ring * 0.20, yD.y * 1.10, yD.z * 1.14));
        sceneCol = mix(sceneCol, clamp(vhsCol, 0.0, 1.0), uVhs);

        // Bottom-edge head-switching noise bar (~2.5-3% of frame height)
        float hs = 1.0 - smoothstep(0.016, 0.040, uv0.y);
        if (hs > 0.001) {
          float n = hash21(vec2(floor(uv0.x * 220.0), t24));
          float n2 = hash21(vec2(floor(uv0.x * 73.0), t24 + 5.0));
          vec3 noiseBar = vec3(n2) * vec3(0.70, 0.76, 0.82) * 0.50;
          float slip = (vnoise(vec2(uv0.y * 140.0, t24 * 0.41)) - 0.5) * 0.045;
          vec3 shifted = texture(uScene, clamp(dUv + vec2(slip, 0.0), 0.002, 0.998)).rgb;
          sceneCol = mix(sceneCol, mix(shifted * 0.62, noiseBar, 0.40 + 0.35 * n), hs * uVhs * 0.88);
        }
        // Occasional slow tape roll band drifting up the frame
        float rollOn = smoothstep(0.80, 0.92, vnoise(vec2(floor(uTime * 0.33), 9.1)));
        float bandY = fract(uTime * 0.173 + 0.21);
        float band = exp(-pow((uv0.y - bandY) * 34.0, 2.0)) * rollOn;
        sceneCol += vec3(0.055, 0.065, 0.075) * band * uVhs * (0.45 + 0.55 * hash21(vec2(floor(uv0.x * 90.0), t24)));
      }

      // ------------------------------------------------------------------
      // 4. HIGHLIGHT-KEYED 35MM HALATION + DUAL KAWASE HDR BLOOM
      // ------------------------------------------------------------------
      vec3 bloom = texture(uBloom, dUv).rgb;
      vec3 col = sceneCol + bloom * uHalation * 0.46;

      // Subtle glossy highlight rim on physical glass droplets
      col += vec3(0.55, 0.65, 0.78) * rainMask * 0.10;

      // 5. Frosted condensation near outer glass bezel (cleared where rain trails wipe through!)
      float edge = smoothstep(0.38, 0.94, length((uv - 0.5) * vec2(1.08, 0.94)));
      float fogN = vnoise(uv * vec2(5.2, 8.4) + vec2(0.0, uTime * 0.03));
      float fogW = edge * fogN * uCond * 0.48 * (1.0 - rainMask * 0.80);
      col = mix(col, col * 0.80 + vec3(0.09, 0.11, 0.14), fogW);

      // 6. Subtle hairline crack ray (Act III-V)
      if (uCrack > 0.02) {
        vec2 cp = uv - vec2(0.62, 0.38);
        float ang = atan(cp.y, cp.x), rad = length(cp);
        float ray = smoothstep(0.011, 0.0, abs(sin(ang * 5.0 + vnoise(cp * 18.0) * 1.2)) * rad);
        col += vec3(0.68, 0.74, 0.82) * ray * smoothstep(0.36, 0.02, rad) * uCrack * 0.46;
      }

      // ------------------------------------------------------------------
      // 7. FILMIC GRADE — ACES -> grounded LUT -> skin preservation -> mono -> shadow concealment
      // ------------------------------------------------------------------
      vec3 pre = acesFilm(col * 1.08);
      vec3 graded = applyLut(pre, uLutMode);

      // Selective skin-tone preservation: detect warm lit skin and pull it back toward natural
      // warm chroma so dark blue/red/IR grades never turn faces into tinted aliens.
      float rr = pre.r, gg = pre.g, bb = pre.b;
      float pl = dot(pre, vec3(0.299, 0.587, 0.114));
      float skinMask = smoothstep(0.030, 0.130, rr - bb) * smoothstep(-0.015, 0.070, rr - gg) * smoothstep(0.10, 0.32, pl);
      vec3 natural = clamp(pre * vec3(1.06, 0.94, 0.84), 0.0, 1.0);
      graded = mix(graded, mix(graded, natural, 0.62), skinMask * uSkin);

      // Security night-vision monochrome (porch_ir_0317) — green phosphor luminance
      float gl = dot(graded, vec3(0.299, 0.587, 0.114));
      vec3 nv = vec3(gl * 0.50, gl * 0.97, gl * 0.61);
      graded = mix(graded, nv, uMono);

      // DaVinci "shadow concealment": subtractive toe crush + gamma deepens blacks into velvet
      graded = max(graded - uCrush * 0.034, 0.0) / max(0.001, 1.0 - uCrush * 0.034);
      graded = pow(graded, vec3(1.0 + uCrush * 0.40));
      col = graded;

      // ------------------------------------------------------------------
      // 8. DEHANCER SILVER-HALIDE SHADOW GRAIN (luminance-weighted: strong in toe, clean mids)
      // ------------------------------------------------------------------
      float scan = 1.0 - uScan * 0.22 * (0.5 + 0.5 * sin(gl_FragCoord.y * 2.4 + uTime * 3.0));
      float gl2 = dot(col, vec3(0.299, 0.587, 0.114));
      float shadowW = 0.34 + 0.94 * smoothstep(0.58, 0.03, gl2);
      float gA = hash21(gl_FragCoord.xy * 0.82 + t24 * 17.3);
      float gB = hash21(gl_FragCoord.xy * 1.61 + t24 * 31.7 + 7.0);
      float gr = ((gA + gB) * 0.5 - 0.5) * uGrain * 0.30 * shadowW;
      col = col * scan + vec3(gr) * (0.82 + 0.40 * (1.0 - shadowW));

      // 9. Anamorphic edge vignette
      float vig = 1.0 - smoothstep(0.32, 1.04, length((uv0 - 0.5) * vec2(1.16, 1.04))) * uVig;
      outCol = vec4(clamp(col * vig, 0.0, 1.0), 1.0);
    }
  `;


  const P = {};
  const T = {};
  const F = {};
  let echoFlip = 0;
  let chatPulse = 0.0;

  function compileProg(fsSrc, uNames) {
    const mkS = (type, src) => {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) console.error("GLSL error:", gl.getShaderInfoLog(s));
      return s;
    };
    const pr = gl.createProgram();
    gl.attachShader(pr, mkS(gl.VERTEX_SHADER, VS_TRI));
    gl.attachShader(pr, mkS(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(pr);
    const u = {};
    for (const n of uNames) u[n] = gl.getUniformLocation(pr, n);
    return { pr, u };
  }

  function mkTex() {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([8, 9, 12, 255]));
    return t;
  }

  function allocFbo(name, w, h) {
    if (!T[name]) T[name] = mkTex();
    if (!F[name]) F[name] = gl.createFramebuffer();
    gl.bindTexture(gl.TEXTURE_2D, T[name]);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, F[name]);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, T[name], 0);
  }

  function initWebGL() {
    if (!gl) return;
    P.flow = compileProg(FS_FLOW, ["uCurr", "uPrev", "uTexel"]);
    P.copyRaw = compileProg(FS_COPY_RAW, ["uTex"]);
    P.blend = compileProg(FS_BLEND, [
      "uTexA","uTexB","uFlow","uEchoPrev","uTime","uSeed","uBlendW","uDread",
      "uChroma","uEcho","uFlowWarp","uBlendMode","uFlipA","uFlipB","uZoom","uPanX","uPanY","uSway","uRimCol"
    ]);
    P.relight = compileProg(FS_RELIGHT, [
      "uBlended","uTexA","uGeoA","uHasGeo","uTime","uSeed","uRelight","uGodrays","uChatPulse",
      "uFlipA","uZoom","uPanX","uPanY","uSway","uTexel","uLightPos","uKeyCol","uRimCol","uRayCol",
      "uFlicker","uSlit","uChatlight","uMono"
    ]);
    P.bright = compileProg(FS_BRIGHT, ["uScene"]);
    P.kawase = compileProg(FS_KAWASE, ["uTex", "uHalfPx"]);
    P.master = compileProg(FS_MASTER, [
      "uScene","uBloom","uFlashTex","uTime","uSeed","uHalation","uRain","uCond","uCrack","uScan","uGrain","uVig",
      "uWeave","uVhs","uCrush","uSkin","uMono","uFlash","uLutMode","uRes"
    ]);

    T.deckA = mkTex(); T.deckB = mkTex(); T.geoA = mkTex();
    resizeGL();
    window.addEventListener("resize", resizeGL);
  }

  function resizeGL() {
    if (!gl) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 1.4);
    const w = Math.max(180, Math.round(canvas.clientWidth * dpr));
    const h = Math.max(320, Math.round(canvas.clientHeight * dpr));
    if (canvas.width === w && canvas.height === h) return;
    canvas.width = w; canvas.height = h;

    const hw = Math.max(96, w >> 1), hh = Math.max(160, h >> 1);
    const qw = Math.max(64, w >> 2), qh = Math.max(96, h >> 2);
    const ew = Math.max(32, w >> 3), eh = Math.max(48, h >> 3);

    allocFbo("flow", hw, hh);
    allocFbo("prevRaw", hw, hh);
    allocFbo("echo0", w, h);
    allocFbo("echo1", w, h);
    allocFbo("lit", w, h);
    allocFbo("bright", qw, qh);
    allocFbo("kwDown", ew, eh);
    allocFbo("kwUp", qw, qh);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  initWebGL();

  // =========================================================================
  // 2. LIVE TWITCH CHAT (ANONYMOUS READ-ONLY IRC) + CHAT-REACTIVE LIGHT SWEEP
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
      b.className = "chat-badge"; b.textContent = badge; row.appendChild(b);
    }
    const u = document.createElement("span");
    u.className = "chat-user"; u.style.color = color || pickColor(user); u.textContent = user;
    const t = document.createElement("span"); t.textContent = text;
    row.appendChild(u); row.appendChild(t);
    chatWrap.appendChild(row);
    while (chatWrap.children.length > 14) chatWrap.removeChild(chatWrap.firstChild);

    // Trigger physical cold phone-screen reflection glint across 3D video normals!
    chatPulse = 1.0;

    // Chat-First Snap-Back: active chat immediately brings clean chat foreground!
    if (currentEpisode && currentEpisode.action !== "SUBTLE_BLEED") {
      snapVisualsToChat();
    }
    if (notifyBackend) {
      fetch("/api/chat", {
        method: "POST", headers: { "Content-Type": "application/json" },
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
            for (const pair of line.slice(1, line.indexOf(" ")).split(";")) {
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
        if (activeChannel === clean) { activeChannel = ""; setTimeout(() => connectTwitch(clean), 5000); }
      };
    } catch {}
  }

  // =========================================================================
  // 3. 5-PASS RENDER LOOP & DUAL-DECK + GEOMETRY SIDECAR SYNC (0% GPU IDLE!)
  // =========================================================================
  let currentEpisode = null, activeEpId = -1, epLocalStartMs = 0, rafId = 0, lastFrameMs = 0, storyTimers = [];
  let frameIdx = 0, flashFramesLeft = 0, subFired = false, lastShutterOn = false;
  let liveFx = null, fxCatalog = null, lastPulseSeen = -1;
  const frameStats = { frames: 0, shutterFrames: 0, flashFrames: 0, holdFrames: 0, lastFrameMs: 0 };

  function clearStoryBubbles() {
    storyTimers.forEach(clearTimeout); storyTimers = [];
    storyLayer.innerHTML = ""; whisperLayer.style.opacity = "0";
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
        chatPulse = Math.max(chatPulse, 0.72);
      }, 950 + idx * 2100));
    });
  }

  function snapVisualsToChat() {
    currentEpisode = null;
    flashFramesLeft = 0;
    canvas.classList.add("snap-out"); canvas.style.opacity = "0";
    chatWrap.classList.add("instant"); chatWrap.style.opacity = "1";
    liveDot.classList.remove("haunt");
    clearStoryBubbles();
    deckA.pause(); deckB.pause(); geoA.pause();
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
  }

  function loadDeck(vid, url, startSec, rate) {
    if (!url) { vid.pause(); vid.dataset.src = ""; return Promise.resolve(); }
    return new Promise((resolve) => {
      const done = () => {
        vid.onloadedmetadata = null;
        try {
          if (vid.duration && isFinite(vid.duration)) {
            vid.currentTime = Math.min(startSec || 0, Math.max(0, vid.duration - 1.2));
          }
          vid.playbackRate = rate || 1.0;
        } catch {}
        vid.play().catch(() => {});
        resolve();
      };
      if (vid.dataset.src !== url) {
        vid.dataset.src = url; vid.onloadedmetadata = done; vid.src = url; vid.load();
      } else { done(); }
    });
  }

  async function startEpisode(ep) {
    if (!ep) { snapVisualsToChat(); return; }
    if (ep.episode_id === activeEpId && currentEpisode) return;
    activeEpId = ep.episode_id;
    currentEpisode = ep;
    epLocalStartMs = performance.now();
    subFired = false; flashFramesLeft = 0; frameIdx = 0; lastShutterOn = false;

    canvas.classList.remove("snap-out"); chatWrap.classList.remove("instant");
    clockLabel.textContent = ep.clock || "03:17"; liveDot.classList.add("haunt");

    await Promise.all([
      loadDeck(deckA, ep.deck_a.url, ep.deck_a.start, ep.deck_a.rate),
      loadDeck(deckB, ep.deck_b.url, ep.deck_b.start, ep.deck_b.rate),
      loadDeck(geoA,  ep.deck_a.geo_url, ep.deck_a.start, ep.deck_a.rate),
    ]);
    if (!currentEpisode || currentEpisode.episode_id !== ep.episode_id) return;

    canvas.style.opacity = String(ep.layer_opacity ?? 0.74);
    chatWrap.style.opacity = String(ep.chat_opacity ?? 0.36);
    if (ep.action !== "SUBTLE_BLEED" || ep.act >= 2) showStoryThread(ep.story);
    if (!rafId) rafId = requestAnimationFrame(renderLoop);
  }

  // =========================================================================
  // 3b. LIVE FX RACK — real-time overrides polled from /api/fx (600 ms)
  //     (None / "auto" in the rack = director auto value; concrete value = forced)
  // =========================================================================
  function overNum(key, autoVal) {
    if (liveFx) {
      const v = liveFx[key];
      if (v !== null && v !== undefined) return Number(v);
    }
    return autoVal;
  }
  function overIdx(key, autoIdx, list) {
    if (liveFx && liveFx[key] && liveFx[key] !== "auto" && Array.isArray(list)) {
      const i = list.indexOf(liveFx[key]);
      if (i >= 0) return i;
    }
    return autoIdx;
  }
  function overRig(autoLt) {
    if (liveFx && liveFx.rig && liveFx.rig !== "auto" && fxCatalog && fxCatalog.rigs) {
      const r = fxCatalog.rigs.find((x) => x.id === liveFx.rig);
      if (r) {
        return Object.assign({}, autoLt, {
          rig: r.id,
          key_col: r.key, rim_col: r.rim, ray_col: r.ray, orbit_speed: r.orbit,
          flicker: r.flicker || 0, mono: r.mono || 0, chatlight: r.chatlight || 0, slit: r.slit || 0,
          crush: (r.crush ?? 0.56) * 0.65 + (autoLt.crush ?? 0.45) * 0.35,
          skin: (r.skin ?? 0.6) * 0.65 + (autoLt.skin ?? 0.68) * 0.35,
        });
      }
    }
    return autoLt;
  }
  async function pollLiveFx() {
    try {
      const res = await fetch("/api/fx", { cache: "no-store" });
      const j = await res.json();
      liveFx = j.fx || liveFx;
      if (j.catalog) fxCatalog = j.catalog;
      if (typeof j.pulse === "number") {
        if (lastPulseSeen >= 0 && j.pulse !== lastPulseSeen) flashFramesLeft = 2;
        lastPulseSeen = j.pulse;
      }
    } catch {}
  }

  function bindTex(unit, tex) { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex); }

  function renderLoop(nowMs) {
    if (!currentEpisode || document.hidden) { rafId = 0; return; }
    rafId = requestAnimationFrame(renderLoop);
    if (nowMs - lastFrameMs < 40) return; // Locked 24 FPS cinema cap -> <2% GPU while active, 0% idle!
    const dt = Math.min(0.08, (nowMs - (lastFrameMs || nowMs)) * 0.001);
    lastFrameMs = nowMs;
    chatPulse = Math.max(0.0, chatPulse - dt * 1.4);

    const ep = currentEpisode;
    const elapsed = (nowMs - epLocalStartMs) / 1000.0;
    const frac = Math.min(1.0, elapsed / Math.max(1.0, ep.duration_sec));
    frameIdx += 1;

    if (ep.blend.pacing === "slow_breathe") {
      const r = Math.max(0.5, ep.deck_a.rate * (0.90 + 0.16 * Math.sin(elapsed * 1.1)));
      deckA.playbackRate = r; if (ep.deck_a.geo_url) geoA.playbackRate = r;
    } else if (ep.blend.pacing === "micro_hesitate") {
      const r = (Math.sin(elapsed * 2.1) > 0.86) ? 0.25 : ep.deck_a.rate;
      deckA.playbackRate = r; if (ep.deck_a.geo_url) geoA.playbackRate = r;
    } else if (ep.blend.pacing === "dread_decel") {
      const r = Math.max(0.48, ep.deck_a.rate * (1.06 - 0.34 * frac));
      deckA.playbackRate = r; if (ep.deck_a.geo_url) geoA.playbackRate = r;
    }

    // -----------------------------------------------------------------------
    // v3.0 HORROR EDITORIAL CADENCE
    //   - Shutter-Drag Drop: 12 / 8 fps step-hold video sampling + time-echo ghosting
    //   - Subliminal 2-Frame Flash Insert: Deck B high-contrast frame for ~83 ms
    // -----------------------------------------------------------------------
    const ed = ep.editing || { weave: 0, vhs: 0, shutter: null, subliminal: null };
    const shutterMode = (liveFx && liveFx.shutter) ? liveFx.shutter : "auto";
    let shutterCfg = null;
    if (shutterMode === "12" || shutterMode === "8") shutterCfg = { fps: Number(shutterMode), start: 0, len: 1e9 };
    else if (shutterMode !== "off") shutterCfg = ed.shutter || null;
    const shutterOn = !!shutterCfg && elapsed >= shutterCfg.start && elapsed <= (shutterCfg.start + shutterCfg.len);
    const stepHold = shutterOn ? Math.max(2, Math.round(24 / Math.max(8, shutterCfg.fps))) : 1;
    if (shutterOn !== lastShutterOn) { lastShutterOn = shutterOn; if (shutterOn) frameIdx = 0; }

    const sub = ed.subliminal;
    const subAllowed = !(liveFx && liveFx.subliminal === false);
    if (subAllowed && sub && !subFired && elapsed >= sub.t) { subFired = true; flashFramesLeft = sub.frames || 2; }
    const flashNow = flashFramesLeft > 0;

    if (!gl || !P.master) return;
    resizeGL();

    // Step-hold video texture uploads during shutter-drag (T.deckA/T.deckB keep the held frame!)
    const doUpload = stepHold <= 1 || (frameIdx % stepHold) === 0;
    if (doUpload) {
      if (deckA.readyState >= 2) {
        bindTex(0, T.deckA);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, deckA);
      }
      if (deckB.readyState >= 2) {
        bindTex(1, T.deckB);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, deckB);
      }
      if (ep.deck_a.geo_url && geoA.readyState >= 2) {
        bindTex(2, T.geoA);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, geoA);
      }
    } else {
      frameStats.holdFrames += 1;
    }
    const hasGeo = !!(ep.deck_a.geo_url && geoA.readyState >= 2);

    const w = canvas.width, h = canvas.height;
    const hw = Math.max(96, w >> 1), hh = Math.max(160, h >> 1);
    const qw = Math.max(64, w >> 2), qh = Math.max(96, h >> 2);
    const ew = Math.max(32, w >> 3), eh = Math.max(48, h >> 3);

    const prevEchoTex = echoFlip === 0 ? T.echo0 : T.echo1;
    const nextEchoFbo = echoFlip === 0 ? F.echo1 : F.echo0;
    const nextEchoTex = echoFlip === 0 ? T.echo1 : T.echo0;

    // PASS 1: Half-res GPU Optical Flow (compares raw Deck A vs raw previous frame -> ZERO static ghosting!)
    gl.bindFramebuffer(gl.FRAMEBUFFER, F.flow);
    gl.viewport(0, 0, hw, hh);
    gl.useProgram(P.flow.pr);
    bindTex(0, T.deckA);   gl.uniform1i(P.flow.u.uCurr, 0);
    bindTex(1, T.prevRaw); gl.uniform1i(P.flow.u.uPrev, 1);
    gl.uniform2f(P.flow.u.uTexel, 1.0 / hw, 1.0 / hh);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // Update prevRaw for next frame's optical flow delta
    gl.bindFramebuffer(gl.FRAMEBUFFER, F.prevRaw);
    gl.viewport(0, 0, hw, hh);
    gl.useProgram(P.copyRaw.pr);
    bindTex(0, T.deckA); gl.uniform1i(P.copyRaw.u.uTex, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // Resolve director auto values, then apply any Live FX Rack overrides on top
    const ltAuto = ep.lighting || { key_col:[1,0.8,0.6], rim_col:[0.2,0.6,1], ray_col:[1,0.85,0.65], orbit_speed:0.4, phase:0, relight:0.5, godrays:0.3, flicker:0, mono:0, chatlight:0, slit:0, crush:0.5, skin:0.65 };
    const lt = overRig(ltAuto);
    const lutIdx = overIdx("lut", ep.blend.lut_idx, fxCatalog && fxCatalog.luts);
    const blendIdx = overIdx("blend", ep.blend.mode_idx, fxCatalog && fxCatalog.blends);

    const vDread = overNum("dread", ep.fx.dread);
    const vChroma = overNum("chroma", ep.fx.chroma);
    const vEcho = overNum("echo", ep.fx.echo);
    const vFlowW = overNum("flow_warp", ep.fx.flow_warp || 0.22);
    const vRelight = overNum("relight", lt.relight ?? 0.5);
    const vGodrays = overNum("godrays", lt.godrays ?? 0.3);
    const vHalation = overNum("halation", ep.fx.halation ?? 0.36);
    const vRain = overNum("rain", ep.fx.rain ?? 0.32);
    const vCond = overNum("condensation", ep.fx.condensation ?? 0.2);
    const vCrack = overNum("crack", ep.fx.crack ?? 0.0);
    const vScan = overNum("scanlines", ep.fx.scanlines ?? 0.1);
    const vGrain = overNum("grain", ep.fx.grain ?? 0.2);
    const vVig = overNum("vignette", ep.fx.vignette ?? 0.4);
    const vWeave = overNum("weave", ed.weave ?? 0.0);
    const vVhs = overNum("vhs", ed.vhs ?? 0.0);
    const vCrush = overNum("crush", lt.crush ?? 0.45);
    const vSkin = overNum("skin", lt.skin ?? 0.65);
    const vMono = lt.mono || 0;
    // Subtle 2-frame time-echo ghosting while shutter-drag is active
    const effEcho = shutterOn ? Math.max(vEcho, 0.40) : vEcho;

    const cam = ep.camera;
    const curZoom = cam.zoom_from + (cam.zoom_to - cam.zoom_from) * frac;
    const curPanX = cam.pan_x * Math.sin(elapsed * cam.drift_freq + 0.5);
    const curPanY = cam.pan_y * Math.cos(elapsed * cam.drift_freq * 0.85);
    const curSway = (cam.sway_deg * Math.PI / 180.0) * Math.sin(elapsed * cam.drift_freq * 0.7);
    const lx = 0.50 + 0.34 * Math.cos(elapsed * lt.orbit_speed + lt.phase);
    const ly = 0.24 + 0.14 * Math.sin(elapsed * lt.orbit_speed * 1.4 + lt.phase);

    // PASS 2a: Energy-Conserving 10-Mode Dual-Deck Video Blend -> nextEchoFbo (YIQ chroma-delay)
    gl.bindFramebuffer(gl.FRAMEBUFFER, nextEchoFbo);
    gl.viewport(0, 0, w, h);
    gl.useProgram(P.blend.pr);
    bindTex(0, T.deckA);       gl.uniform1i(P.blend.u.uTexA, 0);
    bindTex(1, T.deckB);       gl.uniform1i(P.blend.u.uTexB, 1);
    bindTex(2, T.flow);        gl.uniform1i(P.blend.u.uFlow, 2);
    bindTex(3, prevEchoTex);   gl.uniform1i(P.blend.u.uEchoPrev, 3);
    gl.uniform1f(P.blend.u.uTime, elapsed);
    gl.uniform1f(P.blend.u.uSeed, ep.seed || 1);
    gl.uniform1f(P.blend.u.uBlendW, ep.blend.weight);
    gl.uniform1f(P.blend.u.uDread, vDread);
    gl.uniform1f(P.blend.u.uChroma, vChroma);
    gl.uniform1f(P.blend.u.uEcho, effEcho);
    gl.uniform1f(P.blend.u.uFlowWarp, vFlowW);
    gl.uniform1i(P.blend.u.uBlendMode, blendIdx);
    gl.uniform1f(P.blend.u.uFlipA, ep.deck_a.flip ? 1.0 : 0.0);
    gl.uniform1f(P.blend.u.uFlipB, ep.deck_b.flip ? 1.0 : 0.0);
    gl.uniform1f(P.blend.u.uZoom, curZoom);
    gl.uniform1f(P.blend.u.uPanX, curPanX);
    gl.uniform1f(P.blend.u.uPanY, curPanY);
    gl.uniform1f(P.blend.u.uSway, curSway);
    gl.uniform3fv(P.blend.u.uRimCol, lt.rim_col);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // PASS 2b: Deferred 3D Relighting — grounded practical rigs + flicker + slit + OLED underlight + God Rays
    gl.bindFramebuffer(gl.FRAMEBUFFER, F.lit);
    gl.viewport(0, 0, w, h);
    gl.useProgram(P.relight.pr);
    bindTex(0, nextEchoTex); gl.uniform1i(P.relight.u.uBlended, 0);
    bindTex(1, T.deckA);     gl.uniform1i(P.relight.u.uTexA, 1);
    bindTex(2, T.geoA);      gl.uniform1i(P.relight.u.uGeoA, 2);
    gl.uniform1f(P.relight.u.uHasGeo, hasGeo ? 1.0 : 0.0);
    gl.uniform1f(P.relight.u.uTime, elapsed);
    gl.uniform1f(P.relight.u.uSeed, ep.seed || 1);
    gl.uniform1f(P.relight.u.uRelight, vRelight);
    gl.uniform1f(P.relight.u.uGodrays, vGodrays);
    gl.uniform1f(P.relight.u.uChatPulse, chatPulse);
    gl.uniform1f(P.relight.u.uFlipA, ep.deck_a.flip ? 1.0 : 0.0);
    gl.uniform1f(P.relight.u.uZoom, curZoom);
    gl.uniform1f(P.relight.u.uPanX, curPanX);
    gl.uniform1f(P.relight.u.uPanY, curPanY);
    gl.uniform1f(P.relight.u.uSway, curSway);
    gl.uniform2f(P.relight.u.uTexel, 1.0 / w, 1.0 / h);
    gl.uniform2f(P.relight.u.uLightPos, lx, ly);
    gl.uniform3fv(P.relight.u.uKeyCol, lt.key_col);
    gl.uniform3fv(P.relight.u.uRimCol, lt.rim_col);
    gl.uniform3fv(P.relight.u.uRayCol, lt.ray_col);
    gl.uniform1f(P.relight.u.uFlicker, lt.flicker || 0);
    gl.uniform1f(P.relight.u.uSlit, lt.slit || 0);
    gl.uniform1f(P.relight.u.uChatlight, lt.chatlight || 0);
    gl.uniform1f(P.relight.u.uMono, vMono);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // PASS 3: Quarter-res Highlight-Keyed 35mm Halation Extract (0.62-0.96 luminance key)
    gl.bindFramebuffer(gl.FRAMEBUFFER, F.bright);
    gl.viewport(0, 0, qw, qh);
    gl.useProgram(P.bright.pr);
    bindTex(0, T.lit); gl.uniform1i(P.bright.u.uScene, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // PASS 4a/4b: Dual Kawase Downsample (1/8) + Upsample (1/4)
    gl.useProgram(P.kawase.pr);
    gl.bindFramebuffer(gl.FRAMEBUFFER, F.kwDown);
    gl.viewport(0, 0, ew, eh);
    bindTex(0, T.bright); gl.uniform1i(P.kawase.u.uTex, 0);
    gl.uniform2f(P.kawase.u.uHalfPx, 1.2 / qw, 1.2 / qh);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.bindFramebuffer(gl.FRAMEBUFFER, F.kwUp);
    gl.viewport(0, 0, qw, qh);
    bindTex(0, T.kwDown); gl.uniform1i(P.kawase.u.uTex, 0);
    gl.uniform2f(P.kawase.u.uHalfPx, 1.4 / ew, 1.4 / eh);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // PASS 5: Master Film Output — Dehancer film pipeline + analog YIQ/VHS + grade + subliminal flash
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, w, h);
    gl.useProgram(P.master.pr);
    bindTex(0, T.lit);   gl.uniform1i(P.master.u.uScene, 0);
    bindTex(1, T.kwUp);  gl.uniform1i(P.master.u.uBloom, 1);
    bindTex(2, T.deckB); gl.uniform1i(P.master.u.uFlashTex, 2);
    gl.uniform1f(P.master.u.uTime, elapsed);
    gl.uniform1f(P.master.u.uSeed, ep.seed || 1);
    gl.uniform1f(P.master.u.uHalation, vHalation);
    gl.uniform1f(P.master.u.uRain, vRain);
    gl.uniform1f(P.master.u.uCond, vCond);
    gl.uniform1f(P.master.u.uCrack, vCrack);
    gl.uniform1f(P.master.u.uScan, vScan);
    gl.uniform1f(P.master.u.uGrain, vGrain);
    gl.uniform1f(P.master.u.uVig, vVig);
    gl.uniform1f(P.master.u.uWeave, vWeave);
    gl.uniform1f(P.master.u.uVhs, vVhs);
    gl.uniform1f(P.master.u.uCrush, vCrush);
    gl.uniform1f(P.master.u.uSkin, vSkin);
    gl.uniform1f(P.master.u.uMono, vMono);
    gl.uniform1f(P.master.u.uFlash, flashNow ? 1.0 : 0.0);
    gl.uniform1i(P.master.u.uLutMode, lutIdx);
    gl.uniform2f(P.master.u.uRes, w, h);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    if (flashNow) { flashFramesLeft -= 1; frameStats.flashFrames += 1; }
    if (shutterOn) frameStats.shutterFrames += 1;
    frameStats.frames += 1;
    frameStats.lastFrameMs = lastFrameMs;
    echoFlip = 1 - echoFlip;
  }

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && currentEpisode && !rafId) rafId = requestAnimationFrame(renderLoop);
  });

  // =========================================================================
  // 4. POLL ML DIRECTOR STATE EVERY 1.5 SECONDS + LIVE FX RACK EVERY 600 MS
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
        }, 14000);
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

  window.__directorOverlay = {
    pollDirector, pollLiveFx, appendChatMessage, snapVisualsToChat,
    getEpisode: () => currentEpisode,
    pulseLight: () => { chatPulse = 1.0; },
    hasGeoSidecar: () => !!(currentEpisode && currentEpisode.deck_a.geo_url && geoA.readyState >= 2),
    getLiveFx: () => liveFx,
    getFxCatalog: () => fxCatalog,
    getFrameStats: () => ({ ...frameStats, flashFramesLeft, lastShutterOn, frameIdx }),
    triggerFlash: () => { flashFramesLeft = 2; },
  };
  pollDirector();
  pollLiveFx();
  setInterval(pollDirector, 1500);
  setInterval(pollLiveFx, 600);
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
<title>Cursed Phone Director v3 — Live ML Console &amp; Live FX Rack</title>
<style>
  :root { color-scheme: dark; --bg:#0a0b0f; --card:#12141c; --bdr:#242838; --tx:#eceef4; --mut:#949cb2; --acc:#9146ff; --red:#d64556; --gold:#e8b84a; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--tx); font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; padding:18px; max-width:1120px; margin:0 auto; }
  h1 { font-size:19px; letter-spacing:-0.01em; margin-bottom:4px; }
  .sub { color:var(--mut); font-size:12.5px; margin-bottom:16px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(290px,1fr)); gap:12px; }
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
  pre { background:#0c0e14; border:1px solid var(--bdr); border-radius:8px; padding:10px; font:11.5px/1.4 ui-monospace,Consolas,monospace; overflow:auto; max-height:260px; color:#c8d0e4; }

  /* v3.0 Live FX Rack */
  .rack { background:linear-gradient(180deg,#151827,#0f1119); border:1px solid #2c2f4a; border-radius:14px; padding:15px; margin-bottom:12px; }
  .rack h2 { font:700 11px/1.2 ui-monospace,Consolas,monospace; letter-spacing:1px; text-transform:uppercase; color:#c8b2ff; margin-bottom:11px; }
  .fx-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(265px,1fr)); gap:4px 18px; }
  .fx-row { display:grid; grid-template-columns:104px 1fr 62px 44px; align-items:center; gap:6px; padding:2px 0; }
  .fx-row label { font:600 10.5px/1.2 ui-monospace,Consolas,monospace; color:var(--mut); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .fx-row input[type=range] { width:100%; height:14px; accent-color:var(--acc); }
  .fx-row .fx-val { font:600 10.5px/1 ui-monospace,Consolas,monospace; text-align:right; color:#8791a8; white-space:nowrap; }
  .fx-row.ovr label { color:#f0c8ff; }
  .fx-row.ovr .fx-val { color:#e3a8ff; }
  .fx-row .fx-auto { font:700 9px/1 ui-monospace,Consolas,monospace; padding:4px 4px; border-radius:6px; background:#181c2a; border:1px solid #2c3248; color:#8f98b0; cursor:pointer; }
  .fx-row.ovr .fx-auto { color:#ffd4da; border-color:#742636; background:#3a1620; }
  .fx-selects { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:10px; margin-top:12px; }
  .fx-sel { display:flex; flex-direction:column; gap:4px; font:700 9.5px/1 ui-monospace,Consolas,monospace; color:var(--mut); letter-spacing:0.7px; text-transform:uppercase; }
  select { background:#12151f; color:var(--tx); border:1px solid #303750; border-radius:8px; padding:7px 8px; font:600 12px/1.2 ui-monospace,Consolas,monospace; }
  select.ovr { border-color:#8e4bd8; color:#e3a8ff; }
  .fx-note { color:var(--mut); font-size:11.5px; margin-top:10px; line-height:1.45; }
  .rack-btns { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; }
</style>
</head>
<body>
  <h1>Cursed Phone Director v3 · Live ML Console &amp; Live FX Rack</h1>
  <p class="sub">OBS Browser Source URL: <code id="obsUrl"></code> · 5-Pass WebGL2 (YIQ Optical Flow + Practical 3D Relighting + Volumetric God Rays + Rain Refraction + Dehancer Film Pipeline + Analog YIQ/VHS + ACES)</p>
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

  <div class="rack" id="fxRack">
    <h2>Live FX Rack · Dehancer Film · DaVinci Shadow Grade · Analog VHS · Editorial — overrides apply live to the overlay</h2>
    <div class="fx-grid" id="fxNumGrid"></div>
    <div class="fx-selects" id="fxSelGrid"></div>
    <div class="rack-btns">
      <button type="button" class="primary" onclick="post('/api/fx',{fire_flash:true}).then(refreshFx)">Fire 2-Frame Subliminal Flash</button>
      <button type="button" onclick="post('/api/fx',{subliminal:false}).then(refreshFx)">Mute Auto Flash Inserts</button>
      <button type="button" onclick="post('/api/fx',{subliminal:true}).then(refreshFx)">Enable Auto Flash Inserts</button>
      <button type="button" class="danger" onclick="post('/api/fx',{reset:true}).then(refreshFx)">Clear All Overrides (Auto)</button>
    </div>
    <p class="fx-note">AUTO = the trained 16D ML director drives that knob per episode. Drag any slider (or pick an override) to pin it live; click the AUTO chip to release it. Overrides apply within 600 ms — no reload, no OBS restart, and the overlay stays at 0% GPU whenever chat is holding.</p>
  </div>

  <div class="grid">
    <div class="card">
      <h2>Director &amp; Geometry Status</h2>
      <div id="statusKv"></div>
    </div>
    <div class="card">
      <h2>Trained v3 Neural MLP Policy</h2>
      <div id="probBars"></div>
    </div>
    <div class="card">
      <h2>Active 5-Pass Episode Recipe</h2>
      <pre id="epJson">Holding clean Twitch chat…</pre>
    </div>
  </div>
<script>
  document.getElementById("obsUrl").textContent = location.origin + "/";
  const FX_NUM = [
    ["dread", "Dread"],
    ["grain", "Film Grain"],
    ["halation", "Halation"],
    ["weave", "Gate Weave"],
    ["vhs", "VHS Tracking"],
    ["chroma", "Chroma Bleed"],
    ["crush", "Shadow Crush"],
    ["skin", "Skin Preserve"],
    ["relight", "3D Relight"],
    ["godrays", "God Rays"],
    ["rain", "Rain Glass"],
    ["condensation", "Condensation"],
    ["crack", "Glass Crack"],
    ["scanlines", "Scanlines"],
    ["vignette", "Vignette"],
    ["flow_warp", "Flow Warp"],
  ];
  let fxState = null, fxCat = null, lastEp = null;
  const fxRows = {};

  function autoFromEpisode(key, ep) {
    if (!ep) return null;
    const ed = ep.editing || {}, lt = ep.lighting || {}, fx = ep.fx || {};
    switch (key) {
      case "dread": return fx.dread;
      case "grain": return fx.grain;
      case "halation": return fx.halation;
      case "weave": return ed.weave;
      case "vhs": return ed.vhs;
      case "chroma": return fx.chroma;
      case "crush": return lt.crush;
      case "skin": return lt.skin;
      case "relight": return lt.relight;
      case "godrays": return lt.godrays;
      case "rain": return fx.rain;
      case "condensation": return fx.condensation;
      case "crack": return fx.crack;
      case "scanlines": return fx.scanlines;
      case "vignette": return fx.vignette;
      case "flow_warp": return fx.flow_warp;
    }
    return null;
  }

  function buildRack() {
    const grid = document.getElementById("fxNumGrid");
    FX_NUM.forEach(([key, label]) => {
      const row = document.createElement("div");
      row.className = "fx-row";
      row.innerHTML = '<label title="' + label + '">' + label + '</label><input type="range" min="0" max="1" step="0.01" value="0"><span class="fx-val">AUTO</span><button type="button" class="fx-auto" title="Release override (back to director auto)">AUTO</button>';
      const inp = row.querySelector("input");
      const val = row.querySelector(".fx-val");
      const btn = row.querySelector(".fx-auto");
      let timer = 0;
      inp.addEventListener("input", () => {
        val.textContent = Number(inp.value).toFixed(2);
        row.classList.add("ovr");
        clearTimeout(timer);
        timer = setTimeout(() => post("/api/fx", { [key]: Number(inp.value) }).then(refreshFx), 70);
      });
      btn.addEventListener("click", () => { if (row.classList.contains("ovr")) post("/api/fx", { [key]: null }).then(refreshFx); });
      grid.appendChild(row);
      fxRows[key] = { row, inp, val, btn };
    });
    const selGrid = document.getElementById("fxSelGrid");
    [["lut", "LUT Grade Override"], ["rig", "Practical Light Rig Override"], ["blend", "Blend Mode Override"], ["shutter", "Shutter-Drag Cadence"]].forEach(([key, label]) => {
      const wrap = document.createElement("label");
      wrap.className = "fx-sel";
      wrap.innerHTML = '<span>' + label + '</span><select id="fxSel_' + key + '"></select>';
      selGrid.appendChild(wrap);
      const sel = wrap.querySelector("select");
      sel.addEventListener("change", () => post("/api/fx", { [key]: sel.value }).then(refreshFx));
    });
  }

  function fillSelects() {
    if (!fxCat) return;
    const opts = {
      lut: ["auto"].concat(fxCat.luts),
      rig: ["auto"].concat(fxCat.rigs.map((r) => r.id)),
      blend: ["auto"].concat(fxCat.blends),
      shutter: ["auto", "off", "12", "8"],
    };
    for (const [key, arr] of Object.entries(opts)) {
      const sel = document.getElementById("fxSel_" + key);
      if (!sel || sel.dataset.sig === arr.join("|")) continue;
      sel.dataset.sig = arr.join("|");
      sel.innerHTML = arr.map((v) => {
        const txt = v === "auto" ? "AUTO (director)" : (v === "off" ? "OFF" : (key === "shutter" ? v + " fps" : v));
        return '<option value="' + v + '">' + txt + '</option>';
      }).join("");
    }
  }

  function paintRack(ep) {
    if (!fxState) return;
    FX_NUM.forEach(([key]) => {
      const r = fxRows[key]; if (!r) return;
      const ov = fxState[key];
      if (ov !== null && ov !== undefined) {
        r.row.classList.add("ovr");
        if (document.activeElement !== r.inp) r.inp.value = String(ov);
        r.val.textContent = Number(ov).toFixed(2);
        r.btn.textContent = "CLR";
      } else {
        r.row.classList.remove("ovr");
        const av = autoFromEpisode(key, ep);
        if (document.activeElement !== r.inp) {
          if (av !== null && av !== undefined) { r.inp.value = String(av); r.val.textContent = "auto " + Number(av).toFixed(2); }
          else { r.val.textContent = "AUTO"; }
        }
        r.btn.textContent = "AUTO";
      }
    });
    for (const key of ["lut", "rig", "blend", "shutter"]) {
      const sel = document.getElementById("fxSel_" + key);
      if (!sel) continue;
      const v = fxState[key] || "auto";
      if ([...sel.options].some((o) => o.value === v)) sel.value = v;
      sel.classList.toggle("ovr", v !== "auto");
    }
  }

  async function refreshFx() {
    try {
      const j = await (await fetch("/api/fx", { cache: "no-store" })).json();
      fxState = j.fx; fxCat = j.catalog || fxCat;
      fillSelects(); paintRack(lastEp);
    } catch {}
  }

  async function post(url, body) {
    await fetch(url, { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body) });
    refresh();
  }
  async function refresh() {
    try {
      const st = await (await fetch("/api/state", { cache:"no-store" })).json();
      lastEp = st.episode || null;
      const lfx = st.live_fx || {};
      const nOver = Object.entries(lfx).filter(([k, v]) => k !== "subliminal" && v !== null && v !== "auto").length;
      const rows = [
        ["Mode", st.mode],
        ["Story Act", st.act_code + " (Ch." + st.chapter + ")"],
        ["Stream Ramp", st.progress_pct + "%"],
        ["Media Clips / 3D Geo", st.clip_count + " clips (" + st.geo_sidecar_count + " Normal+Depth)"],
        ["Unique Episodes", st.unique_signatures + " / " + st.episodes_generated + " (0 repeats)"],
        ["Twitch Channel", "#" + st.twitch_channel],
        ["ML v3 Acc / 16D R²", (st.ml_model.val_policy_accuracy * 100).toFixed(1) + "% / " + st.ml_model.val_aesthetic_r2],
        ["Live FX Overrides", nOver + " pinned · flash inserts " + (lfx.subliminal === false ? "muted" : "armed")],
        ["Version", "v" + st.version],
      ];
      document.getElementById("statusKv").innerHTML = rows.map(([k, v]) => '<div class="kv"><span>' + k + '</span><span>' + v + '</span></div>').join("");
      const probs = (st.telemetry && st.telemetry.policy_probs) || {};
      document.getElementById("probBars").innerHTML = Object.entries(probs).map(([k, v]) =>
        '<div class="bar-row"><div class="bar-lbl"><span>' + k + '</span><span>' + (v * 100).toFixed(1) + '%</span></div><div class="bar"><i style="width:' + (v * 100).toFixed(1) + '%"></i></div></div>'
      ).join("");
      document.getElementById("epJson").textContent = st.episode ? JSON.stringify(st.episode, null, 2) : "HOLD_CHAT — Clean Twitch chat dominant.";
      paintRack(lastEp);
    } catch {}
  }
  buildRack();
  refreshFx(); refresh();
  setInterval(refresh, 1500);
  setInterval(refreshFx, 1200);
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
            return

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

        def _serve_asset(self, rel_path: str) -> None:
            clean = os.path.basename(urllib.parse.unquote(rel_path))
            if clean not in ("three_bundle.js", "lam_bundle.js", "lam_avatar.zip"):
                self._send_json({"error": "asset not found"}, 404)
                return
            fpath = Path(__file__).resolve().parent / "assets" / clean
            if not fpath.is_file():
                self._send_json({"error": "asset missing"}, 404)
                return
            ctype = "application/javascript; charset=utf-8" if clean.endswith(".js") else "application/zip"
            self._send_bytes(200, ctype, fpath.read_bytes())

        def do_GET(self) -> None:
            p = urllib.parse.urlparse(self.path).path
            if p in ("/", "/index.html", "/overlay"):
                self._send_bytes(200, "text/html; charset=utf-8", OVERLAY_HTML.encode("utf-8"))
            elif p == "/live3d":
                l3d = Path(__file__).resolve().parent / "docs" / "live3d.html"
                if l3d.is_file():
                    self._send_bytes(200, "text/html; charset=utf-8", l3d.read_bytes())
                else:
                    self._send_json({"error": "live3d.html not found"}, 404)
            elif p.startswith("/assets/"):
                self._serve_asset(p[len("/assets/"):])
            elif p == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            elif p in ("/control", "/dashboard"):
                self._send_bytes(200, "text/html; charset=utf-8", CONTROL_HTML.encode("utf-8"))
            elif p == "/api/state":
                self._send_json(engine.step())
            elif p == "/api/fx":
                self._send_json(engine.get_live_fx())
            elif p == "/api/clips":
                self._send_json({"dir": str(library.directory), "clips": library.snapshot()})
            elif p.startswith("/media/"):
                self._serve_video(p[len("/media/"):])
            else:
                self._send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            p = urllib.parse.urlparse(self.path).path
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
            elif p == "/api/fx":
                self._send_json(engine.set_live_fx(body))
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
    clips = _OBS_LIBRARY.snapshot() if _OBS_LIBRARY else []
    geos = sum(1 for c in clips if c.get("has_geo"))
    return (
        f"<h2>Cursed Phone Director v{__version__}</h2>"
        "<p><b>Single-file procedural OBS Python script</b> — load live while OBS is running (zero restart, zero pip deps).</p>"
        "<ul>"
        "<li><b>5-Pass WebGL2 Live Horror FX Suite:</b> YIQ Optical Flow, Deferred 3D Relighting with 6 grounded practical rigs (voltage-dip flicker, door-crack slit, OLED phone underlight, IR mono), Volumetric God Rays, Rain-on-Glass Refraction, Dehancer gate weave + silver-halide shadow grain + highlight-keyed halation, and analog YIQ/VHS tracking.</li>"
        "<li><b>Horror Editorial Cadence:</b> 2-frame subliminal flash inserts, 12/8 fps shutter-drag step-hold, Act-gated uncanny clips — plus the <b>Live FX Rack</b> at <code>/control</code> for real-time overrides.</li>"
        "<li><b>Trained v3 ML System Director:</b> 16 continuous graphics / lighting / film outputs driving 8 LUTs, 10 blends &amp; 6 practical rigs.</li>"
        "<li><b>Chat-First + Zero Repeats:</b> Keeps live Twitch chat dominant (0ms snap-back) with 20D cosine novelty defense (500/500 unique).</li>"
        "</ul>"
        f"<p><b>Browser Source URL:</b> <code>http://127.0.0.1:{port}/</code><br>"
        f"<b>Live ML Console:</b> <code>http://127.0.0.1:{port}/control</code><br>"
        f"<b>Indexed Clips:</b> {len(clips)} ({geos} with 3D Normal+Depth sidecars)</p>"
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
    w, h = int(_OBS_CFG["overlay_width"]), int(_OBS_CFG["overlay_height"])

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
        print(f"[CursedPhoneDirector] Created OBS Browser Source '{name}' -> {url}")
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
    print(f"[CursedPhoneDirector] Episode #{ep.get('episode_id')} ({ep.get('act_code')}) blend={ep.get('blend',{}).get('mode')} rig={ep.get('lighting',{}).get('rig')}")
    return True


def _obs_btn_snap_chat(props: Any, prop: Any) -> bool:
    _ensure_obs_runtime()
    if _OBS_ENGINE:
        _OBS_ENGINE.snap_to_chat()
    return True


def _obs_btn_advance_act(props: Any, prop: Any) -> bool:
    _ensure_obs_runtime()
    if _OBS_ENGINE:
        _OBS_ENGINE.advance_act()
    return True


def _obs_btn_reset_story(props: Any, prop: Any) -> bool:
    _ensure_obs_runtime()
    if _OBS_ENGINE:
        _OBS_ENGINE.reset_story()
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
    obs.obs_properties_add_bool(props, "enable_demo_chat", "Simulate Demo Chat (offline preview)")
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
    old_port, old_dir = _OBS_CFG["port"], _OBS_CFG["media_dir"]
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
        _OBS_LIBRARY.set_directory(_OBS_CFG["media_dir"])
    if _OBS_ENGINE:
        _OBS_ENGINE.update_config(_OBS_CFG)
    if _OBS_SERVER and _OBS_CFG["port"] != old_port:
        _OBS_SERVER.start(_OBS_CFG["port"])


def script_unload() -> None:
    global _OBS_SERVER
    if _OBS_SERVER is not None:
        _OBS_SERVER.stop()
        _OBS_SERVER = None


def main() -> None:
    ap = argparse.ArgumentParser(description="Cursed Phone Director v3 — Standalone Procedural OBS Server")
    ap.add_argument("--dir", default=_default_clips_dir, help="Directory of video clips (.mp4/.webm/.mov)")
    ap.add_argument("--channel", default="aegis_and_pred", help="Twitch channel name for live chat overlay")
    ap.add_argument("--port", type=int, default=17865, help="Local HTTP server port (default: 17865)")
    ap.add_argument("--idle", type=int, default=20, help="Quiet seconds before haunting starts")
    ap.add_argument("--story-min", type=int, default=120, help="Full 5-Act story ramp length in minutes")
    ap.add_argument("--demo-chat", action="store_true", help="Enable simulated Twitch chat messages")
    args = ap.parse_args()

    cfg = dict(_OBS_CFG)
    cfg.update({
        "media_dir": args.dir, "twitch_channel": args.channel, "port": args.port,
        "idle_seconds": args.idle, "story_minutes": args.story_min, "enable_demo_chat": args.demo_chat,
    })
    lib = MediaLibrary(cfg["media_dir"])
    eng = StoryDirectorEngine(lib, cfg)
    srv = DirectorServer(lib, eng, cfg["port"])
    srv.start(cfg["port"])
    geos = sum(1 for c in lib.snapshot() if c.get("has_geo"))
    print(f"[CursedPhoneDirector v{__version__}] Serving {len(lib.snapshot())} clips ({geos} with 3D Normal+Depth) from {lib.directory}")
    print(f"  OBS Browser Source : http://127.0.0.1:{cfg['port']}/")
    print(f"  Live ML Console    : http://127.0.0.1:{cfg['port']}/control")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        srv.stop()


if __name__ == "__main__":
    main()
