"""Task table of the two policy studies (pure python, no Isaac). Same interface as policy/scenes/scene_specs.py, filled from
the JSON named by POLICY_TASK_TABLE: {"scenes":{task:{instruction,articulated,rigid,distractors,plan,goals,...}},
"articulated":{task:{cid,usd,scale,...}},"rigid":{task:{cid,usd,label,mu}}}. Table top z=0.9 m, Franka base (-0.66,0,1.007).
"""

import json, os

TABLE_Z = 0.9
BASE = (-0.66, 0.0, 1.007)
_T = json.load(open(os.environ["POLICY_TASK_TABLE"]))
SCENES = _T["scenes"]
ARTICULATED = _T["articulated"]
RIGID = _T["rigid"]
DISTRACTOR_KEYS = []
HANDLE_GEOM = {}
_USD = {str(v["cid"]): v["usd"] for v in RIGID.values()}


def asset_usd(cid):
    return _USD[str(cid)]
