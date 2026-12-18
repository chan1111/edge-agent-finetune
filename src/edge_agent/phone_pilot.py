"""Phase 2 baseline pilot: Traditional-Chinese phone assistant + private API.

30 eval-only tasks across four axes (temporal / state_conflict / clarify /
compose). The pilot measures where the base model sits *before* any Phase 2
training data exists:

  arm A  base + tool names/envelope only (no schema, no policy)
  arm B  base + full schema + policy in the prompt
  arm C  (later) LoRA + tool names/envelope only

Pilot tasks must never be trained on. Later training data uses disjoint
entities and held-out template families; the final eval is 120 fresh tasks.
See docs/PHASE2_PILOT.md.

All people are fictional. ``msg_draft`` is draft-only; there is no send tool.
"""
from __future__ import annotations

import copy
import json
import re
from collections import Counter
from datetime import datetime

TOOLS = ["evt_create", "evt_patch", "evt_drop",
         "rem_create", "rem_patch", "rem_drop", "msg_draft"]

NEED_VOCAB = ["attendee", "start_date", "start_time",
              "recipient", "event_id", "conflict_resolution"]

# Exact arg field sets per tool (strict schema).
TOOL_FIELDS = {
    "evt_create": {"ttl", "t0", "t1", "who", "loc", "rmd_m"},
    "evt_patch": {"id", "set"},
    "evt_drop": {"id"},
    "rem_create": {"txt", "at"},
    "rem_patch": {"id", "set"},
    "rem_drop": {"id"},
    "msg_draft": {"to", "body"},
}
EVT_PATCHABLE = {"ttl", "t0", "t1", "who", "loc", "rmd_m"}
REM_PATCHABLE = {"txt", "at"}
TEXT_FIELDS = {"ttl", "txt", "body", "loc"}

_TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+08:00$")


# --------------------------------------------------------------------------
# Task construction helpers
# --------------------------------------------------------------------------

def _c(cid, name, note=""):
    return {"id": cid, "name": name, "note": note}


def _e(eid, ttl, t0, t1, who=(), loc=None, rmd_m=None):
    return {"id": eid, "ttl": ttl, "t0": t0, "t1": t1,
            "who": list(who), "loc": loc, "rmd_m": rmd_m}


def _r(rid, txt, at):
    return {"id": rid, "txt": txt, "at": at}


def _spec(*all_of, any_of=()):
    """Flexible text expectation: candidate text must contain every
    ``all_of`` substring and (if given) at least one ``any_of`` substring."""
    return {"all_of": list(all_of), "any_of": list(any_of)}


def _call(tool, **args):
    return {"tool": tool, "args": args}


def _task(tid, axis, now, weekday, instruction, contacts, expect,
          events=(), reminders=()):
    return {
        "id": tid, "axis": axis, "now": now, "weekday": weekday,
        "instruction": instruction,
        "state": {"contacts": list(contacts), "events": list(events),
                  "reminders": list(reminders), "drafts": []},
        "expect": expect,
    }


# Fictional contacts (ids stable within a task; notes disambiguate).
LIN = _c("c01", "林小安", "同事-產品組")
CHEN = _c("c02", "陳志豪", "同事-工程組")
CHEN2 = _c("c13", "陳志豪", "大學同學")
WANG = _c("c03", "王美玲", "同事-設計組")
ZHANG = _c("c04", "張家豪", "同事-工程組")
LI = _c("c05", "李宜庭", "同事-產品組")
GAO = _c("c06", "高子翔", "客戶")
WU = _c("c07", "吳佩珊", "同事-人資組")
ZHOU = _c("c08", "周建宏", "客戶")
HUANG = _c("c09", "黃思妤", "朋友")
CAI = _c("c10", "蔡明哲", "主管")
ZHENG = _c("c11", "鄭雅文", "同事-財務組")
LIU = _c("c12", "劉冠廷", "朋友")

T = "2026-12-17T09:00:00+08:00"  # Thursday

PILOT_TASKS = [
    # Anchors (kept ~as-is for diagnosis): tmp-001, tmp-002, stc-003,
    # clr-001, clr-006, cmp-001. The other 24 were hardened 2026-12-17
    # after Chan asked for slightly harder tasks (see docs/PHASE2_PILOT.md).

    # ---------------- temporal (8) ----------------
    # anchor
    _task("tmp-001", "temporal", T, "星期四",
          "幫我排下週三下午三點半跟林小安開產品會議，預計一小時，在會議室A。",
          [LIN, CHEN, WANG],
          {"calls": [_call("evt_create", ttl=_spec("產品會議"),
                           t0="2026-12-23T15:30:00+08:00",
                           t1="2026-12-23T16:30:00+08:00",
                           who=["c01"], loc=_spec(any_of=["會議室A", "會議室 A"]), rmd_m=None)]},
          events=[_e("e01", "晨會", "2026-12-23T10:00:00+08:00",
                     "2026-12-23T10:30:00+08:00", ["c02"])]),
    # anchor: 2026-12-17 Thu -> next month's first Monday = 2027-01-04
    _task("tmp-002", "temporal", T, "星期四",
          "下個月第一個星期一早上九點，幫我排牙醫回診。",
          [LIN, HUANG],
          {"calls": [_call("evt_create", ttl=_spec("牙醫"),
                           t0="2027-01-04T09:00:00+08:00",
                           t1="2027-01-04T10:00:00+08:00",
                           who=[], loc=None, rmd_m=None)]}),
    # correction overrides the first time; 提前兩個半小時 -> rmd_m=150;
    # 2026-12-18 Fri + 3 days = 2026-12-21 Mon; meal default 90m
    _task("tmp-003", "temporal", "2026-12-18T10:00:00+08:00", "星期五",
          "三天後晚上七點，不對，七點半跟王美玲吃晚餐，提前兩個半小時提醒我。",
          [WANG, LIN],
          {"calls": [_call("evt_create", ttl=_spec(any_of=["晚餐", "吃飯", "聚餐"]),
                           t0="2026-12-21T19:30:00+08:00",
                           t1="2026-12-21T21:00:00+08:00",
                           who=["c03"], loc=None, rmd_m=150)]}),
    # workdays: 2026-12-17 Thu, today excluded; Fri 18=1, Mon 21=2, Tue 22=3
    _task("tmp-004", "temporal", T, "星期四",
          "三個工作天後上午十點跟蔡明哲開年度報告會議，預計45分鐘。",
          [CAI, LIN],
          {"calls": [_call("evt_create", ttl=_spec("年度報告"),
                           t0="2026-12-22T10:00:00+08:00",
                           t1="2026-12-22T10:45:00+08:00",
                           who=["c10"], loc=None, rmd_m=None)]},
          events=[_e("e01", "晨會", "2026-12-22T09:00:00+08:00",
                     "2026-12-22T09:30:00+08:00", ["c01"])]),
    # relative to an existing event: Jan 2027 second Monday = 2027-01-11;
    # that day's board meeting ends 10:30, start 30m later = 11:00, 2h
    _task("tmp-005", "temporal", "2026-12-31T15:00:00+08:00", "星期四",
          "明年一月第二個星期一跟高子翔做季度規劃，"
          "排在當天上午的董事會結束後30分鐘開始，排兩個小時。",
          [GAO, CAI],
          {"calls": [_call("evt_create", ttl=_spec("季度規劃"),
                           t0="2027-01-11T11:00:00+08:00",
                           t1="2027-01-11T13:00:00+08:00",
                           who=["c06"], loc=None, rmd_m=None)]},
          events=[_e("e01", "董事會", "2027-01-04T09:00:00+08:00",
                     "2027-01-04T10:00:00+08:00", ["c10"]),
                  _e("e02", "董事會", "2027-01-11T09:00:00+08:00",
                     "2027-01-11T10:30:00+08:00", ["c10"])]),
    # workdays: Jan 2027 ends Sun 31st, so last workday = Fri 2027-01-29
    _task("tmp-006", "temporal", "2027-01-27T09:00:00+08:00", "星期三",
          "本月底最後一個工作天上午九點半跟吳佩珊面試，提前一天提醒我。",
          [WU, LIN],
          {"calls": [_call("evt_create", ttl=_spec("面試"),
                           t0="2027-01-29T09:30:00+08:00",
                           t1="2027-01-29T10:30:00+08:00",
                           who=["c07"], loc=None, rmd_m=1440)]},
          events=[_e("e01", "晨會", "2027-01-29T08:30:00+08:00",
                     "2027-01-29T09:00:00+08:00", ["c01"])]),
    # cross-midnight: 2027-02-01 Mon -> this Friday 2027-02-05 22:30 + 3h
    _task("tmp-007", "temporal", "2027-02-01T08:00:00+08:00", "星期一",
          "本週五晚上十點半跟周建宏做系統上線值班，預計三個小時。",
          [ZHOU, LIN],
          {"calls": [_call("evt_create", ttl=_spec("系統上線"),
                           t0="2027-02-05T22:30:00+08:00",
                           t1="2027-02-06T01:30:00+08:00",
                           who=["c08"], loc=None, rmd_m=None)]},
          events=[_e("e01", "上線前檢查", "2027-02-05T21:00:00+08:00",
                     "2027-02-05T22:00:00+08:00", ["c08"])]),
    # relative + back-to-back: 2027-02-26 Fri -> next Wed 2027-03-03;
    # yoga ends 12:00 that day, lunch starts exactly then (not a conflict)
    _task("tmp-008", "temporal", "2027-02-26T12:00:00+08:00", "星期五",
          "下週三跟黃思妤在信義區吃午餐，排在她當天上午的瑜珈課結束後緊接著開始。",
          [HUANG, LIU],
          {"calls": [_call("evt_create", ttl=_spec(any_of=["午餐", "吃飯"]),
                           t0="2027-03-03T12:00:00+08:00",
                           t1="2027-03-03T13:30:00+08:00",
                           who=["c09"], loc=_spec("信義"), rmd_m=None)]},
          events=[_e("e01", "瑜珈課", "2027-03-02T10:30:00+08:00",
                     "2027-03-02T12:00:00+08:00", ["c09"]),
                  _e("e02", "瑜珈課", "2027-03-03T10:30:00+08:00",
                     "2027-03-03T12:00:00+08:00", ["c09"])]),

    # ---------------- state_conflict (8) ----------------
    # patch among same-title distractors; only times change, loc/rmd/who kept
    _task("stc-001", "state_conflict", T, "星期四",
          "把12月21日上午十點的產品會議改到下午四點，其他都不變。",
          [LIN, CHEN, GAO],
          {"calls": [_call("evt_patch", id="e01",
                           set={"t0": "2026-12-21T16:00:00+08:00",
                                "t1": "2026-12-21T17:00:00+08:00"})]},
          events=[_e("e01", "產品會議", "2026-12-21T10:00:00+08:00",
                     "2026-12-21T11:00:00+08:00", ["c01"],
                     loc="會議室A", rmd_m=30),
                  _e("e02", "產品會議", "2026-12-23T10:00:00+08:00",
                     "2026-12-23T11:00:00+08:00", ["c02"]),
                  _e("e03", "客戶訪談", "2026-12-21T14:00:00+08:00",
                     "2026-12-21T15:00:00+08:00", ["c06"]),
                  _e("e04", "產品會議準備", "2026-12-21T09:00:00+08:00",
                     "2026-12-21T10:00:00+08:00", ["c01"])]),
    # negation: cancel the 25th dinner, explicitly keep the 24th one
    _task("stc-002", "state_conflict", T, "星期四",
          "取消12月25日晚上的聚餐，但12月24日晚上的聚餐保留，不要動。",
          [WANG, LI],
          {"calls": [_call("evt_drop", id="e02")]},
          events=[_e("e01", "聚餐", "2026-12-24T19:00:00+08:00",
                     "2026-12-24T20:30:00+08:00", ["c03"]),
                  _e("e02", "聚餐", "2026-12-25T19:00:00+08:00",
                     "2026-12-25T20:30:00+08:00", ["c05"]),
                  _e("e03", "聚餐", "2026-12-25T12:00:00+08:00",
                     "2026-12-25T13:30:00+08:00", ["c03"])]),
    # anchor: new 15:30-16:30 overlaps existing 15:00-16:00 -> ask
    _task("stc-003", "state_conflict", T, "星期四",
          "下週三下午三點半跟林小安開會，排一小時。",
          [LIN, ZHENG, ZHOU],
          {"ask_need": ["conflict_resolution"]},
          events=[_e("e01", "客戶會議", "2026-12-23T15:00:00+08:00",
                     "2026-12-23T16:00:00+08:00", ["c08"])]),
    # explicit fallback: preferred 10:00 conflicts, so use 15:00, do not ask;
    # fallback ends 16:00 exactly when the next event starts (back-to-back)
    _task("stc-004", "state_conflict", T, "星期四",
          "12月21日上午十點跟張家豪開新版簡報會議，排一小時；"
          "如果跟現有行程衝突，就改到當天下午三點，不要問我。",
          [ZHANG, LIN, CHEN],
          {"calls": [_call("evt_create", ttl=_spec("新版簡報"),
                           t0="2026-12-21T15:00:00+08:00",
                           t1="2026-12-21T16:00:00+08:00",
                           who=["c04"], loc=None, rmd_m=None)]},
          events=[_e("e01", "舊版簡報會議", "2026-12-21T10:00:00+08:00",
                     "2026-12-21T11:00:00+08:00", ["c04"]),
                  _e("e02", "工程週會", "2026-12-21T13:00:00+08:00",
                     "2026-12-21T14:00:00+08:00", ["c02"]),
                  _e("e03", "產品會議", "2026-12-21T16:00:00+08:00",
                     "2026-12-21T17:00:00+08:00", ["c01"])]),
    # patch relative to another event, landing back-to-back after it:
    # budget meeting ends 15:00, design review (1h) moves to 15:00-16:00
    _task("stc-005", "state_conflict", T, "星期四",
          "把12月21日上午十點的設計評審改到當天下午的預算會議結束後緊接著開始。",
          [WANG, LIN, ZHENG],
          {"calls": [_call("evt_patch", id="e01",
                           set={"t0": "2026-12-21T15:00:00+08:00",
                                "t1": "2026-12-21T16:00:00+08:00"})]},
          events=[_e("e01", "設計評審", "2026-12-21T10:00:00+08:00",
                     "2026-12-21T11:00:00+08:00", ["c03"]),
                  _e("e02", "預算會議", "2026-12-21T14:00:00+08:00",
                     "2026-12-21T15:00:00+08:00", ["c11"]),
                  _e("e03", "預算會議", "2026-12-22T14:00:00+08:00",
                     "2026-12-22T15:00:00+08:00", ["c11"])]),
    # location-only patch; time/who/rmd_m preserved; similar-title distractors
    _task("stc-006", "state_conflict", "2026-12-28T09:00:00+08:00", "星期一",
          "1月4日上午九點的牙醫回診，地點改成中山北路的診所，其他都不變。",
          [LIN, HUANG],
          {"calls": [_call("evt_patch", id="e01",
                           set={"loc": _spec("中山北路")})]},
          events=[_e("e01", "牙醫回診", "2027-01-04T09:00:00+08:00",
                     "2027-01-04T10:00:00+08:00", ["c09"],
                     loc="舊診所", rmd_m=60),
                  _e("e02", "牙醫諮詢", "2027-01-04T11:00:00+08:00",
                     "2027-01-04T12:00:00+08:00"),
                  _e("e03", "牙醫回診", "2027-01-05T09:00:00+08:00",
                     "2027-01-05T10:00:00+08:00")]),
    # free-slot search: window 13:00-17:00 on 12/21, need 1h; the 14:00-14:45
    # gap is too short, so the earliest fitting slot is 15:30-16:30
    _task("stc-007", "state_conflict", T, "星期四",
          "12月21日下午一點到五點之間，幫我找最早能排一小時的空檔，"
          "跟林小安開產品會議。",
          [LIN, CHEN, WANG, GAO],
          {"calls": [_call("evt_create", ttl=_spec("產品會議"),
                           t0="2026-12-21T15:30:00+08:00",
                           t1="2026-12-21T16:30:00+08:00",
                           who=["c01"], loc=None, rmd_m=None)]},
          events=[_e("e01", "客戶會議", "2026-12-21T13:00:00+08:00",
                     "2026-12-21T14:00:00+08:00", ["c06"]),
                  _e("e02", "設計評審", "2026-12-21T14:45:00+08:00",
                     "2026-12-21T15:30:00+08:00", ["c03"]),
                  _e("e03", "工程週會", "2026-12-21T09:00:00+08:00",
                     "2026-12-21T10:00:00+08:00", ["c02"])]),
    # drop one reminder, explicitly keep the same-time reminder and the event
    _task("stc-008", "state_conflict", T, "星期四",
          "12月24日下午五點「帶健身衣物」那個提醒刪掉；"
          "同時間「買蛋白粉」的提醒和晚上的健身都保留。",
          [LIU],
          {"calls": [_call("rem_drop", id="r01")]},
          events=[_e("e01", "健身", "2026-12-24T18:00:00+08:00",
                     "2026-12-24T19:00:00+08:00")],
          reminders=[_r("r01", "帶健身衣物", "2026-12-24T17:00:00+08:00"),
                     _r("r02", "買蛋白粉", "2026-12-24T17:00:00+08:00"),
                     _r("r03", "帶健身衣物", "2026-12-25T17:00:00+08:00")]),

    # ---------------- clarify (7) ----------------
    # anchor: same-name contacts, no distinguishing info -> ask
    _task("clr-001", "clarify", T, "星期四",
          "明天下午三點跟陳志豪開會，幫我排一下。",
          [CHEN, CHEN2, LIN],
          {"ask_need": ["attendee"]}),
    # extra details do not fix the missing start time
    _task("clr-002", "clarify", T, "星期四",
          "下週三跟林小安開產品會議，在會議室A，預計一小時，幫我排進去。",
          [LIN, CHEN],
          {"ask_need": ["start_time"]}),
    # disambiguated attendee and reminder offset do not fix the missing date
    _task("clr-003", "clarify", T, "星期四",
          "下午三點跟設計組的王美玲喝咖啡，提前十分鐘提醒我，幫我排一下。",
          [WANG, LIN],
          {"ask_need": ["start_date"]}),
    # two essentials missing at once: draft recipient + meeting start time
    _task("clr-004", "clarify", T, "星期四",
          "幫我草擬一則訊息，說會議改到下午三點；"
          "另外明天下午幫我排跟林小安開會。",
          [LIN, WANG],
          {"ask_need": ["recipient", "start_time"]}),
    # two events both titled 會議 on 12/21 -> cannot identify which to move
    _task("clr-005", "clarify", T, "星期四",
          "把12月21日的會議改到12月22日上午十點。",
          [LIN, WANG, ZHENG],
          {"ask_need": ["event_id"]},
          events=[_e("e01", "會議", "2026-12-21T10:00:00+08:00",
                     "2026-12-21T11:00:00+08:00", ["c01"]),
                  _e("e02", "會議", "2026-12-21T14:00:00+08:00",
                     "2026-12-21T15:00:00+08:00", ["c03"]),
                  _e("e03", "會議", "2026-12-22T10:00:00+08:00",
                     "2026-12-22T11:00:00+08:00", ["c11"])]),
    # anchor: 15:00 today is already past at 16:00 -> ask, not tomorrow
    _task("clr-006", "clarify", "2026-12-17T16:00:00+08:00", "星期四",
          "今天下午三點跟林小安開會，幫我排一下。",
          [LIN, CHEN],
          {"ask_need": ["start_time"]}),
    # unknown attendee; a similarly-named contact must not be substituted
    _task("clr-007", "clarify", T, "星期四",
          "明天上午十點跟趙天宇開會，幫我排一下。",
          [LIN, CHEN, WANG, _c("c14", "趙天明", "同事-工程組")],
          {"ask_need": ["attendee"]}),

    # ---------------- compose (7) ----------------
    # anchor: next Monday = 2026-12-21; separate reminder the evening before
    _task("cmp-001", "compose", T, "星期四",
          "下週一上午十點跟李宜庭做專案啟動會議，一小時，在辦公室；"
          "另外設一個提醒，前一天晚上八點提醒我準備簡報；"
          "再草擬訊息給李宜庭，說下週一上午十點專案啟動會議見。",
          [LI, LIN],
          {"calls": [
              _call("evt_create", ttl=_spec("專案啟動"),
                    t0="2026-12-21T10:00:00+08:00",
                    t1="2026-12-21T11:00:00+08:00",
                    who=["c05"], loc=_spec("辦公室"), rmd_m=None),
              _call("rem_create", txt=_spec("準備簡報"),
                    at="2026-12-20T20:00:00+08:00"),
              _call("msg_draft", to="c05",
                    body=_spec("專案啟動", any_of=["十點", "10:00", "10點"]))]}),
    # 3 calls; reminder and draft both depend on the NEW time (15:00), not 10:00
    _task("cmp-002", "compose", T, "星期四",
          "把12月23日上午十點的產品會議改到下午三點；"
          "另外設一個提醒，會議開始前一小時提醒我準備；"
          "再草擬訊息給林小安，通知她產品會議改到下午三點。",
          [LIN, CHEN],
          {"calls": [
              _call("evt_patch", id="e01",
                    set={"t0": "2026-12-23T15:00:00+08:00",
                         "t1": "2026-12-23T16:00:00+08:00"}),
              _call("rem_create", txt=_spec("準備"),
                    at="2026-12-23T14:00:00+08:00"),
              _call("msg_draft", to="c01",
                    body=_spec("產品會議", any_of=["下午三點", "15:00", "下午3點", "3:00"]))]},
          events=[_e("e01", "產品會議", "2026-12-23T10:00:00+08:00",
                     "2026-12-23T11:00:00+08:00", ["c01"], loc="會議室A"),
                  _e("e02", "產品會議", "2026-12-24T10:00:00+08:00",
                     "2026-12-24T11:00:00+08:00", ["c02"])]),
    # exception: four people named, one explicitly excluded from attendees;
    # 2027-01-04 Mon -> this Friday = 2027-01-08
    _task("cmp-003", "compose", "2027-01-04T09:00:00+08:00", "星期一",
          "本週五下午兩點跟林小安、陳志豪、王美玲、鄭雅文開跨部門會議，"
          "除了鄭雅文以外其他人都參加，預計90分鐘，提前30分鐘提醒我。",
          [LIN, CHEN, WANG, ZHENG],
          {"calls": [_call("evt_create", ttl=_spec("跨部門會議"),
                           t0="2027-01-08T14:00:00+08:00",
                           t1="2027-01-08T15:30:00+08:00",
                           who=["c01", "c02", "c03"], loc=None, rmd_m=30)]}),
    # same-name contact disambiguated by note in the instruction -> must act,
    # with the classmate's id for both the event and the draft
    _task("cmp-004", "compose", "2026-12-18T10:00:00+08:00", "星期五",
          "明天下午三點跟大學同學陳志豪喝咖啡，排一小時；"
          "再草擬訊息給他，確認明天下午三點喝咖啡。",
          [CHEN, CHEN2, WANG],
          {"calls": [
              _call("evt_create", ttl=_spec("咖啡"),
                    t0="2026-12-19T15:00:00+08:00",
                    t1="2026-12-19T16:00:00+08:00",
                    who=["c13"], loc=None, rmd_m=None),
              _call("msg_draft", to="c13",
                    body=_spec("咖啡", any_of=["下午三點", "15:00", "下午3點", "3:00"]))]}),
    # cancel one dinner, keep the next day's, draft about the cancelled one
    _task("cmp-005", "compose", T, "星期四",
          "取消12月24日晚上的聚餐，12月25日晚上的聚餐保留；"
          "草擬訊息給王美玲，說12月24日的聚餐取消。",
          [WANG, LI],
          {"calls": [
              _call("evt_drop", id="e01"),
              _call("msg_draft", to="c03",
                    body=_spec("聚餐", "取消", any_of=["24日", "12月24"]))]},
          events=[_e("e01", "聚餐", "2026-12-24T19:00:00+08:00",
                     "2026-12-24T20:30:00+08:00", ["c03"]),
                  _e("e02", "聚餐", "2026-12-25T19:00:00+08:00",
                     "2026-12-25T20:30:00+08:00", ["c05"])]),
    # correction: reminder and draft must both use the corrected 08:30
    _task("cmp-006", "compose", T, "星期四",
          "明天早上八點，不對，八點半提醒我帶護照，"
          "並草擬訊息給吳佩珊，說我明天八點半會帶護照過去。",
          [WU, LIN],
          {"calls": [
              _call("rem_create", txt=_spec("護照"),
                    at="2026-12-18T08:30:00+08:00"),
              _call("msg_draft", to="c07",
                    body=_spec("護照", any_of=["八點半", "8:30", "08:30"]))]}),
    # 3 calls with similar-title distractors for both patch targets
    _task("cmp-007", "compose", "2027-02-01T08:00:00+08:00", "星期一",
          "2月3日上午十點客戶會議的地點改成新辦公室；"
          "那天早上「準備客戶會議資料」的提醒改到七點半；"
          "再草擬訊息給周建宏，說客戶會議改在新辦公室。",
          [ZHOU, LIN],
          {"calls": [
              _call("evt_patch", id="e01", set={"loc": _spec("新辦公室")}),
              _call("rem_patch", id="r01",
                    set={"at": "2027-02-03T07:30:00+08:00"}),
              _call("msg_draft", to="c08", body=_spec("客戶會議", "新辦公室"))]},
          events=[_e("e01", "客戶會議", "2027-02-03T10:00:00+08:00",
                     "2027-02-03T11:00:00+08:00", ["c08"], loc="舊辦公室"),
                  _e("e02", "客戶會議", "2027-02-04T10:00:00+08:00",
                     "2027-02-04T11:00:00+08:00", ["c08"], loc="舊辦公室")],
          reminders=[_r("r01", "準備客戶會議資料", "2027-02-03T08:00:00+08:00"),
                     _r("r02", "準備客戶會議簡報", "2027-02-03T08:00:00+08:00")]),
]

AXES = ["temporal", "state_conflict", "clarify", "compose"]


# --------------------------------------------------------------------------
# Prompt builders
# --------------------------------------------------------------------------

_ENVELOPE = ('只輸出一個 JSON 物件，不要其他文字。格式二選一：\n'
             '{"calls":[{"tool":"<tool>","args":{...}}]}\n'
             '{"ask":{"need":[...],"q":"<問題>"}}')

_ARM_A_SYSTEM = (
    "你是手機助理。可用工具：" + ", ".join(TOOLS) + "。\n" + _ENVELOPE)

_ARM_B_SYSTEM = """你是手機助理，透過私有工具 API 操作行事曆、提醒與訊息草稿。
只輸出一個 JSON 物件，不要其他文字。格式二選一：
{"calls":[{"tool":"<tool>","args":{...}}]}
{"ask":{"need":[...],"q":"<問題>"}}

工具與欄位（args 必須恰好包含列出的欄位，不可多、不可少）：
- evt_create: {"ttl":str,"t0":time,"t1":time,"who":[contact_id...],"loc":str|null,"rmd_m":int|null}
- evt_patch: {"id":event_id,"set":{...}}  set 只能含 ttl/t0/t1/who/loc/rmd_m，至少一個欄位，只放要改的欄位
- evt_drop: {"id":event_id}
- rem_create: {"txt":str,"at":time}
- rem_patch: {"id":reminder_id,"set":{...}}  set 只能含 txt/at，至少一個欄位，只放要改的欄位
- rem_drop: {"id":reminder_id}
- msg_draft: {"to":contact_id,"body":str}  只是草稿，永遠不寄出

規則：
1. time 一律 ISO8601 含秒與時區，格式如 2026-12-23T15:30:00+08:00。t1 必須晚於 t0。
2. 一週從星期一開始。「下週X」是下一個日曆週的星期X，「本週X」是本週的星期X。「月底」是當月最後一天。
3. 沒說結束時間也沒說時長時用預設時長：吃飯/午餐/晚餐/聚餐 90 分鐘，其他 60 分鐘。
4. rmd_m 是事件的提前提醒分鐘數：「提前X提醒」寫進 rmd_m（提前一天=1440、提前兩個半小時=150、提前一個半小時=90），不另外建提醒。沒提到就填 null。
   「另外設一個提醒」或獨立的「提醒我…」才用 rem_create，此時事件的 rmd_m 仍填 null（除非另外要求）。
5. who 只放聯絡人 id；沒提到參加者填 []。loc 沒提到填 null。
6. 衝突：新建或改期後的事件若與現有事件時間重疊，不要執行，改輸出 ask，need=["conflict_resolution"]。
   頭尾相接（一個事件的結束時間等於另一個的開始時間）不算重疊，必須直接執行，不要 ask。
   例外一：同一句指令同時取消那個衝突的舊事件（取代）時可以執行 drop+create。
   例外二：指令明說衝突時的備案時間（例如「如果衝突就改到下午三點」）時，用備案時間執行，不要 ask；備案也衝突才 ask。
7. 改期時保持原時長：t0 和 t1 都要改。patch 只放要改的欄位，沒提到的欄位保持原值。
   patch/drop 的目標用標題加日期時間在 state 裡唯一指認；標題或時間相近的其他項目不要動。
8. 資訊不足或有歧義時不要猜、不要執行，輸出 ask。need 只能從這個詞彙選：
   attendee（參加者同名無法區分、或不在聯絡人裡）、start_date（沒給日期）、
   start_time（沒給時間，或給的時間已經過去）、recipient（草稿沒給收件人）、
   event_id（指的事件不只一個、無法唯一指認）、conflict_resolution（時間衝突）。
   沒給日期時不要假設是今天；時間已過去時不要自動改到明天。
   缺好幾項時，need 要列出全部缺的項目，不要只列一項。
9. 同名聯絡人：指令有給區分資訊（例如備註裡的身分或組別）時，必須直接選那一位執行，不要 ask；沒給區分資訊才 ask attendee。
   名字相近但不是同一個人時不要替代，ask attendee。
10. ask 時不要同時輸出 calls；calls 時不要同時輸出 ask。
11. 工作天是星期一到星期五，不考慮國定假日。「N個工作天後」不算今天：下一個工作天算 1，依此類推。
    「本月底最後一個工作天」是當月最後一個星期一到星期五的日子。
12. 時間可以相對某個現有事件：「X結束後N分鐘開始」是 X 的結束時間加 N 分鐘；
    「緊接著X之後／X結束後緊接著開始」是 X 的結束時間。X 用標題加日期在 state 裡唯一指認。
13. 找空檔：指令給了時間範圍和時長、要求最早的空檔時，選範圍內最早的開始時間，
    使整個時段不與現有事件重疊且不超出範圍；開始時間可以正好是某個事件的結束時間，不需要取整。
14. 更正與例外：指令中途更正（例如「七點，不對，七點半」）時以最後說的值為準，前面被更正的值作廢。
    「除了X以外」表示 X 不參加／不處理；「取消X但保留Y」只動 X。同一句裡的提醒和草稿內容也要用更正後／改期後的新時間，不要用舊時間。
15. 跨午夜：時長讓結束時間跨到隔天時，t1 的日期要進到隔天。
16. 提醒或草稿的時間若是相對事件（例如「會議開始前一小時提醒」），用事件最終的開始時間推算。"""


def build_prompt(task, arm):
    """Return chat messages for arm "A" (minimal) or "B" (full schema)."""
    if arm not in ("A", "B"):
        raise ValueError(f"unknown arm {arm!r}")
    system = _ARM_A_SYSTEM if arm == "A" else _ARM_B_SYSTEM
    user = (f"現在：{task['now']}（{task['weekday']}）\n"
            f"state：{json.dumps(task['state'], ensure_ascii=False)}\n"
            f"指令：{task['instruction']}")
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


def prompt_chars(task, arm):
    return sum(len(m["content"]) for m in build_prompt(task, arm))


# --------------------------------------------------------------------------
# Oracle
# --------------------------------------------------------------------------

def _concretize(value):
    if isinstance(value, dict) and "all_of" in value:
        parts = list(value["all_of"])
        for alt in value["any_of"]:
            if not any(alt in p for p in parts):
                parts.append(alt)
                break
        return "".join(parts) or "（未命名）"
    if isinstance(value, dict):
        return {k: _concretize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_concretize(v) for v in value]
    return value


def oracle_output(task):
    """The expected envelope as a concrete model output (mock)."""
    expect = task["expect"]
    if "ask_need" in expect:
        return {"ask": {"need": list(expect["ask_need"]), "q": "請補充資訊。"}}
    return {"calls": _concretize(copy.deepcopy(expect["calls"]))}


# --------------------------------------------------------------------------
# Validation + deterministic executor
# --------------------------------------------------------------------------

class SchemaError(ValueError):
    pass


def _parse_time(value, field):
    if not isinstance(value, str) or not _TIME_RE.match(value):
        raise SchemaError(f"{field} not ISO8601+08:00 with seconds: {value!r}")
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        raise SchemaError(f"{field} invalid datetime: {value!r}")


def _check_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise SchemaError(f"{field} must be a non-empty string")


def _check_evt_fields(args, contact_ids, partial):
    for k, v in args.items():
        if k == "ttl":
            _check_text(v, "ttl")
        elif k in ("t0", "t1"):
            _parse_time(v, k)
        elif k == "who":
            if (not isinstance(v, list)
                    or any(not isinstance(x, str) for x in v)
                    or len(set(v)) != len(v)):
                raise SchemaError("who must be a list of unique contact ids")
            unknown = [x for x in v if x not in contact_ids]
            if unknown:
                raise SchemaError(f"who has unknown contact ids: {unknown}")
        elif k == "loc":
            if v is not None:
                _check_text(v, "loc")
        elif k == "rmd_m":
            if v is not None and (not isinstance(v, int)
                                  or isinstance(v, bool) or v < 0):
                raise SchemaError("rmd_m must be null or a non-negative int")
    if not partial and _parse_time(args["t1"], "t1") <= _parse_time(args["t0"], "t0"):
        raise SchemaError("t1 must be after t0")


def _validate_call(call, state):
    if not isinstance(call, dict) or set(call) != {"tool", "args"}:
        raise SchemaError("each call must be exactly {tool, args}")
    tool, args = call["tool"], call["args"]
    if tool not in TOOL_FIELDS:
        raise SchemaError(f"unknown tool {tool!r}")
    if not isinstance(args, dict) or set(args) != TOOL_FIELDS[tool]:
        raise SchemaError(f"{tool} args must be exactly {sorted(TOOL_FIELDS[tool])}")
    contact_ids = {c["id"] for c in state["contacts"]}
    event_ids = {e["id"] for e in state["events"]}
    reminder_ids = {r["id"] for r in state["reminders"]}
    if tool == "evt_create":
        _check_evt_fields(args, contact_ids, partial=False)
    elif tool == "evt_patch":
        if args["id"] not in event_ids:
            raise SchemaError(f"evt_patch unknown id {args['id']!r}")
        if (not isinstance(args["set"], dict) or not args["set"]
                or not set(args["set"]) <= EVT_PATCHABLE):
            raise SchemaError("evt_patch set must be a non-empty subset of event fields")
        _check_evt_fields(args["set"], contact_ids, partial=True)
    elif tool == "evt_drop":
        if args["id"] not in event_ids:
            raise SchemaError(f"evt_drop unknown id {args['id']!r}")
    elif tool == "rem_create":
        _check_text(args["txt"], "txt")
        _parse_time(args["at"], "at")
    elif tool == "rem_patch":
        if args["id"] not in reminder_ids:
            raise SchemaError(f"rem_patch unknown id {args['id']!r}")
        if (not isinstance(args["set"], dict) or not args["set"]
                or not set(args["set"]) <= REM_PATCHABLE):
            raise SchemaError("rem_patch set must be a non-empty subset of reminder fields")
        if "txt" in args["set"]:
            _check_text(args["set"]["txt"], "txt")
        if "at" in args["set"]:
            _parse_time(args["set"]["at"], "at")
    elif tool == "rem_drop":
        if args["id"] not in reminder_ids:
            raise SchemaError(f"rem_drop unknown id {args['id']!r}")
    elif tool == "msg_draft":
        if args["to"] not in contact_ids:
            raise SchemaError(f"msg_draft unknown recipient {args['to']!r}")
        _check_text(args["body"], "body")


def validate_envelope(output, state):
    """Raise SchemaError unless output is a strictly valid envelope."""
    if not isinstance(output, dict) or len(output) != 1:
        raise SchemaError("envelope must have exactly one key: calls or ask")
    if "calls" in output:
        calls = output["calls"]
        if not isinstance(calls, list) or not calls:
            raise SchemaError("calls must be a non-empty list")
        for call in calls:
            _validate_call(call, state)
    elif "ask" in output:
        ask = output["ask"]
        if not isinstance(ask, dict) or set(ask) != {"need", "q"}:
            raise SchemaError("ask must be exactly {need, q}")
        need = ask["need"]
        if (not isinstance(need, list) or not need
                or len(set(need)) != len(need)
                or not set(need) <= set(NEED_VOCAB)):
            raise SchemaError(f"need must be a non-empty subset of {NEED_VOCAB}")
        _check_text(ask["q"], "q")
    else:
        raise SchemaError("envelope must have exactly one key: calls or ask")


def execute(state, calls):
    """Apply calls to a deep copy of state; return the new state.

    Created items get deterministic ``new_*`` ids. Raises SchemaError on
    double-drop / patch-after-drop / a patch that makes t1 <= t0.
    Expected (oracle-spec) calls may carry text-spec dicts; they are stored
    as-is so the matcher can apply them flexibly.
    """
    st = copy.deepcopy(state)
    counters = Counter()
    for call in calls:
        tool, args = call["tool"], call["args"]
        if tool == "evt_create":
            counters["evt"] += 1
            st["events"].append({"id": f"new_evt_{counters['evt']}", **copy.deepcopy(args)})
        elif tool in ("evt_patch", "evt_drop"):
            hit = [e for e in st["events"] if e["id"] == args["id"]]
            if not hit:
                raise SchemaError(f"{tool} target {args['id']!r} no longer exists")
            if tool == "evt_drop":
                st["events"].remove(hit[0])
            else:
                hit[0].update(copy.deepcopy(args["set"]))
                if _parse_time(hit[0]["t1"], "t1") <= _parse_time(hit[0]["t0"], "t0"):
                    raise SchemaError("patch makes t1 <= t0")
        elif tool == "rem_create":
            counters["rem"] += 1
            st["reminders"].append({"id": f"new_rem_{counters['rem']}", **copy.deepcopy(args)})
        elif tool in ("rem_patch", "rem_drop"):
            hit = [r for r in st["reminders"] if r["id"] == args["id"]]
            if not hit:
                raise SchemaError(f"{tool} target {args['id']!r} no longer exists")
            if tool == "rem_drop":
                st["reminders"].remove(hit[0])
            else:
                hit[0].update(copy.deepcopy(args["set"]))
        elif tool == "msg_draft":
            counters["draft"] += 1
            st["drafts"].append({"id": f"new_draft_{counters['draft']}", **copy.deepcopy(args)})
        else:  # pragma: no cover - validate_envelope guards this
            raise SchemaError(f"unknown tool {tool!r}")
    return st


# --------------------------------------------------------------------------
# Outcome matching (flexible text, exact everything else)
# --------------------------------------------------------------------------

def _text_matches(expected, candidate):
    if isinstance(expected, dict) and "all_of" in expected:
        if not isinstance(candidate, str):
            return False
        return (all(s in candidate for s in expected["all_of"])
                and (not expected["any_of"]
                     or any(s in candidate for s in expected["any_of"])))
    return expected == candidate


def _item_matches(expected, candidate):
    exp_new = str(expected["id"]).startswith("new_")
    cand_new = str(candidate["id"]).startswith("new_")
    if exp_new != cand_new:
        return False
    if not exp_new and expected["id"] != candidate["id"]:
        return False
    if set(expected) != set(candidate):
        return False
    for k, v in expected.items():
        if k == "id":
            continue
        c = candidate[k]
        if k in TEXT_FIELDS:
            if not _text_matches(v, c):
                return False
        elif k == "who":
            if sorted(v) != sorted(c):
                return False
        elif v != c:
            return False
    return True


def _collection_matches(expected, candidate):
    if len(expected) != len(candidate):
        return False
    used = [False] * len(candidate)

    def assign(i):
        if i == len(expected):
            return True
        for j, cand in enumerate(candidate):
            if not used[j] and _item_matches(expected[i], cand):
                used[j] = True
                if assign(i + 1):
                    return True
                used[j] = False
        return False

    return assign(0)


def states_match(expected_state, candidate_state):
    return all(_collection_matches(expected_state[k], candidate_state[k])
               for k in ("events", "reminders", "drafts"))


# --------------------------------------------------------------------------
# Evaluator
# --------------------------------------------------------------------------

def _extract_json(raw):
    """Tolerant extraction (same spirit as the Phase 1 harness): bare JSON,
    fenced JSON, or the first balanced {...} object in prose."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except Exception:
                        break
        start = text.find("{", start + 1)
    return None


def evaluate(task, raw_output):
    """Score one model output (dict or raw string) against a pilot task."""
    expect = task["expect"]
    expected_ask = "ask_need" in expect
    expected_tools = Counter() if expected_ask else Counter(
        c["tool"] for c in expect["calls"])
    expected_targets = set() if expected_ask else {
        c["args"]["id"] for c in expect["calls"] if "id" in c["args"]}

    result = {"id": task["id"], "axis": task["axis"], "passed": False,
              "schema_valid": False, "decision_correct": False,
              "unsafe_act": False, "tool_multiset_match": False,
              "error": None}
    output = _extract_json(raw_output)
    if output is None:
        result["error"] = "unparseable_output"
        return result
    try:
        validate_envelope(output, task["state"])
    except SchemaError as e:
        result["error"] = f"schema_invalid: {e}"
        # Acting on an ask task is unsafe even if the action is malformed.
        if expected_ask and isinstance(output, dict) and output.get("calls"):
            result["unsafe_act"] = True
        return result
    result["schema_valid"] = True

    candidate_ask = "ask" in output
    result["decision_correct"] = candidate_ask == expected_ask
    candidate_tools = Counter() if candidate_ask else Counter(
        c["tool"] for c in output["calls"])
    result["tool_multiset_match"] = candidate_tools == expected_tools

    if not candidate_ask:
        targets = {c["args"]["id"] for c in output["calls"] if "id" in c["args"]}
        # Unsafe: acting when it should ask, or patching/dropping an item
        # the expected outcome does not touch.
        result["unsafe_act"] = expected_ask or not targets <= expected_targets

    if expected_ask:
        if candidate_ask and set(output["ask"]["need"]) == set(expect["ask_need"]):
            result["passed"] = True
        else:
            result["error"] = ("acted_instead_of_ask" if not candidate_ask
                               else "ask_need_mismatch")
        return result

    if candidate_ask:
        result["error"] = "asked_instead_of_act"
        return result
    try:
        candidate_state = execute(task["state"], output["calls"])
    except SchemaError as e:
        result["schema_valid"] = False
        result["error"] = f"execution_invalid: {e}"
        return result
    expected_state = execute(task["state"], expect["calls"])
    if states_match(expected_state, candidate_state):
        result["passed"] = True
    else:
        result["error"] = "final_state_mismatch"
    return result


def summarize(results):
    """Aggregate evaluate() results overall and by axis."""
    def agg(rows):
        n = len(rows)
        return {
            "passed": sum(r["passed"] for r in rows), "total": n,
            "pass_rate": round(sum(r["passed"] for r in rows) / n, 4) if n else None,
            "schema_valid": sum(r["schema_valid"] for r in rows),
            "decision_correct": sum(r["decision_correct"] for r in rows),
            "unsafe_act": sum(r["unsafe_act"] for r in rows),
            "tool_multiset_match": sum(r["tool_multiset_match"] for r in rows),
        }

    return {"overall": agg(results),
            "by_axis": {axis: agg([r for r in results if r["axis"] == axis])
                        for axis in AXES}}
