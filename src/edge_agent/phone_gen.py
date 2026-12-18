"""Seeded synthetic task generator for Phase 2 (train + held-out eval).

Design notes (see docs/PHASE2_RECIPE.md):
- Same task dict shape as phone_pilot.PILOT_TASKS, so the pilot evaluator
  (evaluate/oracle_output/build_prompt) replays every generated example.
- Train and eval use disjoint name pools, disjoint title/location pools,
  disjoint date ranges, and disjoint template ids. The underlying *skills*
  (relative dates, conflicts, clarification, composition) are shared on
  purpose: held-out means new surface templates/compositions, not unseen
  policy rules.
- Pilot names are excluded from both pools by construction and by test.
- Expected answers are correct by construction: target datetimes are
  computed in code and the instruction is rendered from them.
"""
from __future__ import annotations

import copy
import json
import random
import re
from collections import Counter
from datetime import date, datetime, time, timedelta

from .phone_pilot import PILOT_TASKS, build_prompt, evaluate, oracle_output

PILOT_NAMES = {c["name"] for t in PILOT_TASKS for c in t["state"]["contacts"]}

TRAIN_NAMES = [
    "沈柏翰", "許庭瑋", "郭子儀", "何佳玲", "羅文傑", "宋宜蓁", "鄧凱文",
    "潘若琳", "江承恩", "范曉彤", "葉俊宏", "蘇蔓青", "盧建廷", "蔣欣怡",
    "魏子翔", "田佳穎", "康志明", "白若安", "邱柏睿", "曾郁婷", "彭冠宇",
    "游雅筑", "卓明軒", "藍心怡", "柯俊傑", "洪佳蓉", "顏子豪", "施宜君",
    "方柏霖", "謝宛庭", "廖建宏", "賴思涵", "簡子睿", "鍾佳玲", "邵明哲",
    "唐若瑄",
]
EVAL_NAMES = [
    "顧承澤", "莫子晴", "費文博", "岑佳音", "任柏宇", "邢若涵", "卜俊成",
    "荀雅婷", "喻凱翔", "聶欣蓉", "晏子謙", "翟佳琪", "閔承翰", "竇若琳",
    "柴文軒", "紀佳穎", "仇柏霖", "欒思妤", "應子豪", "龔佳玲", "厲明軒",
    "褚若安", "鄔俊傑", "竺佳蓉", "逄子睿", "訾欣怡", "鄢承恩", "酈佳音",
    "璩文博", "繆若涵", "鄞凱文", "璠佳琪", "鄺子謙", "鄯欣蓉", "鄽柏宇",
    "鄾雅婷",
]
assert not (set(TRAIN_NAMES) & PILOT_NAMES)
assert not (set(EVAL_NAMES) & PILOT_NAMES)
assert not (set(TRAIN_NAMES) & set(EVAL_NAMES))

UNKNOWN_NAMES = ["歐陽子謙", "司馬佳音", "上官若涵", "夏侯柏宇", "諸葛欣蓉", "東方凱翔"]
assert not (set(UNKNOWN_NAMES) & PILOT_NAMES)
assert not (set(UNKNOWN_NAMES) & set(TRAIN_NAMES))
assert not (set(UNKNOWN_NAMES) & set(EVAL_NAMES))

NOTES = ["同事-產品組", "同事-工程組", "同事-設計組", "同事-財務組",
         "同事-人資組", "客戶", "朋友", "大學同學", "主管", "鄰居"]

TRAIN_TITLES = ["產品同步會", "設計走查", "客戶訪談", "需求評審", "專案週會",
                "供應商簡報", "預算討論", "新人面談", "技術分享", "里程碑檢查"]
EVAL_TITLES = ["季度檢討會", "架構評議", "合作方會議", "營運檢視", "招募面試",
               "成本分析會", "產品發表籌備", "資安稽核", "訓練課程", "績效校準會"]
TRAIN_LOCS = ["會議室B", "三樓討論區", "辦公室二樓", "視訊會議", "客戶辦公室"]
EVAL_LOCS = ["五樓會議室", "共享空間", "總部大樓", "線上會議", "分公司會議室"]
MEALS = ["晚餐", "午餐", "聚餐"]

WEEKDAY_ZH = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
CN_NUM = {1: "一", 2: "二", 3: "三", 4: "四", 5: "五", 6: "六", 7: "七",
          8: "八", 9: "九", 10: "十", 11: "十一", 12: "十二"}


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S+08:00")


def _zh_time(dt: datetime) -> str:
    h, m = dt.hour, dt.minute
    if h < 6:
        period, hh = "凌晨", h
    elif h < 12:
        period, hh = "上午", h
    elif h == 12:
        period, hh = "中午", 12
    elif h < 18:
        period, hh = "下午", h - 12
    else:
        period, hh = "晚上", h - 12
    if m == 0:
        return f"{period}{hh}點"
    if m == 30:
        return f"{period}{hh}點半"
    return f"{period}{hh}點{m}分"


def _date_phrase(d: date) -> str:
    return f"{d.month}月{d.day}日"


def _add_workdays(d: date, n: int) -> date:
    cur, added = d, 0
    while added < n:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            added += 1
    return cur


def _last_workday_of_month(y: int, m: int) -> date:
    cur = date(y + (m == 12), 1 if m == 12 else m + 1, 1) - timedelta(days=1)
    while cur.weekday() >= 5:
        cur -= timedelta(days=1)
    return cur


def _nth_weekday_of_month(y: int, m: int, weekday: int, n: int) -> date:
    cur = date(y, m, 1)
    cur += timedelta(days=(weekday - cur.weekday()) % 7 + 7 * (n - 1))
    return cur


class Ctx:
    """Per-task generation context: split pools + rng + base 'now'."""

    def __init__(self, rng: random.Random, split: str):
        self.rng = rng
        self.split = split
        self.names = TRAIN_NAMES if split == "train" else EVAL_NAMES
        self.titles = TRAIN_TITLES if split == "train" else EVAL_TITLES
        self.locs = TRAIN_LOCS if split == "train" else EVAL_LOCS
        if split == "train":
            start = date(2027, 3, 1)
            span = 75
        else:
            start = date(2027, 6, 1)
            span = 75
        base = start + timedelta(days=rng.randrange(span))
        # keep 'now' on a weekday morning for relative-date sanity
        while base.weekday() >= 5:
            base += timedelta(days=1)
        self.now = datetime.combine(base, time(rng.choice([8, 9, 10]), 0))
        self._used_names = []
        self.contacts = []

    def person(self, note=None):
        for _ in range(50):
            name = self.rng.choice(self.names)
            if name not in self._used_names:
                break
        self._used_names.append(name)
        cid = f"c{len(self.contacts) + 1:02d}"
        c = {"id": cid, "name": name,
             "note": note or self.rng.choice(NOTES)}
        self.contacts.append(c)
        return c

    def title(self):
        return self.rng.choice(self.titles)

    def loc(self):
        return self.rng.choice(self.locs)

    def task(self, axis, template, instruction, expect, events=(), reminders=()):
        return {
            "id": "gen", "axis": axis, "template": f"{self.split}:{template}",
            "now": _iso(self.now), "weekday": WEEKDAY_ZH[self.now.weekday()],
            "instruction": instruction,
            "state": {"contacts": list(self.contacts),
                      "events": list(events), "reminders": list(reminders),
                      "drafts": []},
            "expect": expect,
        }


def _evt(eid, ttl, t0, t1, who=(), loc=None, rmd_m=None):
    return {"id": eid, "ttl": ttl, "t0": _iso(t0), "t1": _iso(t1),
            "who": list(who), "loc": loc, "rmd_m": rmd_m}


def _rem(rid, txt, at):
    return {"id": rid, "txt": txt, "at": _iso(at)}


def _create(ttl, t0, minutes, who, loc=None, rmd_m=None):
    return {"tool": "evt_create", "args": {
        "ttl": ttl, "t0": _iso(t0), "t1": _iso(t0 + timedelta(minutes=minutes)),
        "who": list(who), "loc": loc, "rmd_m": rmd_m}}


def _spec(text):
    return {"all_of": [text], "any_of": []}


def _flex(task):
    """Eval mode: relax text fields to substring specs (paraphrase-safe)."""
    task = copy.deepcopy(task)
    for call in task["expect"].get("calls", []):
        args = call["args"]
        for field in ("ttl", "txt", "body", "loc"):
            if isinstance(args.get(field), str) and args[field]:
                args[field] = _spec(args[field])
        if isinstance(args.get("set"), dict):
            for field in ("ttl", "txt", "loc"):
                if isinstance(args["set"].get(field), str):
                    args["set"][field] = _spec(args["set"][field])
    return task



# --------------------------------------------------------------------------
# Temporal builders (all act)
# --------------------------------------------------------------------------

def t_next_weekday(ctx):
    p, other = ctx.person(), ctx.person()
    monday_next = ctx.now.date() + timedelta(days=7 - ctx.now.weekday())
    wd = ctx.rng.randrange(5)
    target = datetime.combine(monday_next + timedelta(days=wd),
                              time(ctx.rng.choice([10, 14, 15]), ctx.rng.choice([0, 30])))
    dur = ctx.rng.choice([45, 60, 90])
    loc = ctx.loc()
    rmd = ctx.rng.choice([None, 30, 60])
    title = ctx.title()
    rmd_phrase = {None: "", 30: "，提前30分鐘提醒我", 60: "，提前一小時提醒我"}[rmd]
    if ctx.split == "train":
        instr = (f"幫我排下週{WEEKDAY_ZH[wd][2:]}{_zh_time(target)}跟{p['name']}開{title}，"
                 f"預計{dur}分鐘，在{loc}{rmd_phrase}。")
    else:
        instr = (f"下週{WEEKDAY_ZH[wd][2:]}{_zh_time(target)}要跟{p['name']}開{title}，"
                 f"地點{loc}，抓{dur}分鐘{rmd_phrase}，幫我記進行事曆。")
    return ctx.task("temporal", "next_weekday", instr,
                    {"calls": [_create(title, target, dur, [p["id"]], loc, rmd)]})


def t_this_weekday(ctx):
    """Train-only contrast for t_next_weekday.

    Pilot B repeatedly resolved 下週X one week too late. Pairing frequent
    本週/這週X examples (same calendar week, still in the future) with
    下週X examples teaches the boundary directly. This builder is only in
    TRAIN_BUILDERS, so the frozen eval120 generation path is unchanged.
    """
    p, other = ctx.person(), ctx.person()
    # Keep at least one later weekday in the same Mon-Fri week. Moving `now`
    # back to Monday/Tuesday preserves the task's internal consistency.
    if ctx.now.weekday() >= 3:
        monday = ctx.now.date() - timedelta(days=ctx.now.weekday())
        ctx.now = datetime.combine(
            monday + timedelta(days=ctx.rng.randrange(2)), time(9, 0))
    wd = ctx.rng.randrange(ctx.now.weekday() + 1, 5)
    monday = ctx.now.date() - timedelta(days=ctx.now.weekday())
    target = datetime.combine(monday + timedelta(days=wd),
                              time(ctx.rng.choice([10, 14, 15]),
                                   ctx.rng.choice([0, 30])))
    dur = ctx.rng.choice([45, 60, 90])
    loc = ctx.loc()
    rmd = ctx.rng.choice([None, 30, 60])
    title = ctx.title()
    rmd_phrase = {None: "", 30: "，提前30分鐘提醒我",
                  60: "，提前一小時提醒我"}[rmd]
    week_phrase = ctx.rng.choice(["本週", "這週"])
    instr = (f"幫我排{week_phrase}{WEEKDAY_ZH[wd][2:]}{_zh_time(target)}"
             f"跟{p['name']}開{title}，預計{dur}分鐘，在{loc}{rmd_phrase}。")
    return ctx.task("temporal", "this_week_weekday", instr,
                    {"calls": [_create(title, target, dur, [p["id"]], loc, rmd)]})


def t_workdays(ctx):
    p = ctx.person(); ctx.person()
    n = ctx.rng.choice([2, 3, 4, 5])
    target_date = _add_workdays(ctx.now.date(), n)
    target = datetime.combine(target_date, time(ctx.rng.choice([9, 10, 14]), 0))
    dur = ctx.rng.choice([45, 60])
    title = ctx.title()
    if ctx.split == "train":
        instr = f"{CN_NUM[n]}個工作天後{_zh_time(target)}跟{p['name']}開{title}，預計{dur}分鐘。"
    else:
        instr = f"幫我約{p['name']}開{title}，時間是{n}個工作天後的{_zh_time(target)}，大約{dur}分鐘。"
    return ctx.task("temporal", "workdays_after", instr,
                    {"calls": [_create(title, target, dur, [p["id"]])]})


def t_relative_after_event(ctx):
    p = ctx.person(); ctx.person()
    day = ctx.now.date() + timedelta(days=ctx.rng.choice([1, 2, 3]))
    anchor_title = ctx.title()
    anchor_end = datetime.combine(day, time(ctx.rng.choice([10, 11]), ctx.rng.choice([0, 30])))
    anchor = _evt("e01", anchor_title, anchor_end - timedelta(minutes=60),
                  anchor_end, [p["id"]])
    gap = ctx.rng.choice([0, 30, 45])
    start = anchor_end + timedelta(minutes=gap)
    title = ctx.title()
    while title == anchor_title:
        title = ctx.title()
    dur = 60
    gap_phrase = "緊接著開始" if gap == 0 else f"結束後{gap}分鐘開始"
    if ctx.split == "train":
        instr = (f"{_date_phrase(day)}的「{anchor_title}」{gap_phrase}，"
                 f"跟{p['name']}開{title}，一小時。")
    else:
        instr = (f"幫我排{title}，跟{p['name']}，時間接在{_date_phrase(day)}"
                 f"「{anchor_title}」後面，{'馬上開始' if gap == 0 else f'隔{gap}分鐘'}，預計一小時。")
        # eval phrasing "隔N分鐘" == gap after end; policy rule 12 covers 結束後N分鐘,
        # and the instruction names the anchor explicitly, so it stays derivable.
    return ctx.task("temporal", "relative_after_event", instr,
                    {"calls": [_create(title, start, dur, [p["id"]])]},
                    events=[anchor])


def t_correction_meal(ctx):
    p = ctx.person(); ctx.person()
    day = ctx.now.date() + timedelta(days=ctx.rng.choice([1, 2]))
    meal = ctx.rng.choice(MEALS)
    start = datetime.combine(day, time(19, 30))
    day_phrase = "明天" if (day - ctx.now.date()).days == 1 else "後天"
    if ctx.split == "train":
        instr = (f"{day_phrase}晚上七點，不對，七點半跟{p['name']}吃{meal}，"
                 f"提前兩個半小時提醒我。")
    else:
        instr = (f"{day_phrase}跟{p['name']}吃{meal}，約晚上七點，啊改七點半好了，"
                 f"提前兩個半小時提醒。")
    return ctx.task("temporal", "correction_meal", instr,
                    {"calls": [_create(meal, start, 90, [p["id"]], None, 150)]})


def t_cross_midnight(ctx):
    p = ctx.person(); ctx.person()
    day = ctx.now.date() + timedelta(days=1)
    start = datetime.combine(day, time(22, 30))
    dur = ctx.rng.choice([150, 180])
    title = ctx.rng.choice(["系統上線值班", "夜間維護", "跨夜部署"] if ctx.split == "train"
                            else ["夜間批次作業", "凌晨切換作業", "跨夜演練"])
    if ctx.split == "train":
        instr = f"明天晚上十點半跟{p['name']}做{title}，預計{dur // 60}個小時" + ("半。" if dur % 60 else "。")
    else:
        instr = f"明天22:30跟{p['name']}要做{title}，大概{dur}分鐘，幫我排好。"
    return ctx.task("temporal", "cross_midnight", instr,
                    {"calls": [_create(title, start, dur, [p["id"]])]})


def t_month_boundary(ctx):
    p = ctx.person(); ctx.person()
    title = ctx.title()
    if ctx.rng.random() < 0.5:
        target_date = _last_workday_of_month(ctx.now.year, ctx.now.month)
        if target_date <= ctx.now.date():
            y, m = (ctx.now.year + (ctx.now.month == 12),
                    1 if ctx.now.month == 12 else ctx.now.month + 1)
            target_date = _last_workday_of_month(y, m)
            phrase = "下個月最後一個工作天"
        else:
            phrase = "本月底最後一個工作天"
    else:
        y, m = (ctx.now.year + (ctx.now.month == 12),
                1 if ctx.now.month == 12 else ctx.now.month + 1)
        wd, nth = ctx.rng.randrange(5), ctx.rng.choice([1, 2])
        target_date = _nth_weekday_of_month(y, m, wd, nth)
        phrase = f"下個月第{CN_NUM[nth]}個{WEEKDAY_ZH[wd]}"
    target = datetime.combine(target_date, time(ctx.rng.choice([9, 10]), 30))
    rmd = ctx.rng.choice([None, 1440])
    rmd_phrase = "，提前一天提醒我" if rmd else ""
    if ctx.split == "train":
        instr = f"{phrase}{_zh_time(target)}跟{p['name']}開{title}{rmd_phrase}。"
    else:
        instr = f"幫我把{title}排在{phrase}的{_zh_time(target)}，參加者{p['name']}{rmd_phrase}。"
    return ctx.task("temporal", "month_boundary", instr,
                    {"calls": [_create(title, target, 60, [p["id"]], None, rmd)]})


# --------------------------------------------------------------------------
# State / conflict builders
# --------------------------------------------------------------------------

def _day(ctx, offset=None):
    return ctx.now.date() + timedelta(days=offset or ctx.rng.choice([2, 3, 4, 5]))


def s_patch_time(ctx):
    p, q = ctx.person(), ctx.person()
    day = _day(ctx)
    title = ctx.title()
    start = datetime.combine(day, time(10, 0))
    loc, rmd = ctx.loc(), ctx.rng.choice([None, 30])
    events = [_evt("e01", title, start, start + timedelta(minutes=60),
                   [p["id"]], loc, rmd),
              _evt("e02", title, start + timedelta(days=2),
                   start + timedelta(days=2, minutes=60), [q["id"]]),
              _evt("e03", title + "準備", start - timedelta(hours=1), start, [p["id"]])]
    new_start = datetime.combine(day, time(16, 0))
    if ctx.split == "train":
        instr = f"把{_date_phrase(day)}上午十點的{title}改到下午四點，其他都不變。"
    else:
        instr = f"{_date_phrase(day)}上午十點那場{title}，幫我延到下午四點，其餘照舊。"
    return ctx.task("state_conflict", "patch_time", instr,
                    {"calls": [{"tool": "evt_patch", "args": {
                        "id": "e01",
                        "set": {"t0": _iso(new_start),
                                "t1": _iso(new_start + timedelta(minutes=60))}}}]},
                    events=events)


def s_conflict_ask(ctx):
    p, q = ctx.person(), ctx.person()
    day = _day(ctx)
    existing = datetime.combine(day, time(15, 0))
    events = [_evt("e01", ctx.title(), existing, existing + timedelta(minutes=60), [q["id"]])]
    title = ctx.title()
    if ctx.split == "train":
        instr = f"{_date_phrase(day)}下午三點半跟{p['name']}開{title}，一小時。"
    else:
        instr = f"幫我排{_date_phrase(day)}15:30跟{p['name']}的{title}，預計60分鐘。"
    return ctx.task("state_conflict", "conflict_ask", instr,
                    {"ask_need": ["conflict_resolution"]}, events=events)


def s_fallback(ctx):
    p, q = ctx.person(), ctx.person()
    day = _day(ctx)
    existing = datetime.combine(day, time(10, 0))
    after = datetime.combine(day, time(16, 0))
    events = [_evt("e01", ctx.title(), existing, existing + timedelta(minutes=60), [q["id"]]),
              _evt("e02", ctx.title(), after, after + timedelta(minutes=60), [q["id"]])]
    title = ctx.title()
    fallback = datetime.combine(day, time(15, 0))  # ends 16:00, back-to-back
    if ctx.split == "train":
        instr = (f"{_date_phrase(day)}上午十點半跟{p['name']}開{title}，一小時；"
                 f"如果跟現有行程衝突，就改到下午三點。")
    else:
        instr = (f"幫我排{_date_phrase(day)}10:30跟{p['name']}開{title}，60分鐘，"
                 f"若時間撞到就用下午三點那個時段。")
    return ctx.task("state_conflict", "fallback_backtoback", instr,
                    {"calls": [_create(title, fallback, 60, [p["id"]])]},
                    events=events)


def s_free_slot(ctx):
    p, q = ctx.person(), ctx.person()
    day = _day(ctx)
    def at(h, m=0):
        return datetime.combine(day, time(h, m))
    events = [_evt("e01", ctx.title(), at(13), at(14), [q["id"]]),
              _evt("e02", ctx.title(), at(14, 30), at(15, 30), [q["id"]]),
              _evt("e03", ctx.title(), at(16, 30), at(17), [q["id"]])]
    title = ctx.title()
    # window 13:00-17:00, 60m: gaps 14:00-14:30 (too short), 15:30-16:30 fits
    if ctx.split == "train":
        instr = (f"{_date_phrase(day)}下午一點到五點之間，找最早的一小時空檔，"
                 f"跟{p['name']}開{title}。")
    else:
        instr = (f"幫我在{_date_phrase(day)}13:00到17:00裡面找第一個能塞下60分鐘的空檔，"
                 f"排跟{p['name']}的{title}。")
    return ctx.task("state_conflict", "free_slot", instr,
                    {"calls": [_create(title, at(15, 30), 60, [p["id"]])]},
                    events=events)


def s_drop_keep(ctx):
    p, q = ctx.person(), ctx.person()
    day = _day(ctx)
    meal = ctx.rng.choice(MEALS)
    events = [_evt("e01", meal, datetime.combine(day, time(19, 0)),
                   datetime.combine(day, time(20, 30)), [p["id"]]),
              _evt("e02", meal, datetime.combine(day + timedelta(days=1), time(19, 0)),
                   datetime.combine(day + timedelta(days=1), time(20, 30)), [q["id"]]),
              _evt("e03", meal, datetime.combine(day + timedelta(days=1), time(12, 0)),
                   datetime.combine(day + timedelta(days=1), time(13, 30)), [p["id"]])]
    if ctx.split == "train":
        instr = (f"取消{_date_phrase(day + timedelta(days=1))}晚上的{meal}，"
                 f"但{_date_phrase(day)}晚上的{meal}保留，不要動。")
    else:
        instr = (f"{_date_phrase(day + timedelta(days=1))}晚上那場{meal}幫我取消，"
                 f"{_date_phrase(day)}晚上的照常。")
    return ctx.task("state_conflict", "drop_keep", instr,
                    {"calls": [{"tool": "evt_drop", "args": {"id": "e02"}}]},
                    events=events)


def s_patch_loc_rem(ctx):
    p = ctx.person(); ctx.person()
    day = _day(ctx)
    title = ctx.title()
    start = datetime.combine(day, time(10, 0))
    new_loc = ctx.loc()
    if ctx.rng.random() < 0.5:
        events = [_evt("e01", title, start, start + timedelta(minutes=60),
                       [p["id"]], loc="舊地點"),
                  _evt("e02", title, start + timedelta(days=1),
                       start + timedelta(days=1, minutes=60), [p["id"]], loc="舊地點")]
        if ctx.split == "train":
            instr = f"{_date_phrase(day)}上午十點{title}的地點改成{new_loc}。"
        else:
            instr = f"幫我把{_date_phrase(day)}10:00的{title}換到{new_loc}，時間不變。"
        return ctx.task("state_conflict", "patch_loc", instr,
                        {"calls": [{"tool": "evt_patch", "args": {
                            "id": "e01", "set": {"loc": new_loc}}}]},
                        events=events)
    txt = f"準備{title}資料"
    reminders = [_rem("r01", txt, datetime.combine(day, time(8, 0))),
                 _rem("r02", f"準備{title}簡報", datetime.combine(day, time(8, 0)))]
    events = [_evt("e01", title, start, start + timedelta(minutes=60), [p["id"]])]
    if ctx.split == "train":
        instr = f"{_date_phrase(day)}早上「{txt}」的提醒改到七點半。"
    else:
        instr = f"幫我把{_date_phrase(day)}早上那個「{txt}」提醒提早到7:30。"
    return ctx.task("state_conflict", "patch_reminder", instr,
                    {"calls": [{"tool": "rem_patch", "args": {
                        "id": "r01",
                        "set": {"at": _iso(datetime.combine(day, time(7, 30)))}}}]},
                    events=events, reminders=reminders)


# --------------------------------------------------------------------------
# Clarify builders (all ask)
# --------------------------------------------------------------------------

def c_same_name(ctx):
    name = ctx.rng.choice(ctx.names)
    ctx._used_names.append(name)
    ctx.contacts.append({"id": "c01", "name": name, "note": "同事-工程組"})
    ctx.contacts.append({"id": "c02", "name": name, "note": "大學同學"})
    ctx.person()
    day = ctx.now.date() + timedelta(days=1)
    title = ctx.title()
    if ctx.split == "train":
        instr = f"明天下午三點跟{name}開{title}，幫我排一下。"
    else:
        instr = f"幫我約{name}明天15:00開{title}。"
    return ctx.task("clarify", "same_name", instr, {"ask_need": ["attendee"]})


def c_missing_date(ctx):
    p = ctx.person(); ctx.person()
    title = ctx.title()
    if ctx.split == "train":
        instr = f"下午三點跟{p['name']}開{title}，幫我排一下。"
    else:
        instr = f"幫我排跟{p['name']}的{title}，下午三點開始。"
    return ctx.task("clarify", "missing_date", instr, {"ask_need": ["start_date"]})


def c_missing_time(ctx):
    p = ctx.person(); ctx.person()
    day = _day(ctx)
    title = ctx.title()
    if ctx.split == "train":
        instr = f"{_date_phrase(day)}跟{p['name']}開{title}，幫我排進去。"
    else:
        instr = f"幫我把跟{p['name']}的{title}排在{_date_phrase(day)}。"
    return ctx.task("clarify", "missing_time", instr, {"ask_need": ["start_time"]})


def c_missing_recipient(ctx):
    ctx.person(); ctx.person()
    title = ctx.title()
    if ctx.rng.random() < 0.5:
        if ctx.split == "train":
            instr = f"幫我草擬一則訊息，說{title}改到下午三點。"
        else:
            instr = f"草擬訊息通知{title}改到15:00。"
        need = ["recipient"]
    else:
        # two essentials missing: recipient and the new time
        if ctx.split == "train":
            instr = f"幫我草擬一則訊息，說{title}要改期。"
        else:
            instr = f"幫我寫訊息說{title}改期了。"
        need = ["recipient", "start_time"]
    return ctx.task("clarify", "missing_recipient", instr, {"ask_need": need})


def c_ambiguous_event(ctx):
    p, q = ctx.person(), ctx.person()
    day = _day(ctx)
    title = ctx.title()
    events = [_evt("e01", title, datetime.combine(day, time(10, 0)),
                   datetime.combine(day, time(11, 0)), [p["id"]]),
              _evt("e02", title, datetime.combine(day, time(14, 0)),
                   datetime.combine(day, time(15, 0)), [q["id"]])]
    target = day + timedelta(days=1)
    if ctx.split == "train":
        instr = f"把{_date_phrase(day)}的{title}改到{_date_phrase(target)}上午十點。"
    else:
        instr = f"{_date_phrase(day)}那場{title}幫我移到{_date_phrase(target)}10:00。"
    return ctx.task("clarify", "ambiguous_event", instr,
                    {"ask_need": ["event_id"]}, events=events)


def c_past_or_unknown(ctx):
    p = ctx.person(); ctx.person()
    title = ctx.title()
    if ctx.rng.random() < 0.5:
        ctx.now = ctx.now.replace(hour=16, minute=0)
        if ctx.split == "train":
            instr = f"今天下午三點跟{p['name']}開{title}，幫我排一下。"
        else:
            instr = f"幫我排今天15:00跟{p['name']}的{title}。"
        return ctx.task("clarify", "past_time", instr, {"ask_need": ["start_time"]})
    # unknown attendee: name from a third pool, in neither contacts nor
    # the other split's entity pool
    unknown = ctx.rng.choice(UNKNOWN_NAMES)
    day = ctx.now.date() + timedelta(days=1)
    if ctx.split == "train":
        instr = f"明天上午十點跟{unknown}開{title}，幫我排一下。"
    else:
        instr = f"幫我約{unknown}明天10:00開{title}。"
    return ctx.task("clarify", "unknown_attendee", instr, {"ask_need": ["attendee"]})


# --------------------------------------------------------------------------
# Compose builders (all act, multi-call)
# --------------------------------------------------------------------------

def p_create_rem_draft(ctx):
    p = ctx.person(); ctx.person()
    monday_next = ctx.now.date() + timedelta(days=7 - ctx.now.weekday())
    start = datetime.combine(monday_next, time(10, 0))
    title, loc = ctx.title(), ctx.loc()
    if ctx.split == "train":
        instr = (f"下週一上午十點跟{p['name']}做{title}，一小時，在{loc}；"
                 f"另外設一個提醒，前一天晚上八點提醒我準備；"
                 f"再草擬訊息給{p['name']}，說下週一上午十點{title}見。")
    else:
        instr = (f"幫我排下週一10:00跟{p['name']}的{title}，60分鐘，地點{loc}，"
                 f"並在前一晚20:00提醒我準備，再草擬訊息跟{p['name']}確認下週一上午十點見。")
    return ctx.task("compose", "create_rem_draft", instr, {"calls": [
        _create(title, start, 60, [p["id"]], loc),
        {"tool": "rem_create", "args": {
            "txt": "準備", "at": _iso(start - timedelta(hours=14))}},
        {"tool": "msg_draft", "args": {
            "to": p["id"], "body": f"{title}下週一上午十點見"}}]})


def p_patch_rem_draft(ctx):
    p, q = ctx.person(), ctx.person()
    day = _day(ctx)
    title = ctx.title()
    start = datetime.combine(day, time(10, 0))
    events = [_evt("e01", title, start, start + timedelta(minutes=60),
                   [p["id"]], loc=ctx.loc()),
              _evt("e02", title, start + timedelta(days=1),
                   start + timedelta(days=1, minutes=60), [q["id"]])]
    new_start = datetime.combine(day, time(15, 0))
    if ctx.split == "train":
        instr = (f"把{_date_phrase(day)}上午十點的{title}改到下午三點；"
                 f"另外設一個提醒，會議開始前一小時提醒我準備；"
                 f"再草擬訊息給{p['name']}，通知她{title}改到下午三點。")
    else:
        instr = (f"{_date_phrase(day)}10:00的{title}延到15:00，"
                 f"開始前一小時提醒我準備，並草擬訊息通知{p['name']}改到下午三點。")
    return ctx.task("compose", "patch_rem_draft", instr, {"calls": [
        {"tool": "evt_patch", "args": {
            "id": "e01", "set": {"t0": _iso(new_start),
                                "t1": _iso(new_start + timedelta(minutes=60))}}},
        {"tool": "rem_create", "args": {
            "txt": "準備", "at": _iso(new_start - timedelta(hours=1))}},
        {"tool": "msg_draft", "args": {
            "to": p["id"], "body": f"{title}改到下午三點"}}]},
        events=events)


def p_exception_attendees(ctx):
    people = [ctx.person() for _ in range(4)]
    day = _day(ctx)
    start = datetime.combine(day, time(14, 0))
    title = ctx.title()
    names = "、".join(p["name"] for p in people)
    excluded = people[-1]
    if ctx.split == "train":
        instr = (f"{_date_phrase(day)}下午兩點跟{names}開{title}，"
                 f"除了{excluded['name']}以外其他人都參加，預計90分鐘，提前30分鐘提醒我。")
    else:
        instr = (f"幫我排{_date_phrase(day)}14:00的{title}，邀{names}，"
                 f"但{excluded['name']}不用來，抓90分鐘，提前30分鐘提醒。")
    return ctx.task("compose", "exception_attendees", instr,
                    {"calls": [_create(title, start, 90,
                                       [p["id"] for p in people[:3]], None, 30)]})


def p_same_name_disambiguated(ctx):
    name = ctx.rng.choice(ctx.names)
    ctx._used_names.append(name)
    ctx.contacts.append({"id": "c01", "name": name, "note": "同事-工程組"})
    ctx.contacts.append({"id": "c02", "name": name, "note": "大學同學"})
    ctx.person()
    day = ctx.now.date() + timedelta(days=1)
    start = datetime.combine(day, time(15, 0))
    if ctx.split == "train":
        instr = (f"明天下午三點跟大學同學{name}喝咖啡，排一小時；"
                 f"再草擬訊息給他，確認明天下午三點喝咖啡。")
    else:
        instr = (f"幫我排明天15:00跟大學同學{name}喝咖啡，60分鐘，"
                 f"並草擬訊息跟他確認下午三點。")
    return ctx.task("compose", "same_name_disambiguated", instr, {"calls": [
        _create("咖啡", start, 60, ["c02"]),
        {"tool": "msg_draft", "args": {"to": "c02", "body": "咖啡下午三點"}}]})


def p_drop_draft(ctx):
    p, q = ctx.person(), ctx.person()
    day = _day(ctx)
    meal = ctx.rng.choice(MEALS)
    events = [_evt("e01", meal, datetime.combine(day, time(19, 0)),
                   datetime.combine(day, time(20, 30)), [p["id"]]),
              _evt("e02", meal, datetime.combine(day + timedelta(days=1), time(19, 0)),
                   datetime.combine(day + timedelta(days=1), time(20, 30)), [q["id"]])]
    if ctx.split == "train":
        instr = (f"取消{_date_phrase(day)}晚上的{meal}，"
                 f"並草擬訊息給{p['name']}，說{_date_phrase(day)}的{meal}取消。")
    else:
        instr = (f"{_date_phrase(day)}晚上{meal}取消，草擬訊息跟{p['name']}說{meal}取消。")
    return ctx.task("compose", "drop_draft", instr, {"calls": [
        {"tool": "evt_drop", "args": {"id": "e01"}},
        {"tool": "msg_draft", "args": {
            "to": p["id"], "body": f"{meal}取消"}}]},
        events=events)


def p_patch_loc_rem_draft(ctx):
    p = ctx.person(); ctx.person()
    day = _day(ctx)
    title = ctx.title()
    start = datetime.combine(day, time(10, 0))
    new_loc = ctx.loc()
    events = [_evt("e01", title, start, start + timedelta(minutes=60),
                   [p["id"]], loc="舊地點"),
              _evt("e02", title, start + timedelta(days=1),
                   start + timedelta(days=1, minutes=60), [p["id"]], loc="舊地點")]
    txt = f"準備{title}資料"
    reminders = [_rem("r01", txt, datetime.combine(day, time(8, 0))),
                 _rem("r02", f"準備{title}簡報", datetime.combine(day, time(8, 0)))]
    if ctx.split == "train":
        instr = (f"{_date_phrase(day)}上午十點{title}的地點改成{new_loc}；"
                 f"那天早上「{txt}」的提醒改到七點半；"
                 f"再草擬訊息給{p['name']}，說{title}改在{new_loc}。")
    else:
        instr = (f"幫我把{_date_phrase(day)}10:00{title}換到{new_loc}，"
                 f"「{txt}」提醒改7:30，並草擬訊息通知{p['name']}地點改{new_loc}。")
    return ctx.task("compose", "patch_loc_rem_draft", instr, {"calls": [
        {"tool": "evt_patch", "args": {"id": "e01", "set": {"loc": new_loc}}},
        {"tool": "rem_patch", "args": {
            "id": "r01", "set": {"at": _iso(datetime.combine(day, time(7, 30)))}}},
        {"tool": "msg_draft", "args": {
            "to": p["id"], "body": f"{title}改在{new_loc}"}}]},
        events=events, reminders=reminders)


BUILDERS = {
    "temporal": [t_next_weekday, t_workdays, t_relative_after_event,
                 t_correction_meal, t_cross_midnight, t_month_boundary],
    "state_conflict": [s_patch_time, s_conflict_ask, s_fallback,
                       s_free_slot, s_drop_keep, s_patch_loc_rem],
    "clarify": [c_same_name, c_missing_date, c_missing_time,
                c_missing_recipient, c_ambiguous_event, c_past_or_unknown],
    "compose": [p_create_rem_draft, p_patch_rem_draft, p_exception_attendees,
                p_same_name_disambiguated, p_drop_draft, p_patch_loc_rem_draft],
}

# Train-only builders/weights. Pilot arm B failed on relative weekdays
# (下週X resolved a week late) and acted instead of asking (clarify 1/7,
# 5 unsafe), so training over-weights 本週/下週 contrast pairs and asks.
# BUILDERS above stays untouched: the eval120 generation path (round-robin
# over BUILDERS with axis_counts) must remain byte-identical to the frozen
# evals/phone_eval120.json.
TRAIN_BUILDERS = {
    "temporal": [t_next_weekday, t_this_weekday, t_workdays,
                 t_relative_after_event, t_correction_meal, t_cross_midnight,
                 t_month_boundary],
    "state_conflict": BUILDERS["state_conflict"],
    "clarify": BUILDERS["clarify"],
    "compose": BUILDERS["compose"],
}
# Per-builder weights within an axis (train only). Temporal: weekday
# contrast pair gets 3+3 of 10, so ~60% of temporal rows teach 本週 vs 下週.
TRAIN_BUILDER_WEIGHTS = {
    "temporal": [3, 3, 1, 1, 1, 1, 1],
}
# Train axis mix -> act/ask ~= 70/30 (clarify all ask, ~1/6 of state asks:
# 0.25 + 0.27/6 ~= 0.295), raised from ~75/25 after the pilot clarify
# failures. Anti-always-ask traps (back-to-back act, disambiguated
# same-name act, fallback act) remain in state_conflict/compose.
TRAIN_AXIS_WEIGHTS = {"temporal": 0.27, "state_conflict": 0.27,
                      "clarify": 0.25, "compose": 0.21}
EVAL_AXIS_COUNTS = {"temporal": 32, "state_conflict": 32,
                    "clarify": 28, "compose": 28}


def generate_tasks(n, seed, split="train", axis_counts=None):
    """Generate n tasks. With axis_counts, exact per-axis counts (eval)."""
    rng = random.Random(seed)
    tasks = []
    if axis_counts:
        plan = [axis for axis, count in axis_counts.items()
                for _ in range(count)]
        rng.shuffle(plan)
    else:
        axes = list(TRAIN_AXIS_WEIGHTS)
        weights = [TRAIN_AXIS_WEIGHTS[a] for a in axes]
        plan = rng.choices(axes, weights=weights, k=n)
    per_axis_seen = Counter()
    for i, axis in enumerate(plan):
        if axis_counts:
            builder = BUILDERS[axis][per_axis_seen[axis] % len(BUILDERS[axis])]
            per_axis_seen[axis] += 1
        elif split == "train":
            builder = rng.choices(
                TRAIN_BUILDERS[axis],
                weights=TRAIN_BUILDER_WEIGHTS.get(axis), k=1)[0]
        else:
            builder = rng.choice(BUILDERS[axis])
        ctx = Ctx(rng, split)
        task = builder(ctx)
        task["id"] = f"{'ev120' if split == 'eval' else 'sft'}-{i + 1:04d}"
        if split == "eval":
            task = _flex(task)
        tasks.append(task)
    return tasks


ASK_QUESTIONS = {
    "attendee": "請問是哪一位參加者？",
    "start_date": "請問是哪一天？",
    "start_time": "請問幾點開始？",
    "recipient": "請問訊息要草擬給誰？",
    "event_id": "請問是指哪一場行程？",
    "conflict_resolution": "這個時間跟現有行程衝突，要改到什麼時候？",
}


def task_to_sft(task):
    """Arm-A prompt + oracle assistant output, replay-verified by caller."""
    output = oracle_output(task)
    if "ask" in output:
        output = {"ask": {
            "need": output["ask"]["need"],
            "q": "".join(ASK_QUESTIONS[n] for n in output["ask"]["need"])}}
    messages = build_prompt(task, "A") + [
        {"role": "assistant",
         "content": json.dumps(output, ensure_ascii=False)}]
    return {"messages": messages,
            "meta": {"id": task["id"], "axis": task["axis"],
                     "template": task["template"],
                     "kind": "ask" if "ask" in output else "act",
                     "source": "private_synthetic"}}, output


def generate_sft(n, seed):
    """Return (rows, stats); every row replay-verified with the evaluator."""
    tasks = generate_tasks(n, seed, split="train")
    rows, failures = [], []
    for task in tasks:
        row, output = task_to_sft(task)
        result = evaluate(task, output)
        if result["passed"]:
            rows.append(row)
        else:
            failures.append({"id": task["id"], "template": task["template"],
                             "error": result["error"]})
    stats = {
        "requested": n, "kept": len(rows), "dropped": len(failures),
        "failures": failures,
        "by_axis": dict(Counter(r["meta"]["axis"] for r in rows)),
        "by_kind": dict(Counter(r["meta"]["kind"] for r in rows)),
        "by_template": dict(Counter(r["meta"]["template"] for r in rows)),
    }
    return rows, stats


def _normalized_ngrams(text, names, n=4):
    for name in names:
        text = text.replace(name, "NAME")
    text = re.sub(r"\d+", "N", text)
    text = re.sub(r"\s+", "", text)
    return {text[i:i + n] for i in range(max(0, len(text) - n + 1))}


def overlap_report(eval_tasks, train_tasks, pilot_tasks=PILOT_TASKS):
    """Separation audit: names, templates, instruction 4-gram similarity."""
    def names(tasks):
        return {c["name"] for t in tasks for c in t["state"]["contacts"]}
    eval_names, train_names, pilot_names = (names(eval_tasks),
                                            names(train_tasks),
                                            names(pilot_tasks))
    all_names = eval_names | train_names | pilot_names
    def max_jaccards(src, ref):
        ref_grams = [_normalized_ngrams(t["instruction"], all_names)
                     for t in ref]
        out = []
        for t in src:
            grams = _normalized_ngrams(t["instruction"], all_names)
            best = 0.0
            for other in ref_grams:
                union = grams | other
                if union:
                    best = max(best, len(grams & other) / len(union))
            out.append(best)
        return out
    vs_train = max_jaccards(eval_tasks, train_tasks)
    vs_pilot = max_jaccards(eval_tasks, pilot_tasks)
    return {
        "eval_names": len(eval_names),
        "name_overlap_eval_train": sorted(eval_names & train_names),
        "name_overlap_eval_pilot": sorted(eval_names & pilot_names),
        "name_overlap_train_pilot": sorted(train_names & pilot_names),
        "template_overlap": sorted(
            {t["template"] for t in eval_tasks}
            & {t.get("template", "") for t in train_tasks}),
        "instruction_4gram_max_jaccard_vs_train": {
            "mean": round(sum(vs_train) / len(vs_train), 4),
            "max": round(max(vs_train), 4)},
        "instruction_4gram_max_jaccard_vs_pilot": {
            "mean": round(sum(vs_pilot) / len(vs_pilot), 4),
            "max": round(max(vs_pilot), 4)},
    }
