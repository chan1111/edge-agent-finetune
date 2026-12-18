# eval480：凍結的 480 題 held-out 評測集

狀態：2026-12-17 生成並凍結（`phone_eval480_v1`，新題 seed 480）。
尚未跑任何模型；難度未實測，不得宣稱與 eval120 等難。
對應計畫：`docs/UPGRADE_PLAN.md` Workstream B。

## 結論先講

eval480 = eval120 原 120 題逐字保留（`subset="eval120"`，id 不變）+ 新增
360 題（id 前綴 `ev480-`，`subset="eval480_new"`）。報告任何分數時，
eval120 子集與 eval480 全體必須同時報告，避免 generator drift
讓新集默默變簡單或變難還看不出來。

| axis | eval120 子集 | 新增 | 合計 |
|---|---:|---:|---:|
| temporal | 32 | 96 | 128 |
| state_conflict | 32 | 96 | 128 |
| clarify | 28 | 84 | 112 |
| compose | 28 | 84 | 112 |
| 合計 | 120 | 360 | 480 |

expect 類型：全體 act 346 / ask 134（eval120 子集 act 86 / ask 34；
新增 act 260 / ask 100）。ask_need 分布（全體）：start_time 38、
attendee 27、conflict_resolution 22、recipient 19、start_date 19、
event_id 18。

## 凍結與 hash

- 檔案：`evals/phone_eval480.json`
- 檔案 sha256：`6ac92e871fe3cef78bffceecbc5152eda097c5347c1611e04cb692588542e872`
- JSON 內 `metadata.sha256`：`1412860ffd867fc5555f94b0211afe70e3fa8b29574d7dd62a99d8322fb55e97`
  - 兩者不同是必然的：檔案無法包含自己的 hash。`metadata.sha256` 的
    定義寫在 JSON 的 `metadata.sha256_scope`：payload 排除
    `metadata.sha256` 欄位後，以 canonical JSON
    （`ensure_ascii=False, indent=1, sort_keys=True`）序列化再取 sha256。
    驗證方式：讀入 JSON、刪掉該欄位、重新 canonical 序列化、比對 hash。
- seed 固定 480；2026-12-17 連跑兩次生成腳本，輸出 byte-identical
  （`cmp` 無差異，檔案 sha256 兩次相同）。
- eval120 子集逐字驗證：拿掉 `subset` 標記後與
  `evals/phone_eval120.json` 的 120 題逐題相等（生成腳本內 assert，
  audit 欄位 `eval120_subset_verbatim: true`）。另驗證以 seed 7 重跑
  eval120 生成器，120 題 tasks 逐字相同；只有其 separation audit 中
  對 train sample 的 4-gram mean 會動（凍結值 0.1213、現行 train
  生成器 0.1187），因為 eval120 凍結後 train 生成器新增了
  本週/下週對比 builder。這不影響任何題目本身。

## 生成方法

腳本：`scripts/gen_phone_eval480.py`（本地 $0，不開 GPU）。

1. 讀入凍結的 eval120，逐字複製並標記 `subset="eval120"`。
2. 新增 360 題沿用 eval120 同一批 builders（每 axis 6 個、round-robin
   輪替，所以 temporal/state_conflict 每個 builder 恰 16 題、
   clarify/compose 每個 builder 恰 14 題；其中 patch_loc/patch_reminder
   是同一 builder 的兩個分支，各 8 題，past_time/unknown_attendee
   同理為 9/5 題），eval 措辭，template id 前綴改為 `eval480:` 以便稽核。
   文字欄位同 eval120 做 substring 放寬（`_flex`），容忍改寫。
3. 新池寫在生成腳本裡，生成期間 monkeypatch `phone_gen` 的
   `EVAL_NAMES/EVAL_TITLES/EVAL_LOCS/UNKNOWN_NAMES`，結束後還原；
   `phone_gen.py` 的既有池與 builders 完全未改。
   新池大小：人名 36、標題 10、地點 5、unknown-attendee 人名 6。
4. 日期錯開：`now` 在 eval split 的 2027-06-01 起點上平移 +98 天
   （14 週，星期不變），新增題 `now` 範圍 2027-09-07 至 2027-11-22，
   與 eval120 的 2027-06-02 至 2027-08-16 不重疊。
5. 去重：新題 instruction 若與先前新題或任一 eval120 題完全相同，
   拒絕並以同一 builder 重抽（axis/template 計數不變）。本次共拒絕
   19 次重複抽樣。
6. 全部 480 題以 pilot evaluator 做 oracle 驗證
   （`evaluate(task, oracle_output(task))`），寫入前全數通過才寫檔。

## 分離稽核數字（audit 欄位，生成時自動計算）

- Oracle：480/480 通過（eval120 子集 120/120、新增 360/360），失敗 0。
- 池重疊（全部為空集合）：新人名 vs train/eval120/pilot/原 unknown 池；
  新 unknown 人名 vs train/eval120/pilot/原 unknown/新人名池；
  新標題 vs train/eval120/pilot state 標題，且新標題不出現在 pilot
  全文；新地點 vs train/eval120/pilot state 地點，且不出現在 pilot 全文。
- 新增題聯絡人名（實際出現 36 個）vs eval120 / train sample
  （seed 42 生成 600 題）/ pilot：重疊皆為 0。
  新增題 instruction 中提及任一參照集人名（含原 unknown 池）：0。
- instruction 完全重複：新增內部 0、新增 vs eval120 0。
  全 480 題內有 1 條重複 instruction
  （「草擬訊息通知資安稽核改到15:00。」），那是凍結 eval120 子集內
  原有的重複對，逐字保留並在此揭露，不默默修正。
- instruction 4-gram Jaccard（人名正規化為 NAME、數字正規化為 N；
  每題取對參照集的最大值，再報 mean/max，與 `overlap_report` 同定義）：

  | 新增 360 vs | mean | max |
  |---|---:|---:|
  | train sample（seed 42, 600 題） | 0.1191 | 0.3191 |
  | pilot（30 題） | 0.1073 | 0.3125 |
  | eval120（120 題） | 0.6274 | 1.0000 |

  解讀：對 train/pilot 的表面相似度低（與 eval120 對 train 的
  0.12 量級一致），代表訓練措辭沒有洩漏進新題；對 eval120 高是
  預期內的——同一批 builders、同一套 eval 措辭，正規化掉人名與
  數字後，有些題型（如同名消歧、取消保留）結構完全相同，max=1.0。
  分離的是實體、標題、地點、日期數值，不是題型結構。這點在
  「已知限制」與面試講法裡都誠實揭露，不包裝成全新題型。

- template 分布（新增 360）：

| template | 題數 |
|---|---:|
| eval480:ambiguous_event | 14 |
| eval480:conflict_ask | 16 |
| eval480:correction_meal | 16 |
| eval480:create_rem_draft | 14 |
| eval480:cross_midnight | 16 |
| eval480:drop_draft | 14 |
| eval480:drop_keep | 16 |
| eval480:exception_attendees | 14 |
| eval480:fallback_backtoback | 16 |
| eval480:free_slot | 16 |
| eval480:missing_date | 14 |
| eval480:missing_recipient | 14 |
| eval480:missing_time | 14 |
| eval480:month_boundary | 16 |
| eval480:next_weekday | 16 |
| eval480:past_time | 9 |
| eval480:patch_loc | 8 |
| eval480:patch_loc_rem_draft | 14 |
| eval480:patch_rem_draft | 14 |
| eval480:patch_reminder | 8 |
| eval480:patch_time | 16 |
| eval480:relative_after_event | 16 |
| eval480:same_name | 14 |
| eval480:same_name_disambiguated | 14 |
| eval480:unknown_attendee | 5 |
| eval480:workdays_after | 16 |

## 如何重跑與驗證

```bash
cd <repo 根目錄>
python3 scripts/gen_phone_eval480.py
sha256sum evals/phone_eval480.json   # 應等於上方檔案 sha256
python3 scripts/gen_phone_eval480.py # 再跑一次
sha256sum evals/phone_eval480.json   # 兩次相同 = byte-identical
```

注意：重跑會覆寫 `evals/phone_eval480.json`；凍結後不要改 seed、
新池或生成邏輯。要改就是新版本（新檔名、新 hash），不要原地改凍結集。

## 報告紀律（跑模型時）

- 同時報告 eval120 子集分數與 eval480 全體分數（可加報新增 360），
  三者分開，不只挑好看的。
- 每個通過率附 Wilson 95% CI；兩組比較（例如 LoRA-P vs LoRA-M）
  報 discordant pairs / McNemar，不只報兩個百分比。
- unsafe_act 率與通過率並列報告，clarify 與 state_conflict 分軸看。

## 人工抽查清單（Chan 之後做，尚未抽查）

抽法：seed 48024 分層隨機——新增 360 題中每 axis 隨機抽 6 題，共 24 題。
逐題檢查：instruction 是否自然且無歧義、expect 是否正確、state 是否
足以推出 expect、日期/星期是否正確。發現問題先記錄，不要直接改凍結集；
修正走新版本。

| id | axis / template | now | instruction | expect 摘要 | 檢查 |
|---|---|---|---|---|---|
| ev480-0012 | temporal / eval480:relative_after_event | 2027-11-22 星期一 | 幫我排平台可靠性檢討，跟徐佳寧，時間接在11月24日「年度規劃會」後面，馬上開始，預計一小時。 | evt_create(ttl=['平台可靠性檢討'], t0=2027-11-24T10:30:00+08:00, t1=2027-11-24T11:30:00+08:00, who=['c01']) | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0031 | temporal / eval480:relative_after_event | 2027-10-06 星期三 | 幫我排研發進度會，跟汪子彤，時間接在10月7日「資料治理會議」後面，隔30分鐘，預計一小時。 | evt_create(ttl=['研發進度會'], t0=2027-10-07T12:00:00+08:00, t1=2027-10-07T13:00:00+08:00, who=['c01']) | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0165 | temporal / eval480:next_weekday | 2027-10-19 星期二 | 下週三下午2點要跟董明朗開財務預測會，地點會議室C，抓60分鐘，提前30分鐘提醒我，幫我記進行事曆。 | evt_create(ttl=['財務預測會'], t0=2027-10-27T14:00:00+08:00, t1=2027-10-27T15:00:00+08:00, who=['c01'], loc=['會議室C'], rmd_m=30) | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0200 | temporal / eval480:month_boundary | 2027-11-08 星期一 | 幫我把法務審查會排在下個月第一個星期三的上午10點半，參加者杜若璇，提前一天提醒我。 | evt_create(ttl=['法務審查會'], t0=2027-12-01T10:30:00+08:00, t1=2027-12-01T11:30:00+08:00, who=['c01'], rmd_m=1440) | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0336 | temporal / eval480:cross_midnight | 2027-09-09 星期四 | 明天22:30跟傅若晴要做跨夜演練，大概150分鐘，幫我排好。 | evt_create(ttl=['跨夜演練'], t0=2027-09-10T22:30:00+08:00, t1=2027-09-11T01:00:00+08:00, who=['c01']) | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0350 | temporal / eval480:month_boundary | 2027-10-08 星期五 | 幫我把財務預測會排在下個月第一個星期四的上午9點半，參加者姒子昊，提前一天提醒我。 | evt_create(ttl=['財務預測會'], t0=2027-11-04T09:30:00+08:00, t1=2027-11-04T10:30:00+08:00, who=['c01'], rmd_m=1440) | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0090 | state_conflict / eval480:drop_keep | 2027-09-14 星期二 | 9月20日晚上那場晚餐幫我取消，9月19日晚上的照常。 | evt_drop(id=e02) | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0166 | state_conflict / eval480:conflict_ask | 2027-10-12 星期二 | 幫我排10月15日15:30跟閻文謙的組織發展討論，預計60分鐘。 | ask: conflict_resolution | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0250 | state_conflict / eval480:drop_keep | 2027-10-18 星期一 | 10月23日晚上那場晚餐幫我取消，10月22日晚上的照常。 | evt_drop(id=e02) | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0310 | state_conflict / eval480:patch_time | 2027-10-05 星期二 | 10月7日上午十點那場品牌策略會，幫我延到下午四點，其餘照舊。 | evt_patch(id=e01, set={'t0': '2027-10-07T16:00:00+08:00', 't1': '2027-10-07T17:00:00+08:00'}) | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0340 | state_conflict / eval480:drop_keep | 2027-10-25 星期一 | 10月31日晚上那場聚餐幫我取消，10月30日晚上的照常。 | evt_drop(id=e02) | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0351 | state_conflict / eval480:free_slot | 2027-10-27 星期三 | 幫我在10月30日13:00到17:00裡面找第一個能塞下60分鐘的空檔，排跟馮承志的供應鏈檢討。 | evt_create(ttl=['供應鏈檢討'], t0=2027-10-30T15:30:00+08:00, t1=2027-10-30T16:30:00+08:00, who=['c01']) | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0002 | clarify / eval480:missing_date | 2027-09-16 星期四 | 幫我排跟曹佳穎的財務預測會，下午三點開始。 | ask: start_date | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0126 | clarify / eval480:missing_time | 2027-09-20 星期一 | 幫我把跟汪子彤的資料治理會議排在9月22日。 | ask: start_time | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0135 | clarify / eval480:missing_date | 2027-11-15 星期一 | 幫我排跟尉子瑜的研發進度會，下午三點開始。 | ask: start_date | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0199 | clarify / eval480:same_name | 2027-10-25 星期一 | 幫我約閻文謙明天15:00開研發進度會。 | ask: attendee | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0210 | clarify / eval480:missing_recipient | 2027-11-16 星期二 | 幫我寫訊息說平台可靠性檢討改期了。 | ask: recipient, start_time | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0360 | clarify / eval480:unknown_attendee | 2027-10-11 星期一 | 幫我約令狐佳音明天10:00開法務審查會。 | ask: attendee | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0086 | compose / eval480:patch_loc_rem_draft | 2027-10-25 星期一 | 幫我把10月29日10:00組織發展討論換到會議室C，「準備組織發展討論資料」提醒改7:30，並草擬訊息通知余佳琳地點改會議室C。 | evt_patch(id=e01, set={'loc': ['會議室C']}); rem_patch(id=r01, set={'at': '2027-10-29T07:30:00+08:00'}); msg_draft(to=c01, body=['組織發展討論改在會議室C']) | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0103 | compose / eval480:same_name_disambiguated | 2027-09-20 星期一 | 幫我排明天15:00跟大學同學汪子彤喝咖啡，60分鐘，並草擬訊息跟他確認下午三點。 | evt_create(ttl=['咖啡'], t0=2027-09-21T15:00:00+08:00, t1=2027-09-21T16:00:00+08:00, who=['c02']); msg_draft(to=c02, body=['咖啡下午三點']) | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0167 | compose / eval480:patch_loc_rem_draft | 2027-09-23 星期四 | 幫我把9月25日10:00組織發展討論換到四樓協作區，「準備組織發展討論資料」提醒改7:30，並草擬訊息通知姒子昊地點改四樓協作區。 | evt_patch(id=e01, set={'loc': ['四樓協作區']}); rem_patch(id=r01, set={'at': '2027-09-25T07:30:00+08:00'}); msg_draft(to=c01, body=['組織發展討論改在四樓協作區']) | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0201 | compose / eval480:create_rem_draft | 2027-09-30 星期四 | 幫我排下週一10:00跟尚承瑜的法務審查會，60分鐘，地點四樓協作區，並在前一晚20:00提醒我準備，再草擬訊息跟尚承瑜確認下週一上午十點見。 | evt_create(ttl=['法務審查會'], t0=2027-10-04T10:00:00+08:00, t1=2027-10-04T11:00:00+08:00, who=['c01'], loc=['四樓協作區']); rem_create(txt=['準備'], at=2027-10-03T20:00:00+08:00); msg_draft(to=c01, body=['法務審查會下週一上午十點見']) | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0252 | compose / eval480:drop_draft | 2027-11-15 星期一 | 11月17日晚上聚餐取消，草擬訊息跟董明朗說聚餐取消。 | evt_drop(id=e01); msg_draft(to=c01, body=['聚餐取消']) | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |
| ev480-0329 | compose / eval480:patch_rem_draft | 2027-09-17 星期五 | 9月20日10:00的平台可靠性檢討延到15:00，開始前一小時提醒我準備，並草擬訊息通知賈佳彤改到下午三點。 | evt_patch(id=e01, set={'t0': '2027-09-20T15:00:00+08:00', 't1': '2027-09-20T16:00:00+08:00'}); rem_create(txt=['準備'], at=2027-09-20T14:00:00+08:00); msg_draft(to=c01, body=['平台可靠性檢討改到下午三點']) | ☐ 自然無歧義 ☐ expect 正確 ☐ state 足夠 ☐ 日期星期正確；備註： |

## 已知限制

- 同 builders、模板結構相同：新題與 eval120 是同一題型家族換實體與
  數值，不是新技能或新題型；正規化後 4-gram 相似度對 eval120 高
  （mean 0.6274、max 1.0）即為證據。
- builder 內寫死的表面字串仍共享：跨夜標題（夜間批次作業等）、
  餐別（晚餐/午餐/聚餐）、「咖啡」、「舊地點」、聯絡人 note 類別。
  池分離不涵蓋這些，它們在 train/eval120/新題都出現。
- 難度未實測：尚未跑任何模型，新題是否與 eval120 等難未知；
  第一次跑分時靠同時報告 eval120 子集來偵測 drift。
- 合成題：instruction 是模板生成，不是真實使用者語料；外部效度
  靠另外報告的外部評測（如 BFCL）補，不與自訂分數混合。
- 去重重抽可能輕微改變少數 builder 內的標題/need 分布
  （例如 missing_recipient 的標題組合），axis/template 總數不受影響。
- train 分離稽核對象是 seed 42 生成的 600 題 sample 加上池層級的
  不重疊保證；池不重疊是主保證，sample 是表面相似度的抽查。

## 面試怎麼講（Qualcomm 面試整體的通用證據）

這段是通用面試證據，不綁單一職缺：eval 設計公平性、統計功效、
誠實揭露限制，分別對應模型適配、部署取捨、評測方法論三種追問角度。

一句話版本：「我把 held-out 評測從 120 題擴到 480 題並凍結，
實體池與訓練完全分離、每題 oracle 驗證、保留原 120 題子集防
generator drift，因為在 120 題上，兩組差 2 題根本分不出是進步
還是噪聲。」

公平性論證（被追問時依序展開）：

1. 分離：新題的人名（36）、標題（10）、地點（5）、unknown 人名（6）
   與訓練、pilot、eval120 三池全部不重疊，日期區間也錯開
   （2027-09 起 vs 訓練 2027-03 起、eval120 2027-06 起）；
   生成腳本內 assert、audit 數字寫進 JSON，不是口頭保證。
   共享的是技能（相對日期、衝突、澄清、組合），不是表面值。
2. Oracle 驗證：480/480 題的預期答案由生成程式計算並以 evaluator
   replay 驗證通過，題目本身先證明可解、答案自洽，才拿去考模型。
3. 凍結：seed 固定、sha256 記錄在 JSON metadata 與本文件、
   重跑 byte-identical；凍結後不調題，避免「考完改考卷」。
4. 防 generator drift：eval120 原題逐字保留為子集，之後每次報告
   子集與全體並列；若新題默默變簡單，子集分數不動、全體分數上升，
   當場看得出來。
5. 為何需要 480（統計功效）：在約 88% 通過率下，Wilson 95% CI
   半寬 n=120 時約 ±5.8 個百分點，n=480 時約 ±2.9 個百分點；
   分軸 n=28/32 時半寬約 ±11–12 個百分點（幾乎不可解讀），
   n=112/128 時約 ±5.7–6.1 個百分點。先前 LoRA-P vs LoRA-M 在
   eval120 差 2 題（105 vs 107），paired discordant pairs 是
   P-only 4、M-only 6，完全在噪聲內——480 題 paired 設計才有機會
   解析約 5 個百分點的差異（unpaired 約需 660 題/組）。這也是
   後續所有取捨比較的前提——不論是訓練配方（資料混合、epoch 數）、
   模型適配，或量化部署（bf16 vs GGUF Q8/Q4 的成功率差）：先把
   評測噪聲地板壓下來，成功率/延遲/大小的取捨才量得準。
6. 誠實揭露限制：同一批 builders、模板結構相同、正規化相似度
   對 eval120 高、難度未實測、合成題非真實語料。主動講，
   並說明外部評測分開報告、不與自訂分數混合。

預期追問與答法：

- 「自己出題自己考，不公平吧？」——題型技能共享是刻意的
  （要測的是政策行為，不是背實體）；實體/標題/地點/日期全分離、
  措辭與訓練不同（對 train 的 4-gram mean 0.1191）、凍結 hash
  防事後調題，外部 benchmark 另行報告。公平性來自可稽核的分離，
  不是來自題目保密。
- 「480 題夠嗎？」——夠解析約 5 個百分點的 paired 差異與分軸
  數字；更小的差異我不會宣稱，會報 CI 與 discordant pairs
  並說分不出來。這正是擴到 480 的理由，也是它的邊界。
- 「新題會不會比較簡單？」——還沒跑，不知道；所以保留 eval120
  子集並列報告，第一次跑分就能偵測 drift，不先宣稱等難。
- 「為什麼不用公開 benchmark 就好？」——公開集測不到這個產品
  的澄清/衝突政策與 unsafe 行為；自訂集測政策、外部集測泛化，
  兩者分開報、從不混合成單一分數。
