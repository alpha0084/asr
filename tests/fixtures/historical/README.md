# Webhook fixtures: V1 contract and V2 6140a24

Local files, not in Git. Built from stored events. Text, names, IDs, paths and URLs are replaced; labels, roles, languages, field presence, nulls, empties and numbers are real. `fullText` is rebuilt from the replaced turn text. Real person names appear as `<PERSON NAME>`.
- `v1_payloads.json`: 13 cases from V1.
- `v2_payloads.json`: 10 cases. All are 6140a24 except `no_role_resolved`, which is from 85c2dc1 (live 28-29 Dec): none occurred on 6140a24. In that one, `text` was still the native language, so use it for labels only.
The cases are different calls, so compare labels and structure, not values.

## Label patterns in all 150,595 V1 `transcribed` events
| speakers keys | turn speaker:role | roles | Events |
|---|---|---|---|
| Agent, Customer | Agent:agent, Customer:customer | both | 140,241 |
| Agent, Speaker N | Agent:agent | agent only | 9,595 |
| none | no turns | {} | 402 |
| Agent | Agent:agent | agent only | 258 |
| Customer | Customer:customer | customer only | 94 |
| none | Agent:agent | agent only | 5 |

## Cases with no V1 example
- **More than two speakers:** no stored event, V1 or V2, has more than two talk-time keys. V1's code (`refine_speakers.orient`) would name extra speakers `Speaker 3`, `Speaker 4`, ordered by amount of text.
- **Unresolved role in `transcribed`:** never. With two speakers V1 always chose one as Agent, and fell back to the bigger talker. If that step had failed, its code gives `Speaker 1` / `Speaker 2` with a null role.
- Null roles in V1 appear only in 6 later events (5 summarized, 1 analyzed) where the summary model put a person's name in `roles`. That is a V1 fault, not a contract to copy.

## Exact V2 differences
| Path | V1 | V2 |
|---|---|---|
| speakerWise[].speaker | Agent / Customer | SPEAKER_00 / SPEAKER_01 |
| roles.agent, roles.customer | "Agent", "Customer" | speaker IDs |
| summary.roles.* | "Agent", "Customer" | speaker IDs |
| speakers keys | Agent, Customer, Speaker N | SPEAKER00, SPEAKER01 |
| speakerWise[].role | agent / customer | same, or null when unresolved |
| speakerWise[].text | never empty (latest 3,997 events) | can be "" |
| language | en in 97% of the latest | spoken language |
| translatedTo | null in 97% of the latest | "English" |
| textTranslated, fullTextTranslated | "" in 98% of the latest | same English as text |
| warnings, completeness | absent | added |
The public polling API builds `speaker`, `roles` and `speakers` from the same stored result, so it has the same label difference (without the camelCase change to the keys).

## V2 patterns the fix must handle (1,934 live V2 transcribed events)
| Pattern | Events |
|---|---|
| One agent, one customer (either ID order) | 1,566 |
| One resolved, the other null | 241 |
| Nothing resolved | 91 |
| Both speakers customer | 24 |
| No turns | 12 |

## Points for Mac
1. **Both speakers customer:** renaming both to `Customer` would collide in `speakers` and lose one speaker's talk time.
2. **Unresolved speakers:** V1 has no real example. `Speaker N` with a null role matches V1's code and invents no role, but Rhymecall has not received that from V1 in `transcribed`.
3. **Stored result or output only:** summary and scorecard prompts include the speaker label. Renaming before them changes their input; renaming on output does not, but then `summary.roles` and any label inside the summary or evidence text needs handling too.
4. **Rows already stored** with SPEAKER labels stay as they are. No resending.
5. Label tests should use `v1_payloads.json`, not the invented `SPEAKER_00` fixture in `tests/test_rhymecall_contract.py`.
