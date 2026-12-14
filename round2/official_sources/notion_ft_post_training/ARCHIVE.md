# Archive: official White Circle Notion pages (post-training track page and linked subpages)

Fetched **2026-12-08 23:46-23:48 UTC** (= 23:46-23:48 Europe/London, UTC+0) from the public Notion API `POST https://whitecircle.notion.site/api/v3/loadPageChunk` (no credentials). Plain `curl` of the page URL returns only a "JavaScript must be enabled" shell (`post_training_426c3dbe.curl.html`, 24,032 bytes), so the API was used.

| page | Notion id | raw response | markdown rendering | completeness |
|---|---|---|---|---|
| Post-training (the ft track page Jerry found) https://whitecircle.notion.site/Post-training-426c3dbe9790812fb3bdc4af48a98549 | 426c3dbe-9790-812f-b3bd-c4af48a98549 | `post_training_426c3dbe.raw.json` (1 chunk, cursor empty) | `post_training_426c3dbe.md` | complete: 91 reachable blocks, 0 unloaded; last section "Showcasing your work" and the Deadline line are present |
| How to submit (linked from the track page: "See How to submit") | 426c3dbe-9790-81f7-af37-c3387c946dd8 | `how_to_submit_81f7.raw_chunk0.json` + `..._chunk1.json` (paginated with the cursor), merged: `how_to_submit_81f7.raw_merged.json` | `how_to_submit_81f7.md` | complete after 2 chunks: 168 reachable blocks, 0 unloaded; last section "Licensing" present |
| Prizes (linked from "How to submit") | 426c3dbe-9790-81ed-92a7-f92aee02db6a | `prizes_81ed.raw.json` | `prizes_81ed.md` | complete: 70 blocks, 0 unloaded |
| WhiteCircle credits page (linked from the track page, "White Circle as the reward" / scorer mention) | 426c3dbe-9790-817b-a1ba-e0be95627d32 | `whitecircle_credits_817b.raw.json` | `whitecircle_credits_817b.md` | complete: 21 blocks, 0 unloaded |
| White Circle (linked from the track page) | 426c3dbe-9790-81c4-b51b-dce860efddc7 | `white_circle_81c4.raw.json` | `white_circle_81c4.md` | complete: 78 blocks, 0 unloaded |

Linked pages NOT archived (not about judging, submission rules or prizes): Optimization, Nebius Token Factory, OpenRouter, Lovable, HuggingFace (credit/partner how-to pages), Teams.

Rendering notes: `render.py` turns Notion blocks into markdown (bold kept, links kept as `[text](url)`); a Notion page mention (‣) renders as `‣` because the target is another page. Tables render as markdown tables. `complete.py` walks the block tree of a page and counts unloaded blocks.

Deadline stated on these pages: **Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC = 07:59 UK, Dec 14)**; the "How to submit" table gives CET Dec 14, 8:59 AM. **This is the official deadline** (also the 3 Dec Discord move relayed by Jerry, and upstream PR #444). The competition-branch README's Dec 10, 11:59 PM CET is pre-move text and is superseded. Finish Jerry's publish steps early anyway.

sha256 of every file: `SHA256SUMS.txt` in this folder.
