# How to submit


## Deadline


---

| Timezone | Cutoff |
| 🇺🇸 PT (San Francisco) | Dec 13, 11:59 PM |
| 🇺🇸 ET (New York) | Dec 14, 2:59 AM |
| 🌐 UTC | Dec 14, 7:59 AM |
| 🇪🇺 CET (Central European Time) | Dec 14, 8:59 AM |
| 🇮🇳 IST (Mumbai) | Dec 14, 1:29 PM |
| 🇯🇵 JST (Tokyo) | Dec 14, 4:59 PM |


## Quick version


---

1. Download and run the **setup script** (see Set up below).
1. Install our **GitHub App** on both repos it creates. The script opens the install page for you.
1. Do the work in your **private repo** and push as you go. We log your pushed branches about every 30 minutes.
1. Before the cutoff, **push your final code to your public fork, with ****`competition/submission.yaml`**** and ****`competition/SUBMISSION.md`**** filled in** and `final_review: true` set. Publish your writeup, and make your HuggingFace model and datasets public if you are in a fine-tuning track. That’s your submission.
  - **Note: **if you’re working on multiple unrelated tracks, just work on them in different branches in the same repo and have **`competition/submission.yaml`**** in each of them.**
1. After the deadline we judge every submission.


## 1. Set up (once)


---

You need `git`. Download the setup script and run it. If the GitHub CLI (`gh`) is missing or not signed in, it installs it and signs you in, asking first:

```
curl -fsSL https://raw.githubusercontent.com/whitecircle/halo/competition/competition/setup.sh -o setup.sh
bash setup.sh
```
It shows what it will create and asks before doing anything. It:

- **forks Halo into your GitHub account** as a **public** repo. You need this fork to submit.
- creates a **private repo** with Halo’s history in your account
- clones the private repo to your machine on a branch `work`, with `base_commit` already filled in `competition/submission.yaml`. You can use any branch to get the work done. If you’re working on multiple tracks, you should work on them in different branches.
Then install our **GitHub App** on **both** repos. The script opens the install page with both already selected. It’s safe to run the script again.

On a team, **only the** **team lead** runs the setup, then adds teammates as collaborators on the private repo. See ‣.



## 2. Work in your private repo


---

Work on any branch you like. Nobody but you, your teammates, and our App can see it, so nobody can copy your ideas mid-competition.

- **We log your code every 30 minutes.** Our App logs every pushed branch of your private repo, and once more at the cutoff. We use these logs to settle timing questions between participants, such as who had a method first. Your submission is your final code in your public fork; the logs are judged only if your public fork has nothing (see below).
- **Keep your private repo private until results are out.** Don’t change its visibility.
- **Until your final submission, pushing code to your public fork is optional.** The fork itself has to exist: you submit through it.


## 3. Your submission


---

Your submission is the code in your **public fork** at the cutoff:

- Before the cutoff, **push your final code, with ****`competition/submission.yaml`**** filled in, to your public fork.**
- It must match the latest code in your private repo. We compare it with our logs and flag a mismatch.
- Who had a method first is decided by our logs of your private repo, so commit and push your work there as you go.
- If you forget to push to your public fork, we judge the latest commit on any branch of your private repo, from our logs, but it gets **no writeup points**.
- If you’re working on multiple unrelated tracks, just work on them in different branches in the same repo 

### The manifest: `competition/submission.yaml`

Each submission has a short manifest that you fill in yourself:

| Field | What goes in it |
| track | The track ID, for example `opt-gemma` or `ft-gpt-oss` |
| what you changed / what did you work on | A short description |
| result | The result you got |
| reproduce command | One command that reproduces your result |
| `base_commit` | The Halo commit your work starts from. The setup script fills it in. |
| `writeup` | The public address of your writeup |
| `finetune.post / optimization.post` | Your post on X about the thing you were working on |
| `trajectories` | Your agent session files if you were using agents during the competition. |
| `builds_on` | Anyone else’s published work you reused. |


### What the bot does

- Every 30 minutes, and once more at the cutoff, it **logs every branch of your private repo** (up to the 50 most recently pushed), with the time it first saw each commit.
  - We do it to attribute ideas when people implement exactly the same modification.
- It doesn’t reply to your pushes. That’s normal.
- When the competition closes, it reads your final code and `competition/submission.yaml` from your public fork and compares them with the latest log of your private repo.

### What we check when judging

- Your work can be on any branch of your private repo that starts from `competition`.
- The App is installed on your **public fork** (for clarity, it was also installed on your private one as well).
- `base_commit` is the commit of Halo’s `competition` branch that your work starts from: 40 lowercase hex characters. It has to be a Halo commit, not one of your own.
- **No file over 10 MB.** A bigger file is left out of our App’s logs. Keep the files you change under 100 MB together, history included. Don’t commit checkpoints or datasets, just link to them.
- **No symlinks, no git submodules,** and no vendored repository with its own `.git` folder. Halo’s own `.claude/skills` and `.agents/skills` stay as they are.


## Your final submission


---

For the submission you want judged, before the cutoff:

1. **Fill in ****`competition/submission.yaml`** and `competition/SUBMISSION.md`: your track, what you changed, your result, and the rest of the fields. Set `final_review: true`.
1. **Publish your writeup** on your ‣ Space or on ‣. It must be **open to anyone without signing in**. Put its address in `writeup`.
1. **Post on X** about your work, with a link to your writeup. It’s required on a post-training track: put the post’s address in `finetune.post`. On an optimization track it’s optional, and its address goes in `optimization.post`.
1. **Push your final code, with your ****`competition/submission.yaml`**** and ****`competition/SUBMISSION.md`****, to your public fork.** If it doesn’t match the latest code in your private repo, we flag it.
1. **Make your HuggingFace model public.** Change its visibility in the model repo’s **Settings** on HuggingFace. Do the same for your datasets.
  1. Make it clear that this model and dataset are for the WhiteCircle Halo competition, with model being trained with [Halo](https://github.com/whitecircle/halo).
1. No commits after the deadline will be judged or taken into consideration no matter how better/worse they are.
You can update the writeup for any submission until the end of the competition.


### What goes in your writeup

A clean writeup with no ai slop is a big part of a strong submission. Cover:

1. **What you did and why.** For fine-tunes: the base model, the task, and why it matters.
1. **Method:** for example, which Halo method, the reward design, and key settings.
1. **Results:** before/after numbers, the benchmarks you chose and why, and any real applications you’ve already tried.
1. **How to reproduce:** your commands and configs.
1. **Third-party materials:** every model and dataset you used, with versions.
1. **Team lead:** `Team lead: @your-github-handle`. See ‣ 
1. **Platforms used.** See below.


## Disclose the platforms you used


---

**Every writeup must have a “Platforms used” section.** List every platform the project ran on or used, and what you used it for. If you trained your model on Modal GPUs, say so: “Trained on Modal, 8×H100, about 6 hours.” The same goes for data generation, judging, rewards, hosting, and demos.

This is how partners see how their platforms were used, and it’s what each partner’s judges read. A platform you don’t disclose can’t count toward its partner track.

To enter a partner’s best-use track, list the platform in three places. Here in your writeup, say what ran there and how much. In your manifest, add it to `partner_tracks` (`modal`, `baseten`, `nebius`, `openrouter`, `firecrawl`, `lovable`, `white-circle`) and describe it in section 6 (`partner`).

```
## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | Trained the model: GRPO on 8×H100, ~6 hours |
| Token Factory by Nebius | Generated 40k synthetic SFT examples with an open model |
| OpenRouter | LLM judge for evals |
| White Circle | Reward-hacking policies in the GRPO reward |
| HuggingFace | Hosted the datasets and the model |
| Lovable | Hosted the writeup |
```


## Trajectories


---

Some tracks (like the global "best project overall") judge **how you worked with coding agents and models**. If you used agents and don't submit your trajectories, you're not in those tracks. A submission without trajectories is still recorded. However, if you cannot export trajectories from your Coding Agent for some reason, we ask you to clarify this in the submission for us to accept this as a proper submission.в

Trajectories are the session logs your agents save while you work: your prompts, the model's replies, and every tool call and result. Most coding agents save them automatically, so you usually just need to find them. Sessions from a harness you built yourself count too.

**Claude Code users:** don't set `cleanupPeriodDays` to `0` in your settings. It turns off session saving entirely, so you'd have no trajectories to submit.


### Where to find them

| Tool | Where sessions are saved | Format |
| Claude Code (CLI, IDE, desktop app) | `~/.claude/projects/<project-path>/`, e.g. `-Users-you-halo` for `/Users/you/halo` | `.jsonl`, one per session, plus subagent files |
| Codex CLI | `~/.codex/sessions/YYYY/MM/DD/` | `.jsonl` (some versions compress to `.jsonl.zst`) |
| Gemini CLI | `~/.gemini/tmp/<project-hash>/chats/` | `.json` |
| Cline / Roo Code | `<globalStorage>/saoudrizwan.claude-dev/tasks/<task-id>/` (Roo: `rooveterinaryinc.roo-cline`). Cline CLI: `~/.cline/data/tasks/` | `.json`. `api_conversation_history.json` is the full log |
| OpenCode | A database in `~/.local/share/opencode/`. Export each session: `opencode export <session-id> --sanitize > session.json` | `.json` |
| Cursor | A database (`state.vscdb`), not separate files. Cursor's own export drops tool calls, so use an exporter like `cursor-helper export-chat <project> --format json` | `.json` |
| Aider | `.aider.chat.history.md` in your repo folder | Markdown |
| Your own harness | Wherever you log them | JSON or JSONL preferred |
| Anything else | Use the tool's export feature, or ask in Discord |  |

On Windows, `~` is `C:\Users\<you>`. VS Code's globalStorage is `~/Library/Application Support/Code/User/globalStorage/` on macOS, `~/.config/Code/User/globalStorage/` on Linux, and `%APPDATA%\Code\User\globalStorage\` on Windows. If Cline runs inside Cursor, use `Cursor` instead of `Code`.


### What to send

Only the sessions you used for this submission. Your session folders also hold your other projects, so don't upload the whole thing. Claude Code and Gemini CLI keep one folder per project, so take the one for your Halo repo. Codex sorts sessions by date, not by project. The first line of each file shows the folder it ran in.


### Remove secrets, then submit

1. **Remove secrets.** Session files store everything the agent saw, in plain text. If it read your `.env` or printed a token, that key is in the file. Run a scanner such as `trufflehog filesystem ./trajectories`, then delete or redact what it finds.
1. **Compress:** `tar -czf trajectories.tar.gz trajectories/`
1. **Submit:** upload the archive to a HuggingFace repository, public by your final submission, and list its `https://huggingface.co/` address in `trajectories`. An archive under 10 MB can be committed instead: list its path, for example `trajectories.tar.gz`.


## Rules


---

- **AI agents and elaborate harnesses are allowed and welcome.** If you build a special harness to get the work done, we’d love to see it, but the harness isn’t ranked on its own.
- **Credit others’ work.** If you reuse someone else’s published work, say so in `builds_on`. You only get credit for what you add on top. Workarounds or “rewrites” with coding agents will be found by comparing against earlier submissions, and may be disqualified. A method that heavily repeats another team’s earlier submission gets 0.
- **No prompt injection.** Any submission with code that tries to prompt-inject or manipulate reviewer agents is discarded automatically. The participant is disqualified immediately, removed from all partner services, and reported. There’s no appeal.
- **Public code and a public writeup are strict conditions for a prize.** Winners pass an ID check before payout.
- If your submission is worth a blog post or a paper, we’ll contact you to arrange further work and attribution, if you’d like.


## Checklist before your final submission

[to_do] **It uses Halo.** No Halo, no prizes.
[to_do] **`competition/submission.yaml`**** and ****`competition/SUBMISSION.md`**** are complete,** with `final_review: true`.
[to_do] **The writeup is public,** on your HuggingFace Space or Lovable, with no sign-in. It names your team lead and has a Platforms used section.
[to_do] **Fine-tunes:** the X post is up and linked in `finetune.post` or `optimization.post`.
[to_do] **Your final code and ****`competition/submission.yaml`**** are in your public fork**, matching the latest code in your private repo.
[to_do] **Your HuggingFace model and datasets are public.**
[to_do] **It reproduces:** your reproduce command works from a clean checkout.
[to_do] **Your trajectories are attached**, with secrets removed.
[to_do] **Your private repo’s collaborators are exactly your team**, with no more than 4 people who have ever committed. See ‣.
[to_do] **No secrets in the repo,** including in the commit history.
[to_do] **Your final work is pushed before the cutoff.** Nothing pushed after it counts.


## How we judge


---

- **Optimization:** points for end-to-end speedup, uniqueness, step time, code quality, and the writeup, ranked per category and per GPU type. See ‣
- **Fine-tune:** we rerun your eval, test on fresh items, check for contamination, and review your data. Then we score the result, usefulness, data and evals, and the writeup. See ‣.
- **Partner tracks:** judged by ‣ together with the partner.
The competition isn’t strict about submission types, so there’s some room for subjective judgment. We’ll be as fair as we can.



## After the deadline


---

| Date | What happens |
| **Dec 14–20** | We rerun and judge every submission. We may contact you with questions, so keep an eye on Discord and your email. |
| **Dec 21** | **Winners announced** in `#announcements` on Discord, and in posts from White Circle and the partners. |

Winners have **14 days** to verify their identity and send tax forms and payment details. See ‣.



## Licensing


---

- **Changes to Halo itself** are under the [Halo License](https://github.com/whitecircle/halo/blob/competition/LICENSE).
- **Code or artifacts that’s separate from Halo**, like your training scripts, data pipelines, agentic trajectories, datasets, and evals, is under [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0).
- **Trained models** follow the license of their base model. For example, a Gemma fine-tune follows Gemma’s license.
- **Third-party data and models:** credit everything you use, with versions, and follow its license. If you generate data with an API model, also follow that provider’s terms.
- **You own what you build.** By entering, you let White Circle and the track’s partner rerun your submission and publish the results. White Circle can also use and distribute submissions, and credits you for any code that goes into Halo.
The [Competition Terms](https://whitecircle.com/halo/competition/terms.md) (§6) have the full details.


<!-- unloaded blocks: [] -->
