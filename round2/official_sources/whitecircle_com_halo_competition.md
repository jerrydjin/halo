# Halo Competition

Apply by Nov 30 · Worldwide · Online · Dec 1–13

The largest **post-training** competition ever

[Apply](https://luma.com/ykoj0t48) · [Rules](https://whitecircle.com/halo/competition.md#rules)

## Overview

- Organized by: White Circle
- Dates: Dec 1–13
- Location: Online
- Apply by: Nov 30
- Tracks: 22
- Compute and credits: $5M
- Cash prizes: $250k
- Top three overall: $30k, $15k, $10k
- Partners: OpenAI, Google DeepMind, Mistral, Thinking Machines, NVIDIA, Meta, Hugging Face, Modal, Baseten, Nebius Token Factory, Firecrawl, OpenRouter, AWS, Lovable
- Open to: AI researchers, AI engineers, AI scientists, PhD students
- Teams: 1 to 4 people
- Runs on: Halo

## Highlights

- $250k in cash prizes
- $5M total in compute and API credits
- 22 tracks with cash prizes
- 14 competition partners

## Partners

Organized by White Circle, with tracks, compute, and credits from:

- **OpenAI** — API credits and gpt-oss optimization and post-training tracks
- **Google DeepMind** — Gemma optimization and post-training tracks
- **Mistral** — API credits and Mistral optimization and post-training tracks
- **Thinking Machines** — Inkling optimization and post-training tracks
- **NVIDIA** — Nemotron optimization and post-training tracks
- **Meta** — Muse optimization and post-training tracks
- **Hugging Face** — Compute credits and Hugging Face optimization and post-training tracks
- **Modal** — Compute credits and the Best use of Modal track
- **Baseten** — Compute credits and the Best use of Baseten track
- **Token Factory by Nebius** — Compute credits and the Best use of Token Factory track
- **Firecrawl** — API credits and the Best use of Firecrawl track
- **OpenRouter** — API credits and the Best use of OpenRouter track
- **AWS** — GPUs for training and verification of submissions
- **Lovable** — API credits and the Best use of Lovable track

## Everything runs on Halo

Open-source post-training, from SFT to multi-turn RL.

[Read docs](https://whitecircle.com/halo/docs.md) · [GitHub](https://github.com/whitecircle/halo)

### Performance

- Up to 4× faster
- TRL: gpt-oss-20b, 8k tokens · Megatron Bridge: Gemma 4, 16k tokens
- Halo runs 3.82× as fast as TRL and 3.57× as fast as Megatron Bridge in separate benchmarks

### Command-line example

```text
$ docker pull public.ecr.aws/whitecircle/halo:blackwell
  • pull blackwell [done]
$ halo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml
  • train 2000/2000 loss 1.187 tok/s 18,420 [done]
```

### Model guides

Cookbooks and model notes to train and serve each family:

- GPT-OSS
- Gemma 4 MoE
- Mistral 4 MoE
- Inkling
- Nemotron 3.5 Super
- Qwen3.5 MoE
- GLM-4 MoE Lite
- Laguna 2.1
- LFM-2 MoE
- ZAYA1
- Command A+
- Ling
- DeepSeek-V4
- GLM-5 Next
- Step-3.7 Flash

### Integration

A new model family needs just one small wrapper file.

- Halo · Bailing/Ling: 127 lines
- Megatron Bridge · Qwen3.5: 627 lines
- Megatron Bridge · Bailing/Ling: 1925 lines

### Methods

- SFT
- DPO
- SMPO
- KTO
- GRPO
- Offline GRPO
- SDPG
- Reward modeling
- Embedding

### Parallelism

- Data
- Tensor
- Expert
- Expert-tensor
- Context
- Pipeline
- Multi-node

## Cash prizes in every track

Top three of every track win cash, plus partner prizes.

### Best projects overall

- 1st place: $30k
- 2nd place: $15k
- 3rd place: $10k

### Every track pays

- 1st place: $5k
- 2nd place: $3k
- 3rd place: $1k

Plus a special prize from each partner.

### Track prizes

#### OpenAI
- Best gpt-oss optimization
  - Make Halo faster and leaner on gpt-oss
- Best gpt-oss post-training
  - Use Halo for post-training gpt-oss on a task of your choice

#### Google DeepMind
- Best Gemma optimization
  - Make Halo faster and leaner on Gemma
- Best Gemma post-training
  - Use Halo for post-training Gemma on a task of your choice

#### Mistral
- Best Mistral optimization
  - Make Halo faster and leaner on Mistral models
- Best Mistral post-training
  - Use Halo for post-training a Mistral model on a task of your choice

#### Thinking Machines
- Best Inkling optimization
  - Make Halo faster and leaner on Inkling
- Best Inkling post-training
  - Use Halo for post-training Inkling on a task of your choice

#### NVIDIA
- Best Nemotron optimization
  - Make Halo faster and leaner on Nemotron
- Best Nemotron post-training
  - Use Halo for post-training Nemotron on a task of your choice

#### Meta
- Best Muse optimization
  - Make Halo faster and leaner on Muse Glimmer or Muse Spark
- Best Muse post-training
  - Use Halo for post-training Muse Glimmer or Muse Spark on a task of your choice

#### Hugging Face
- Best Hugging Face optimization
  - Make Halo faster and leaner where it uses Hugging Face abstractions under the hood
- Best Hugging Face post-training
  - Use Halo for post-training any model from Hugging Face on a task of your choice

#### Modal
- Best use of Modal
  - Build the most interesting Halo project using Modal

#### Baseten
- Best use of Baseten
  - Build the most interesting Halo project using Baseten

#### Token Factory by Nebius
- Best use of Token Factory
  - Build the most interesting Halo project using Nebius

#### Firecrawl
- Best use of Firecrawl
  - Build the most interesting Halo project using Firecrawl

#### OpenRouter
- Best use of OpenRouter
  - Build the most interesting Halo project using OpenRouter

#### AWS
- Best overall project
  - Awarded to the best project across all competition tracks, as selected by AWS.

#### Lovable
- Best use of Lovable
  - Use Lovable to showcase your results or build useful tools for Halo users

#### White Circle
- Best use of White Circle
  - Optimize an agent with Halo, with White Circle scoring its RL trajectories

## $5M total in compute and API credits

Free for every accepted participant.

- **OpenAI** — API credits  
  Credits for Codex and the OpenAI API.
- **Mistral** — API credits  
  Credits for the Mistral API and Mistral Vibe.
- **Hugging Face** — Compute credits to run your Halo project.
- **Modal** — Compute credits  
  Serverless GPUs and sandboxes for your Halo runs.
- **Baseten** — Compute credits  
  Sandboxes for your rollouts and API credits for data generation.
- **Token Factory by Nebius** — Compute credits  
  Token Factory for generating synthetic training data with open models.
- **Firecrawl** — API credits to collect web data for your Halo project.
- **OpenRouter** — API credits  
  Credits for hundreds of models behind one API, for data generation and judging.
- **AWS** — Compute credits  
  GPUs for training and verification of submissions.
- **Lovable** — API credits  
  Credits for generations on Lovable.
- **White Circle** — API credits  
  Credits to grade agent trajectories for RL training.

## Timeline

Apply by Nov 30 · Online · Dec 1–13

1. **Now** — Applications open
   - [Apply](https://luma.com/ykoj0t48)
2. **Now – Nov 30** — You get a Discord invite once accepted
3. **Nov 30** — Applications close
4. **Dec 1** — The competition starts
5. **Dec 13** — Submissions close
6. **Dec 11–17** — We rerun and judge every submission
7. **Dec 18** — Winners announced

## Who can join and how we judge

Open to AI researchers, engineers, scientists, and PhD students. Join in teams of 1 to 4. Submit by Dec 13, and every result is rerun on the organizers' hardware before it counts.

## Questions and answers

Something else on your mind? [Talk to the team](mailto:halo@whitecircle.ai).

- **Is it free?** Yes. Applying and taking part cost nothing.
- **Will I get credit for my work?** Yes. Winners are named in posts from White Circle and the partners. If your optimization is merged into Halo, you're credited in the repo too.
- **How do you decide who's accepted?** They're looking for people who can train or optimize models. Tell them what you've trained, built, or published, and link to it.
- **Can I enter if I work at a partner company?** Yes.
- **Do I need my own GPUs?** No. You can use your own if you have them, but the partners provide compute and API credits to every accepted participant.
- **How are submissions scored?** Outputs from the optimization tracks are rerun on the organizers' hardware and the results are measured. The other tracks are judged by White Circle and the track's partner.
- **Can I enter several tracks?** Yes. You can send a submission to as many tracks as you like.
- **Can I use work I've already done?** Yes. You can build on anything, as long as your submission uses Halo and the partner's technology for that track.
- **Who owns what I build?** You do. Entering lets White Circle and the track's partner rerun your submission and publish the results.
- **Does my submission have to be open source?** Upon submission, yes. We rerun submissions to verify them, so your code and configs have to be public. You will find additional track-specific requirements if accepted.
- **What if I can only join for part of the competition?** That’s alright; you can drop in and out as you like, as long as you submit something that runs by Dec 13.
- **What are the terms of the competition?** [Halo Competition Terms](https://whitecircle.com/halo/competition/terms.md)

## Apply by Nov 30

[Apply](https://luma.com/ykoj0t48) · [GitHub](https://github.com/whitecircle/halo)
