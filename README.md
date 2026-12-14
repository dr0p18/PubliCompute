<p align="center">
  <img src="logo.svg" alt="PubliCompute logo" width="160">
</p>

<h1 align="center">PubliCompute</h1>

<p align="center">
  <b>PubliCompute</b> is a network of (smaller) gaming GPUs that run large language models together.<br>
  Connect to the network to use models that don’t fit in your GPU’s memory, <b>for free</b>.
</p>

<p align="center">
  <a href="https://publicompute.com">Website</a> ·
  <a href="#start-here">Install</a> ·
  <a href="#privacy-of-your-prompts">Privacy</a> ·
  <a href="#community-todo">Community TODO</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

A model that does not fit on one card is split into stages and distributed across multiple GPUs, forming a **Chain**.
While your GPU contributes to a Chain, you can use its model for free. Each contributing account gets
one reserved conversation. Other conversations can borrow spare capacity between turns.

This project would not exist without **llama.cpp and GGML**: read the
[acknowledgements](#acknowledgements-to-llamacpp-and-ggml) below.

## Status

**Linux beta, by invitation.** Get your invite code by registering on
[publicompute.com](https://publicompute.com). Things change fast, and the network is small: expect
rough edges, and tell us about them in [GitHub issues](https://github.com/dr0p18/PubliCompute/issues).

## Supported hardware

- **NVIDIA GPUs with 8 GB or more**, Turing (RTX 20) and newer.
- **Linux x86_64** with systemd. Windows via WSL2 is on the [community TODO](#community-todo).
- **NVIDIA driver 535 or newer** (570 or newer for RTX 50 cards) and an **x86-64-v3 CPU**.
- **A decent internet connection**: about 100 Mbit/s up and down, and under
  60 ms to the other nodes. Chains are generally built inside one region to
  keep latency down.

## Start here

```sh
curl -fsSL https://publicompute.com/install.sh -o install.sh && sh install.sh
```

The installer asks for the **link code** that comes with your invitation,
verifies the signature of `SHA256SUMS` and the package against it, installs the agent as a system
service and connects your card. Run it again with `--relink` to move the card
to another account.

Choose Qwen4 during setup, or run `publicompute use qwen4` afterwards. Once the weights
have downloaded and a Chain is ready, sign in and try your first conversation.

```sh
publicompute status
publicompute login
publicompute chat "What is a GPU good at?"
```

## Everyday use

```sh
publicompute                   # open the live terminal view
publicompute status            # check your GPU, downloads and Chain
publicompute use qwen4         # request the standard model
publicompute free              # let your GPU help fill a Chain
publicompute custom --help     # create or join an invitation-only room
publicompute serve             # start the local HTTP API for coding tools
publicompute pause             # leave the network
publicompute start             # resume
publicompute uninstall         # remove everything, keep or delete the models
publicompute login             # sign in to chat from the terminal
publicompute chat              # chat with your model, or: publicompute chat "question"
publicompute --version         # client and agent versions
```

## Models and coding tools

The standard model is **Qwen4-35B-A3B** in GGUF Q4_K. You can also create a custom
room for a group of people you invite. Run `publicompute custom create qwen4` to use
the standard model, or supply a supported GGUF URL. Share the room code privately.

For coding tools, run `publicompute login` and leave `publicompute serve` running.
Use `http://127.0.0.1:8421/v1` for OpenAI Chat Completions or
`http://127.0.0.1:8421` for Anthropic Messages. The listener runs on your computer.
Your prompts, including code and tool output, travel through the Chain.
Read [Privacy of your prompts](#privacy-of-your-prompts) before connecting an editor.

## How it works

1. **The agent** runs on your PC as a background service. It downloads the
   model files, reports available capacity and starts your stage. You can
   pause it at any time.
2. **The coordinator** finds nearby nodes with enough combined GPU memory and
   assigns each one a range of layers. You may need to wait for other nodes.
3. **The Chain** passes intermediate results from one stage to the next.
   The last stage produces the output used to select the next token.

## Speed

Speed depends on the GPUs in your Chain, the round-trip time between them,
the length of your conversation and how many people are using the Chain.
When reporting a measurement, include all four and separate time to first
token from tokens per second during generation.

## Privacy of your prompts

Read this before sending anything personal.

- **The service and the nodes that serve your request can read sensitive data.**
  The coordinator handles messages. The first stage receives your prompt as tokens
  and the last stage produces the answer. These are home PCs run by other people.
- **The stages in the middle receive hidden states.** These can reveal information
  about the original tokens. Treat the whole Chain as able to read your prompts.
- So **do not send passwords, personal data, or anything confidential**. Use
  PubliCompute for what you would not mind a stranger reading.
- A room code controls who joins. Choose hosts you trust with the contents of your requests.

As the network grows, we plan to look at schemes such as **Cascade**, which
split the computation of every token across many nodes so that no single node
sees the whole of it. They need many more nodes and much more bandwidth than a
young network has, so they remain a goal for now.

## Motivations

- There are many perfectly capable gaming GPUs held back by their VRAM when
  running local LLMs. We aim at enabling these users to enter the realm of local(-ish) inference.
- Before some other genius decides we shouldn’t have any computing power of our own, we should get organized.
- **Running open models should not require a datacenter, or a subscription. AI is getting too powerful to be a closed
  product. Demand democratization.**

## AI full disclosure

This software is developed with **strong assistance from AI coding agents**,
with humans leading the ideas, the design, the testing and the debugging. We
say this openly because it shaped how the project was built. If you are not
happy with AI-developed code, this software is not for you. The
acknowledgement below is equally important: this would not exist without
`llama.cpp` and GGML, largely written by hand.

## Acknowledgements to llama.cpp and GGML

The engine is a **small fork of [llama.cpp](https://github.com/ggml-org/llama.cpp)**:
a set of patches in `engine/patches` that let a process load and run only a
range of layers of a GGUF model, and pass the hidden state to the next stage.
Everything else, the kernels, the quantization formats, the GGUF ecosystem, is
the work of Georgi Gerganov and the llama.cpp contributors. We are grateful,
and the patches keep their MIT license.

## Acknowledgements to antirez and DwarfStar

The idea for PubliCompute came from studying [DwarfStar](https://github.com/antirez/ds4), the inference engine by
antirez. I’d like to thank him for his indirect contribution to the project.

## What is open source

This repository contains the PubliCompute software that runs on your node.
It includes the client, agent, Chain stage, protocol definitions, installer,
engine patches and [Linux package build](tools/pacchetto/README.md).
The package also uses NVIDIA runtime libraries. The coordinator and scheduler
run on our servers and remain private.

## Community TODO

Pick a task below and [open an issue](https://github.com/dr0p18/PubliCompute/issues)
or join an existing one. The [source map and test commands](CONTRIBUTING.md) cover
the parts you can work on without joining the network.

| Task | Where to start | What to send |
| --- | --- | --- |
| Test a narrow terminal | [Terminal tests](client/src/tests.rs) | A test with a long room ID and a 30-column window. Show that rows fit and the action keys stay readable. |
| Test a coding client | [Local API](client/src/serve.rs) | A minimal request with synthetic data, the client version and the expected and actual streamed response. Add a regression test for any fix. |
| Check Linux installation | [Installer tests](tools/install/prova-install.sh) | A report with the distribution, GPU, driver and results for install, restart and uninstall. Remove private data. |
| Document Windows via WSL2 | [Linux installer](install.sh) | A reproducible guide from a clean WSL2 installation through GPU detection, service startup and removal. List any manual steps. |
| Automate WSL2 setup | [Service unit](tools/install/publicompute-agent.service) | After the guide is tested, propose a PowerShell installer that checks prerequisites and can safely run twice. |

## Contributing

Contributions are welcome, especially bug reports from real hardware and lines.

- Please open an issue before a pull request that adds a feature, so we can
  discuss it first.
- Send pull requests to the `dev` branch, not `main`.
- Follow the existing style: simple code, comments that explain why, no
  abstractions without a reason.
- By contributing you agree that your work is released under the license of
  the files you change.

Read [CONTRIBUTING.md](CONTRIBUTING.md) before sending a pull request.

## License

The app, the agent, the Chain stage and the installer are released under the
[Apache License 2.0](LICENSE). The engine patches in `engine/patches` are released
under the MIT license, like llama.cpp. "PubliCompute" and the logo are not covered
by these licenses.
