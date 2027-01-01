# echelon3 — agent plugins

Marketplace-installable plugins that teach AI coding agents to use
[echelon3](https://github.com/veryviolet/echelon3), a config-driven PyTorch training
framework. One skill (`plugins/echelon3/skills/echelon3/SKILL.md`) is published
for five agent harnesses: Codex (`.agents/plugins/marketplace.json`), Claude Code
(`.claude-plugin/marketplace.json`), Grok (`.grok-plugin/marketplace.json`), Kimi Code
(`kimi.plugin.json`), and OpenClaw (`plugins/echelon3/openclaw.plugin.json` + marketplace).

## Codex

```bash
codex plugin marketplace add veryviolet/echelon3-agent-skills
codex plugin add echelon3@veryviolet
```

Verified: `codex plugin list` → `echelon3@veryviolet  installed, enabled`.

## Claude Code

```
/plugin marketplace add veryviolet/echelon3-agent-skills
/plugin install echelon3@veryviolet
```

Verified: `claude plugin details echelon3` → `Skills (1) echelon3`.

## Grok

```bash
grok plugin marketplace add veryviolet/echelon3-agent-skills
grok plugin install echelon3 --trust
```

Verified: `grok plugin details echelon3` → `echelon3 v0.1.25`, 1 skill dir.

## Kimi Code

```bash
/plugins install https://github.com/veryviolet/echelon3-agent-skills
/reload
```

The root `kimi.plugin.json` exposes the same shared skill to Kimi Code.

## OpenClaw

### ClawHub registry

The shared skill is published as `@veryviolet/echelon3` and passed its security
audit. Install the verified 0.1.25 release:

```bash
openclaw skills install @veryviolet/echelon3 --version 0.1.25
```

Registry page: <https://clawhub.ai/veryviolet/skills/echelon3>.

### GitHub marketplace

```bash
openclaw plugins marketplace list veryviolet/echelon3-agent-skills
openclaw plugins install echelon3 --marketplace veryviolet/echelon3-agent-skills
```

OpenClaw loads `plugins/echelon3/` as a compatible bundle (using the shared marketplace
and `plugins/echelon3/openclaw.plugin.json` for display metadata) and exposes the
`echelon3` skill.

Verify:

```bash
openclaw plugins inspect echelon3
openclaw skills info echelon3
```

## Real agent demo

A 32-second OpenClaw run shows the agent writing a config, training with the
public echelon3 wheel, and verifying a `0.9688` best-checkpoint accuracy:
[MP4](https://github.com/veryviolet/echelon3/blob/master/docs/assets/echelon3-agent-demo.mp4)
and [evidence log](https://github.com/veryviolet/echelon3/blob/master/docs/assets/echelon3-agent-demo.md).

## Layout

```
kimi.plugin.json                         # Kimi Code plugin manifest
.agents/plugins/marketplace.json         # Codex marketplace
.claude-plugin/marketplace.json          # Claude marketplace
.grok-plugin/marketplace.json            # Grok marketplace
plugins/echelon3/
  .codex-plugin/plugin.json              # Codex plugin manifest (skills: ./skills/)
  .claude-plugin/plugin.json             # Claude plugin manifest
  .grok-plugin/plugin.json               # Grok plugin manifest
  openclaw.plugin.json                   # OpenClaw plugin metadata (bundle display name/version)
  skills/echelon3/SKILL.md               # shared skill (the echelon3 usage guide)
echelon3-core.md                         # source of the skill content
```

Plugin manifests share one version. Edit `echelon3-core.md`, then copy that body
under the existing frontmatter of `SKILL.md`.
