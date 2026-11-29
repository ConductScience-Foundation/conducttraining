# ConductTraining Style Guide

Version **1.0.0**, 2026-11-29. Owner: ConductScience.  
Applies to: `conducttraining/ui/index.html`, CLI copy (`conducttraining/cli.py`), generated reports (`conducttraining/metrics.py`), and public documentation.

Builds on the ConductScience family style standard: plain, scientific, keyboard-first, and contrast-verified under WCAG 2.2 AA.

---

## 1. Readers and Tasks

| Surface | Reader | Primary task |
| --- | --- | --- |
| Flashcard web app (`ctrain cards`) | Domain raters (clinicians, neuroscientists, veterinary observers, ML engineers) on desktop or phone | Read one card, inspect highlighted spans or image evidence, press `1`-`9` (or tap a thumb button) in under 3 seconds, and undo (`Z`) or flag (`F`) mistakes without touching a mouse |
| CLI (`ctrain`) | Engineers and researchers building datasets | Run Tier-1 rules, Tier-2 blind LLM juries, splits, psychometric scoring, and Colab notebook export from plain JSONL files |
| Benchmark receipt (`ctrain score`) | Principal investigators, peer reviewers, and grant panels | Verify sample sizes, zero-leakage group splits, Cohen's or Fleiss' kappa, Wilson 95% intervals, and SHA-256 content hashes |

---

## 2. Voice and Copy Rules

- **Voice:** matter-of-fact, plain, short, and scientific. Lead with what the rater or researcher does.
- **Banned in UI and customer copy:**
  - em dashes (use colons, commas, parentheses, or separate sentences);
  - the formula "it's not X, it's Y";
  - inflated marketing words such as *revolutionary*, *world-class*, *empower*, *unlock*, *seamless*, and *actionable insights*.
- **Claims:** report exact counts, observed agreement, kappa, and Wilson 95% confidence intervals computed from records. Never claim regulatory clearance or diagnostic status; scores and labels are research and engineering measures.
- **Full URLs:** always write complete `http://` or `https://` addresses in tables, documentation, and CLI output; never truncate paths with ellipses.
- **Blind review:** during human rating (`?reviewer=<id>`), LLM jury votes stay hidden on the active flashcard so raters are never anchored by model guesses.

---

## 3. Color Tokens and Light / Dark Modes

`conducttraining/ui/index.html` ships with ConductScience **Light mode** (warm sand stage, white card, signature yellow primary fill, crisp charcoal ink) and **Dark calibration mode** (charcoal slate stage for dark-room microscopy, radiology, and behavioral video frame review), toggled via the header switch (`T` hotkey or button) and persisted in `localStorage`. Never place raw hex values outside `:root` and `[data-theme="dark"]` token blocks.

### Light Mode Tokens (`:root`)

| Role | Token | Value | Use |
| --- | --- | --- | --- |
| Primary fill | `--ct-primary` | `#F8D458` | Active badges, progress bar fill, primary CTA fill, wordmark highlight |
| Primary hover | `--ct-primary-hover` | `#EFC232` | Hover state on primary yellow fills |
| On primary | `--ct-on-primary` | `#10141A` | Only text/icon color permitted on `--ct-primary` (12.80:1 contrast) |
| Primary pale | `--ct-primary-pale` | `#FAEDBE` | `<mark>` keyword/quote highlight fill on light cards (15.76:1 with ink) |
| Stage background | `--ct-bg` | `#FBFAF6` | Warm sand viewport background |
| Card surface | `--ct-surface` | `#FFFFFF` | Flashcard stage, header bar, and shortcut sheet |
| Subtle surface | `--ct-surface-alt` | `#F4F2EC` | Keycap wells, metadata pills, and A/B sub-panels |
| Ink | `--ct-ink` | `#10141A` | Primary passage text, headings, key labels, focus ring |
| Muted text | `--ct-muted` | `#525866` | Eyebrow labels, pace counter, metadata captions |
| Hairline border | `--ct-line` | `#E2E0D8` | Decorative panel dividers |
| Control border | `--ct-control-border` | `#575C66` | Interactive choice buttons and inputs (>= 3:1 contrast) |
| Focus ring | `--ct-focus` | `#10141A` | 2 px solid outline with 2 px offset |
| Semantic status | `--ct-success` / `--ct-error` / `--ct-info` | `#15803D` / `#B91C1C` / `#1D4ED8` | Paired with explicit words (Saved, Flagged, Error), never color alone |

### Dark Calibration Mode Tokens (`[data-theme="dark"]`)

| Role | Token | Value | Use |
| --- | --- | --- | --- |
| Primary fill | `--ct-primary` | `#F8D458` | Progress fill, active badges, focus outline on dark surfaces (9.66:1) |
| Primary hover | `--ct-primary-hover` | `#FBE07A` | Hover state on primary yellow fills |
| On primary | `--ct-on-primary` | `#10141A` | Text on yellow fills |
| Primary pale | `--ct-primary-pale` | `#3D3414` | `<mark>` span highlight background with `#FFF6D6` text |
| Stage background | `--ct-bg` | `#10141A` | Deep low-glare background for vision and night sessions |
| Card surface | `--ct-surface` | `#181D26` | Elevated flashcard stage |
| Subtle surface | `--ct-surface-alt` | `#222834` | Keycap badges, side-by-side DPO option panels |
| Ink | `--ct-ink` | `#F5F6F8` | Primary passage text and headings (14.8:1 on surface) |
| Muted text | `--ct-muted` | `#A4ABB8` | Eyebrow labels and telemetry counters (6.2:1 on surface) |
| Hairline border | `--ct-line` | `#2C3342` | Card and header dividers |
| Control border | `--ct-control-border` | `#7D8697` | Choice button borders (>= 3.4:1 on surface) |
| Focus ring | `--ct-focus` | `#F8D458` | 2 px yellow outline with 2 px offset |

---

## 4. Typography and Spatial Layout

- **Fonts:** `'Outfit'` (with `'Segoe UI'`, `system-ui` fallback so offline lab machines render cleanly without internet) for headings, counters, and wordmark; `'Plus Jakarta Sans'` / `system-ui` for high-legibility passage reading; `'JetBrains Mono'` / `ui-monospace` strictly for keycaps (`1`..`9`, `Space`, `Z`, `F`), SHA-256 prefixes, and millisecond timers.
- **Passage readability:** Card passage text uses `1.125rem` (18 px) to `1.25rem` (20 px), line-height `1.65`, maximum measure `68ch`, so 2-sentence passages scan in a single foveal sweep.
- **Zero scroll on standard cards:** Desktop (1280x800) and mobile (375x812) fit header telemetry, card body, and choice dock within one viewport (`100dvh` layout with scrollable inner card body only when passages exceed 8 lines).
- **Touch & Keyboard Parity:**
  - Every choice button is at least **48 px tall** and anchored in the bottom thumb zone on mobile (`<= 768 px`).
  - Desktop hotkeys: `1`-`9` record choice immediately and advance; `Space` skips as unsure; `Z` undoes the last action and restores that card; `F` flags a malformed item; `ArrowLeft` / `ArrowRight` navigate reviewed history; `T` toggles Light/Dark mode; `?` toggles the keyboard reference sheet.
  - Errors always display an explicit message and a retry button while preserving any unsent judgment in memory.
