# BarScout

**Find a great bar that actually has a table for you tonight.**

You know the problem: every "best bars near you" list shows the same ten places,
ranked by star ratings — and the good ones are booked out three weeks ahead.
BarScout answers a different question:

> *Which bar is genuinely in demand, matches the vibe I asked for, isn't faking
> its hype — **and has a table in my window?***

```bash
barscout search "quiet japanese whisky bar in the west village, friday around 8, \
                 two of us, somewhere we can actually talk" --explain
```

It searches in plain language (English and Chinese out of the box), and explains
every ranking decision it makes.

---

## Quick start (5 minutes, no API keys needed)

```bash
git clone https://github.com/Yvette-0508/BarScout && cd BarScout
pip install -e ".[dev]"
cp .env.example .env

barscout init-db
barscout seed --city nyc      # seeds 13 real NYC bars from the 50 Best list
barscout search "dark, intimate, good cocktails" --explain
```

Then run `barscout doctor` — it tells you exactly what's working, what's dark,
and which key unlocks what. The tool runs keyless so you can evaluate it, but
**the real magic needs credentials** (see [Setting up for real](#setting-up-for-real)).

---

## What does it actually do?

1. **Understands your request** — vibe ("quiet", "intimate"), occasion, area,
   party size, date and time, in natural language.
2. **Ranks bars on four separate axes** instead of one mushy score:

   | Axis | Question it answers |
   |---|---|
   | 🎯 **Fit** | Is this the kind of place you asked for? |
   | 🔥 **Heat** | Is it genuinely in demand right now? |
   | 🛡️ **Trust** | Is that demand real, or bought? |
   | 📅 **Availability** | Can you actually get in, in your window? |

3. **Measures "hot" the honest way** — not by stars (cheap to buy, stale by
   years), but by watching *how fast tables disappear* once released.
4. **Spots the cancellation jackpot** — a venue that normally vanishes but has
   a table *right now* lands at the top. That's usually somebody's cancelled
   reservation, and it's exactly the result worth having.
5. **Respects walk-in-only legends** — some of the best cocktail bars take no
   reservations at all. They get their own lane ("get there early") instead of
   being silently deleted.

## Who is this for?

- **You**, trying to plan a Friday night that isn't a compromise.
- **Developers** interested in ranking systems, anti-astroturf detection, or
  scarcity measurement — the whole scoring engine is tunable config, and the
  tests run offline with no keys.

> **Status: Phase 1.** Query parsing, the four-axis scoring engine, style
> matching, authenticity checks, Google Places enrichment, photo analysis and
> the availability snapshot loop are all implemented and tested (131 tests).
> The reservation adapters' endpoint shapes are **unverified reconstructions** —
> see [Verifying a reservation adapter](#verifying-a-reservation-adapter).
> Scarcity needs 2–4 weeks of polling before it means anything, so start
> `barscout poll` on a schedule now. See [Roadmap](#roadmap).

---

## Why this exists

Every "best bars near you" list ranks on star ratings, which is the one signal
that cannot answer the question. A rating aggregates years of opinion, so it
cannot distinguish a bar that was great in 2023 from one that is great now. It
is also the cheapest signal on the board to buy.

The honest measure of "hot" is **how fast the tables disappear**. Nobody
publishes that number, so BarScout measures it: it watches booking inventory
over time and derives how quickly slots vanish once released.

## How it works

### The four axes, kept separate

A single blended score cannot answer *"did this rank high because it suits me,
or because it is impossible to get into?"* — and those are different answers. So
four axes stay separate all the way to the output:

| Axis | Question | Source |
|---|---|---|
| **Fit** | Is this the kind of place I asked for? | review text, photos, editorial |
| **Heat** | Is it actually in demand? | slot decay, footfall, review velocity |
| **Trust** | Is that demand real or bought? | see [Authenticity](#authenticity) |
| **Availability** | Can I get in, in my window? | booking platforms |

They compose **geometrically**, not additively:

```
score = fit^a · heat^b · trust^c        (a, b, c in config/weights.yaml)
```

Multiplicative because these are conjunctive requirements. An additive score
lets a scorching bar that is wrong for the occasion win on heat alone — which is
how every "trending near you" feature ends up recommending a nightclub to
someone who asked for somewhere quiet to talk.

Availability is a **filter**, not an axis: "has a table at 8pm Friday" is not a
matter of degree.

### The trick that makes it work

Heat is computed from *historical* scarcity. Availability is read from the
*current* snapshot. So a venue that normally vanishes but happens to have a
table right now lands at the very top — which is usually somebody's
cancellation, and is exactly the result worth having.

## Authenticity

Popularity signals differ by orders of magnitude in what it costs to fake one:

| Signal | Cost to fake |
|---|---|
| Slot decay | Real bookings, real deposits, real no-shows. Self-defeating. |
| Foot traffic | Actual bodies in the room. |
| Review velocity | A few hundred dollars. |
| Star rating | A few hundred dollars. |
| Editorial coverage | A PR retainer. |

Two consequences run through the design. **Passive resistance:** the ranking
leans on the expensive signals by default (`heat.hard_share`), which is worth
more than any classifier. **Active detection:** the cheap signals still carry
information, so rather than discarding them we discount them by a trust
estimate.

Trust multiplies **only the fakeable half** of heat:

```
heat = hard_share · HARD  +  (1 − hard_share) · trust · SOFT
```

Applying trust to the whole score would punish a venue for buying reviews even
when its booking pressure is real and measured — the wrong answer, because the
bookings are the better evidence.

Seven detectors, weighted by how hard each is to fool:

- **reviews outpacing footfall** — a cheap signal contradicted by an expensive one
- **review bursts** — bought reviews arrive in batches, because they are bought in batches
- **throwaway reviewers** — accounts that exist to leave one review
- **hollow rating distribution** — all 5s and 1s; nobody pays for a considered 4-star
- **templated text** — character n-gram similarity catches light paraphrase
- **press without demand** — heavy coverage, no pressure on the door
- **staged photography** — a gallery with no customer snapshots in it

**The false positive that matters.** Every one of those also fires for a
legitimately excellent bar that opened six weeks ago: reviews arrive in a burst,
from first-time reviewers, alongside a wave of press, with no booking history to
corroborate any of it. That is what "just opened and people love it" looks like.
Age-aware damping is therefore not a refinement — without it the tool is
reliably worst at the one thing it exists for. Trust also never reaches zero on
inference alone, and a venue we know nothing about scores 1.0: silence is not
guilt.

## Style matching

Named, interpretable axes rather than an opaque embedding — `energy`,
`intimacy`, `formality`, `craft`, `novelty`, `brightness`, `density`, `scene`,
`view`. Vector similarity retrieves well but cannot explain itself, cannot be
debugged when wrong, and cannot be partially constrained.

Two rules do most of the work:

**Only the axes you mentioned are scored.** Asking for "quiet" must not
penalise a bright room. Scoring unmentioned axes is the most common way a vibe
matcher returns things that are mathematically similar and practically wrong.

**Uncertainty shrinks toward neutral, not toward bad.** A reading we barely
believe must not confidently sink a venue any more than it should confidently
promote one.

Evidence is weighted by what each source is good for. Review text is best on how
a room *feels* — and is the only source describing a busy night rather than a
photo shoot. Photos are best on what a room physically *is*: light level,
seating, crowding. Marketing copy is weighted lowest, and where copy and reviews
disagree the reviews win — that gap is itself a signal.

Contradictory evidence produces a mid value with *low confidence*, not a
confident average. A bar that is calm at 6pm and unbearable at 11pm genuinely
generates contradictory reviews, and the honest output admits it rather than
being wrong at both times of night.

## Languages

No vocabulary is hardcoded. `vibe.py` defines the style *space* — which axes
exist and what their poles mean — and `locales/*.yaml` defines how *language*
maps into it. Adding a language is adding a file; correcting a cue word never
touches the scoring engine.

Locales are **merged, not selected**, so there is no language-detection step and
a query may switch languages mid-sentence:

```bash
barscout parse "west village quiet whisky bar, friday at 8, two of us"
```

Each locale declares its own matching mode. Space-delimited languages use
word-boundary regex — without it `new` matches `newest` and `sat` matches
`saturate`. Languages without word delimiters use substring matching.

Language-specific *regex* lives in the locale files too, not just words: party-size
suffixes, numeric date forms, time-range separators, hour markers and sentence
terminators all differ per language. English needs `at` as a clock prefix
because "friday at 9" carries no hour marker of its own; other languages mark
the hour after the number instead. Hardcoding any of that in the parser would
mean every new language required a code change.

```yaml
# locales/en.yaml
axis_cues:
  energy:
    low: [quiet, calm, mellow, conversation, chill, low key]
    high: [loud, lively, buzzy, party, raucous]
```

Shipped: `en`, `zh`. Set with `BARSCOUT_LOCALES`.

## Photos

A vision model reads each photo for light level, seating, crowding, register and
view — things nobody writes down but which decide whether a room suits the
evening someone described.

The photo *mix* is also an authenticity signal, independent of content: a venue
whose gallery is entirely styled and professionally lit is being marketed rather
than visited. Somewhere people actually go accumulates mediocre phone photos of
good drinks. User photos are weighted above professional ones for environment
axes — a PR shoot is evidence about the marketing budget, not the room.

Results are cached by image content hash, so a re-run is free.

## Tuning

Every number the ranker uses lives in `config/weights.yaml`. Nothing is
hardcoded — the moment two places can define the same weight, one of them is
silently wrong.

```bash
barscout weights list
barscout weights show --profile scarcity-first
barscout weights diff default vibe-first

barscout search "..." --profile vibe-first
barscout search "..." --set compose.trust=1.4 --set heat.hard_share=0.9
barscout search "..." --weights ./my-weights.yaml
```

| Profile | For |
|---|---|
| `default` | Balanced; leans on fake-resistant signals |
| `scarcity-first` | Only what is genuinely hard to get into |
| `vibe-first` | Get the room right; hot is a tiebreak |
| `trust-strict` | Maximum astroturf discounting |
| `discovery` | Good and overlooked rather than impossible |

Profiles are **diffs over `default`**, deep-merged, so each states only what it
changes — and a new key in `default` reaches every profile automatically instead
of going quietly missing from four of them. Groups are renormalised on read, so
hand-edited weights do not have to sum to 1.

The shipped values are **priors, not findings**. The correct weights are an
empirical question whose answer differs by city and by what you personally mean
by "hot" — which is exactly why they are in a file.

The single most consequential number is `heat.hard_share`: how much of heat
comes from signals that are expensive to fake. Push it to 1.0 and the ranking
becomes nearly immune to review-buying, at the cost of going blind on venues
with no booking history.

## Install

```bash
git clone https://github.com/Yvette-0508/BarScout && cd BarScout
pip install -e ".[dev]"
cp .env.example .env

barscout init-db
barscout seed --city nyc      # 13 real NYC bars from the 50 Best list
barscout doctor               # what's wired up, what's dark, how to fix it
```

It runs with no keys — curated award lists seed real venues and the cue-word
parser handles the query — but **keyless is for evaluating the tool, not using
it.** Without credentials, three of the four axes are dark: no review text means
`fit` returns a neutral value for every venue, and no booking history means
`heat` falls back to a reputation prior. `barscout doctor` says so explicitly,
because the failure mode of a BYO-key tool is silent degradation, and a flat
ranking looks identical whether the bars are genuinely similar or you simply
never set a key.

### Setting up for real

Every credential is bring-your-own; none ship in the repo.

| Variable | Unlocks | Without it |
|---|---|---|
| `BARSCOUT_GOOGLE_PLACES_KEY` | Discovery, precise coordinates, ratings, **review text**, photos | `fit` and `trust` both dark |
| `BARSCOUT_ANTHROPIC_API_KEY` / `_OPENAI_API_KEY` / `_OLLAMA_HOST` | Full vibe extraction and query parsing | Cue-word fallback from `locales/` |
| `BARSCOUT_VISION_MODEL` | Light level, seating, crowding read from photos; staged-photo detection | Environment axes from text only |
| `BARSCOUT_BESTTIME_PRIVATE_KEY` | Foot traffic | The strongest astroturf check cannot run |
| `BARSCOUT_ENABLE_COMMUNITY_ADAPTERS` | Availability, and therefore scarcity | The whole point of the project |

Then, in order — each step reads what the previous one wrote:

```bash
barscout seed --city nyc --discover    # Google Places sweep, resolves coordinates
barscout enrich --city nyc             # ratings + review text + photo refs
barscout photos --city nyc             # vision pass over the photos
barscout profile --city nyc            # reviews + photos -> vibe profiles + trust
barscout poll --city nyc               # availability snapshot — run on a schedule
barscout search "dark, intimate, good cocktails" --explain
```

`enrich` and `photos` cost money; `profile` is offline and free, so re-run it
freely whenever the scoring changes. `poll` is the one that must be scheduled:
scarcity is a time series, and a single run tells you almost nothing. Expect
2–4 weeks before the scarcity features mean anything — start the crawler long
before the scoring that depends on it is finished.

Cost control: `--limit N` caps venues per run, `--no-evidence` fetches ratings
only, reviews and photos are fetched once per venue unless `--refresh`, photos
are capped by `BARSCOUT_MAX_PHOTOS_PER_VENUE` and cached by content hash, and
ratings are cached for `BARSCOUT_REPUTATION_TTL_DAYS` (they move on a scale of
months, so paying for them hourly is waste). Google bills Places fields in
tiers, and `rating`, `userRatingCount`, `reviews` and `photos` all sit in the
expensive ones.

Ollama is the sensible choice for the bulk work: classifying a review or
describing a room is well within a small local model, and pushing thousands of
reviews through a paid API is the fastest way to abandon a side project.

### Verifying a reservation adapter

The community adapters' endpoint paths and payload shapes are **unverified
reconstructions** — a platform's private API is exactly the kind of thing that
drifts. Check before trusting the output:

```bash
barscout probe resy --venue 12345 --date 2026-09-11
```

That prints the raw response next to `parsed_slots`. If the payload clearly
contains times but `parsed_slots` is empty, the parser needs a hint. The parsing
is deliberately shape-agnostic — it walks the whole payload looking for anything
that resolves to a time rather than reaching into an assumed nesting — so
reshuffled JSON usually costs a shrug rather than a silent zero. A silent zero
is the worst failure available here: "no availability" and "parser broke" look
identical downstream, and one of them is a lie.

## Data sources and terms

**No public API exposes bar availability.** OpenTable has no public API and gates
availability behind signed booking-partner agreements; Google removed popular
times from the Places API. So adapters are split by what they cost you:

```
adapters/official/    Documented, terms-compliant. On when a key is present.
adapters/community/   Endpoints platforms use internally but do not publish.
                      OFF BY DEFAULT.
adapters/vendor/      Paid third-party resellers. Your key, their terms.
```

Automated access to reservation platforms generally violates their Terms of
Service. Community adapters therefore require an explicit opt-in
(`BARSCOUT_ENABLE_COMMUNITY_ADAPTERS=true`) and print a notice when enabled — an
opt-in nobody noticed is not an opt-in. Rate limits are conservative, backoff is
exponential, the User-Agent is identifiable, and caching is aggressive.

**BarScout is a read-only observer. It does not book, hold, modify or cancel
reservations, and pull requests adding that capability will be declined.**
Reservation sniping turns a useful tool into a burden for the venues it depends
on, and is the usual reason projects like this disappear.

## Bars are not restaurants

Some of the best cocktail bars in any city **take no reservations at all** —
in New York that includes several of the very top of the North America 50 Best
list. If availability were a hard filter, the ranking would systematically
delete the best bars in it.

So `reservation_model` is a first-class enum, never a nullable field:

- `reservable` — availability pipeline applies
- `hybrid` — walk-in bar plus bookable tables (most common)
- `walkin_only` — will never produce a slot; scored on footfall and reputation,
  shown in its own lane with a "get there early" framing

Results are returned in lanes rather than one list, because the alternatives are
not comparable:

```
Just opened up (likely a cancellation)
Bookable now
Walk-in only — no reservations exist
Hot but nothing open in your window
```

## Roadmap

| Phase | | |
|---|---|---|
| **0** | Query parsing, scoring, style, authenticity, award seeding | done |
| **1** | Places enrichment, vibe/trust pipelines, availability adapters + snapshot loop | done |
| **2** | Verify adapter shapes against live payloads; accumulate history; `barscout backtest` | next |
| **3** | Cancellation alerts (Telegram / webhook), drop-time sampler for `drop_absorption` | |
| **4** | BestTime foot traffic, multi-city, web UI, docker-compose | |

Phase 1 is where the tool becomes genuinely useful; Phase 2 is where it becomes
correct. Scarcity needs time to accumulate, so the crawler should start running
long before the scoring that depends on it is finished.

`drop_absorption` — the sharpest of the four scarcity features — needs a sampler
that clusters requests around the release times in `cities/*.yaml`. The plain
`poll` loop cannot measure it, because absorption is about what happens in the
minutes *after* inventory drops.

Phase 2 ships `barscout backtest`. Composite scores are dangerous precisely
because they always produce a number that looks authoritative: hold out the last
two weeks, label whether each venue's prime window sold out ≥3 days ahead, and
measure whether the score predicts it. Until that has run, the weights are
guesses — and a scoring formula nobody has validated is just several numbers in
a trench coat.

## Development

```bash
pytest                 # 131 tests, no API keys required
ruff check src tests
```

Tests run entirely offline. Contributors should not
need a billing account to run the suite — a project whose tests require paid
credentials receives no pull requests.

## License

MIT
