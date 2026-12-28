# Writing guide for the book

`docs/learn/` is a book. The owner reads it from the first chapter to the last to learn the subject, so a chapter is finished when a reader who only knows the earlier chapters can follow it and solve its exercises. Accuracy is needed for that, and it is not enough.

Read this guide before you write or review a chapter. Chapter 00 is an appendix about the tools, so only the voice and the reference rules apply to it.

## The reader

| The reader | So you |
|---|---|
| Knows Calculus 1 and 2 | Use derivatives, integrals, series and Taylor expansions freely. Give a one-line reminder of the less common ones. Prefer a calculus route when it is the clearest: an integral as the limit of a sum, a derivative to find a peak. |
| Knows basic Python | Explain numpy idioms the first time (`x[::2]`, broadcasting), not `for` or functions. |
| Has an everyday idea of sound and waves | Start from that picture and go on to the real physics. |
| Knows nothing about transforms beyond a few videos | Teach from zero: every transform, complex exponentials, linear algebra beyond a dot product, probability and statistics, signal-processing vocabulary and music theory. |

**The one rule behind the others: nothing is used before it is taught.** Each word, symbol and step comes from the table above, from an earlier chapter, or from an earlier line of the same chapter. A chapter not yet rewritten to this guide counts as having taught only what it really explains. If a chapter needs an idea whose chapter is still planned, teach the idea briefly on the spot, and replace that part with a link once the chapter exists.

## The chapter

Keep these headings, in this order (only "Side trips" is optional). They let the reader know where they are in every chapter, and let a reviewer see what is missing.

```markdown
# NN. Title

An opening question that the reader can hear, see or try in a minute, and why it matters.

## Before you start
What you need: links to the chapters that taught it.
After this chapter you can: 3 to 5 things, each one checkable ("compute a DFT of 4 samples by hand").

## The idea
Words and at least one picture. No formulas.

## An example by hand
The smallest case that shows the idea, with real numbers.

## The math
The same example again, now with symbols, then the general case.

## The code
The function in pieces, each next to the formula it computes.

## Try it
A notebook, a debugger view or a sound. First the reader writes down a prediction, then runs it,
then compares.

## Side trips
Up to 3 sections, each called "Side trip: ...", that go further where the subject is interesting.
If nothing is worth one, leave the heading out.
A side trip can also sit in an earlier section, right where its question comes up.

## Exercises
4 to 8, from easy to hard, with hidden solutions.

## In this project
Design choices with their alternatives, the comparison with librosa, tolerances, where the code is.

## What goes wrong
The mistakes a beginner makes, with what each one looks like.

## Summary
3 to 6 sentences or bullets, then one sentence that leads to the next chapter.

## Where to go next
References, by level.
```

A few of these need more detail:

- **An example by hand.** The reader can redo it with paper and a calculator. Use few samples and easy numbers: 4 samples, 8 Hz, 0.8 of a turn.
- **The math.** Say what a symbol means in words, with its unit, before the first formula that uses it. Comment a step when it uses a new idea or when its reason is not visible ("split the sum into even and odd $n$, because each half is a DFT again"). Leave routine algebra to the reader. Words such as *clearly* or *it follows that* often hide a step that needs its reason.
- **Deep dives.** A proof or detour that the rest of the chapter does not need goes in a block that can be skipped. State its result outside the block. A long one goes on a subpage.
- **Side trips.** A deep dive proves or completes something that the chapter says; a side trip leaves the topic for a related one. The book is meant for hours of reading, so depth is welcome: the chapter itself teaches, and videos and papers add to it. A side trip is self-contained, a few paragraphs long, with a figure, a sound or a small experiment when it helps. Follow what the owner is curious about: music theory, hearing, signal processing, and the maths and physics behind them. The [map of topics](https://github.com/urielsv/ChordP/issues/58#issuecomment-8083304707) gives each topic one home. Cut a side trip that teaches nothing new. The main thread, the exercises included, never needs one. History and surprising claims, about hearing above all, need a source that you opened, and the text says how solid they are.
- **Exercises.** Start with one that repeats the example with other numbers. End with one that needs a new thought. Include at least one to solve in Python. The chapter alone is enough to solve all of them. A solution shows the reasoning and says how to check the result.
- **In this project.** Our reasons, measurements and limits are worth keeping in full, but only a reader who already understands the topic can use them. That is why they come after the exercises.

Hidden solutions and deep dives use this block. It needs `markdown="1"` (without it the docs site shows raw text), and the blank lines around the content (without them GitHub does):

```markdown
<details markdown="1">
<summary>Solution to exercise 1</summary>

The tone advances $0.7$ of a turn between two samples.

</details>
```

For a deep dive the summary is `Deep dive: why the sum is zero (you can skip this)`.

## The voice

Write for a capable adult who has passed Calculus 1 and 2 and is new to signal processing. Be warm, plain and exact.

- **Spend words where the difficulty is:** a new idea, the meaning of a symbol, why a step is worth taking. Leave out what the reader does in their head: arithmetic, fractions, routine algebra. "1.6 turns is one full turn and 0.6 of the next" is too obvious to write.
- **Address the reader as "you".** Use the present tense and the active voice.
- **Give each paragraph one idea,** and start it with that idea.
- **Go from the concrete to the general.** A number, a sound or a picture comes before the definition it leads to.
- **Define a term once, in bold, in the sentence that first uses it.** Then use that same word every time, as [`GLOSSARY.md`](glossary.md) has it, and add it there if it is new.
- **Say what a result means** for the sound or the guitar, when the formula or the figure does not show it.
- **Use one analogy per idea,** and say where it stops being true.
- **Ask questions rarely.** The opening question and the exercises are enough. Elsewhere, make the statement.
- **Leave out praise and suspense** ("powerful", "magic", "surprisingly"). If something is surprising, the numbers show it.
- **Say what is hard.** "This step takes most people two readings" helps. "This is easy" does not.

### Before and after

From the math of [chapter 03](learn/03-sampling-and-aliasing/README.md), on why two tones can have the same samples.

**Before.** It is correct, and it serves someone who already knows the result:

> A continuous tone, sampled at $t_n = n / f_s$ with sample rate $f_s$:
>
> $$x[n] = A \sin(2\pi f \, n / f_s + \varphi)$$
>
> Add an integer $k$ to the frequency in multiples of $f_s$:
>
> $$\sin\!\big(2\pi (f + k f_s)\, n / f_s + \varphi\big) = \sin\!\big(2\pi f n / f_s + 2\pi k n + \varphi\big) = x[n]$$
>
> because $2\pi k n$ is a multiple of $2\pi$ for integer $n$. So $f$, $f \pm f_s$, $f \pm 2 f_s$, ... give identical samples.

**After.** The first paragraph belongs to "An example by hand", the rest to "The math":

> Sample an 8 Hz tone 10 times per second. Between two samples it advances 0.8 of a turn. But a sample only records where in the turn the sine is, and 0.8 forwards lands in the same place as 0.2 backwards. So a tone that turns backwards at 2 Hz, written $-2$ Hz, gives exactly the same samples, and nothing in them can tell you which of the two was played. The figure labels it by its speed, 2 Hz; the minus sign turns that sine upside down.
>
> Nothing here depends on 8 and 10. A tone of frequency $f$, sampled $f_s$ times per second, advances $f/f_s$ of a turn per sample, so sample number $n$ is $x[n] = \sin(2\pi n f/f_s)$. Raise the frequency by $f_s$ and the tone makes one extra full turn between samples:
>
> $$\sin\!\left(2\pi n\,\frac{f + f_s}{f_s}\right) = \sin\!\left(2\pi n\,\frac{f}{f_s} + 2\pi n\right) = x[n].$$
>
> This works only because $n$ is a whole number. Between the samples the two tones are very different; we just never look there. So $f$, $f \pm f_s$, $f \pm 2f_s$ and so on all share the same samples, and $8 - 10 = -2$ is our pair.

What changed:

- The numbers come first, so the reader knows the result before the algebra proves it.
- The words go to the two ideas: a sample records only the place in the turn, and the extra turn is invisible because $n$ is a whole number.
- Each symbol arrives with its meaning, inside a sentence.
- The algebra is one line. Its comment says what the line means, not how to do it.

## Figures, code and numbers

- **Every figure has a job.** The text before it says what to look for, and the text after it says what it shows. Its alt text describes it for someone who cannot see it.
- **Every figure can be made again** with a seeded `uv run python -m debugger.export <name>`, written in the chapter.
- **Every number is computed.** Tests in `examples/` assert the results of the example by hand and of the exercises.
- **Show at most about 15 lines of code at a time,** with names that match the symbols of the math. Link to the file for the rest.
- **Link to files outside `docs/` with their GitHub URL on `main`** (`https://github.com/urielsv/ChordP/blob/main/...`). A relative link to them is a 404 on the docs site.

## References

Videos, papers, book chapters and interactive pages. Put one in the text where it helps most, and collect them all under "Where to go next", grouped by level: **start here**, **going deeper**, **original source**. Include at least one video when a good one exists, and say so in the PR if none does.

Each one says what kind it is, who made it, what it adds to this chapter, and the length if it is a video:

- *Video, 20 min.* 3Blue1Brown, [But what is the Fourier Transform? A visual introduction](https://www.youtube.com/watch?v=spUNpyF58BY). Winds a signal around a circle and follows its center of mass, in motion.
- *Notebook.* Müller, FMP Notebooks, [Digital Signals: Sampling](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C2/C2S2_DigitalSignalSampling.html). The same ideas with other examples, in Python.
- *Paper.* Shannon, [Communication in the Presence of Noise](https://doi.org/10.1109/JRPROC.1949.232969), 1949 (paywalled; [free scan at MIT](https://fab.cba.mit.edu/classes/S62.12/docs/Shannon_noise.pdf)). Theorem 1 is the sampling theorem.

Rules:

- **Open every link before you add it,** and copy the title, the author and the year from the page. References written from memory have been wrong here: a wrong first author, and a chapter that covers another topic.
- **Point to the exact place:** the section, the page or the minute. A link to a whole book does not help.
- **Prefer free sources.** Mark the others *paywalled*, and add a free copy if the author, the publisher or a university hosts one.
- **For a paper, link to the DOI** (`https://doi.org/...`). It outlives the publisher's pages.
- **Say when a source uses another convention,** such as a different sign, scale or meaning of a word.

Then run the checker on what you changed. It asks every site and prints the real titles, so compare them with your text:

```bash
uv run python scripts/check_links.py docs/learn/NN-slug
```

`dead` means find another source. `blocked` means open it in a browser yourself. `unreachable` means try again later. For a PDF, open it to check the title.

## Before you open the PR

- [ ] The headings are the ones above, in that order.
- [ ] Every item of "After this chapter you can" is practised by an exercise.
- [ ] Every new term and symbol is explained before its first use, and the terms are in `GLOSSARY.md`.
- [ ] The example by hand and the exercises have tests, and every command in the chapter runs.
- [ ] Nothing correct was lost from the older version: design choices, measurements and limits.
- [ ] `scripts/check_links.py` reports nothing dead or unreachable, and the titles match.
- [ ] The index in `docs/learn/README.md` and the `nav` in `zensical.toml` list the chapter in its place, and the last sentence of the previous chapter's summary leads to it.
- [ ] You looked at the chapter on the docs site (`uv run zensical serve`), with the solutions open.
- [ ] A cold reader passed it.

## The cold reader

A cold reader reviews the chapter as the reader in the table above. They are not its writer, and if they are an agent they run on another model, in a new session. They get this guide, the earlier chapters and this chapter, and they run the commands that the chapter gives. Nothing else explains the topic to them: not the issue, not source files that the chapter does not show, not the writer.

A cold reader usually knows the subject already, so gaps are easy to fill without noticing. The method guards against that:

- [ ] **Read in order,** once, without looking ahead.
- [ ] **For every term, symbol and step, find where it was taught:** the table, an earlier chapter or an earlier line. If you cannot point to it, mark it, even if you know what it means. Routine algebra needs no source.
- [ ] **Mark what is too obvious:** explanations of what the table says the reader already knows.
- [ ] **Redo the example by hand** on paper, and compare every number.
- [ ] **Write down your prediction** in "Try it" before you run it.
- [ ] **Solve every exercise before opening its solution,** using only what the book has taught. Note the ones that needed something else.
- [ ] **Answer "After this chapter you can"** item by item, without looking back.
- [ ] **Read each side trip twice:** once as part of the chapter, and once asking if the chapter still holds without it, if it taught you something new, and if its source says what the text claims.
- [ ] **Follow each reference** and check that it is what the text says.

Report in a comment on the PR, and name the model or person that wrote it. List each place you marked:

| Where | Quote | What was missing | Lost, slowed or too obvious |
|---|---|---|---|
| The math, 2nd paragraph | "by orthogonality" | The word was never explained | Lost |

*Lost* means that you could not go on without knowledge from outside the book. *Slowed* means that you had to read it again. *Too obvious* means that it can go. Then list each exercise as solved, solved with outside knowledge, or not solved.

The chapter passes when nothing is marked *lost* and every exercise is solved with the book alone. The writer cuts what is *too obvious*, and fixes the *slowed* places or says why they stay. After the fixes, the cold reader checks the marked places again.
