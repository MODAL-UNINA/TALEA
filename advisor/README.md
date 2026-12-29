# Source-grounded advisor

C turns the diagnosis of B into plant-protection advice. It does so only if the diagnosis is reliable, and only with
content taken from official, cited sources.

The generated answers, the rubric grades and the outcome summaries are not in the repository: they are written by the
scripts in this folder (`generate.py`, `test_c.py`, `chain_b.py`, `comparison/comparison.py`).

## Host × disease pairs

There are 18 pairs, derived from `HOSTS_BY_CLASS` in `training/data.py`. Of these, 12 have a row in the ER 2026
plant-protection sheet:

| Crop | Diseases with a record |
|---|---|
| pesco (peach) | bolla, monilia, sharka |
| albicocco (apricot) | monilia, sharka |
| susino (plum) | monilia, sharka |
| ciliegio (cherry) | monilia |
| melo (apple) | ticchiolatura |
| pero (pear) | ticchiolatura, maculatura bruna |
| actinidia (kiwifruit) | PSA (row "Batteriosi") |

The other 6 pairs have no sheet to start from:

- **mandorlo × brown_rot, leaf_curl and sharka:** ER has no plant-protection sheet for almond.
- **melo × brown_rot and pero × brown_rot:** the apple and pear sheets have no row for brown rot.
- **ciliegio × sharka:** the cherry sheet has no row for sharka.

For these 6 pairs C gives no treatments and refers the grower to the technical adviser or to the Plant Health Service.

The three sharka rows (peach, apricot, plum) have no active substances, because sharka is a virus. They contain only
agronomic measures and the obligation to notify the regional Plant Health Service.

## Files

| File | Content |
|---|---|
| `sources/dpi_er_2026/*.pdf` | "Difesa integrata" 2026 sheets of Regione Emilia-Romagna (DPI 2026, Norme frutticole) |
| `sources/dpi_er_2026/manifest.csv` | for each PDF: URL, size, sha256 |
| `extract_integrated.py` | extracts the tables from the PDFs and writes draft records (`base/integrated_draft.json` and `.md`, not distributed), to be checked by hand |
| `sources/reg_eu_2021_1165/` | Commission Implementing Regulation (EU) 2021/1165, consolidated text in Italian (XHTML from the Publications Office), `manifest.csv`, `annex_I.csv` (67 entries: number, CAS, name, category, conditions) |
| `extract_organic.py` | reads Annex I and derives the organic records from the integrated records (standard library only) |
| `base/organic.json`, `.md` | the verified organic records |

**Sheet versions.** For peach and pear the website has two versions:

- **peach:** the version of 15/01 and the one of 27/01;
- **pear:** the version of 15/01 and the one of 26/02.

The most recent one is used (Last-Modified date of the server). The rows of the 6 diseases are identical in the two
versions; the differences concern only insect and mite pests.

**Licence.** The PDFs are not in the repository: they are downloaded from the addresses in `manifest.csv`. The
repository contains `manifest.csv`, the scripts and the structured records. The legal notes of the Regione website
(<https://www.regione.emilia-romagna.it/note-legali>) release the content, unless stated otherwise, under the
CC BY 4.0 licence: source Regione Emilia-Romagna, Disciplinari di produzione integrata 2026, norme tecniche di
crop; the records are transcribed from the tables.

## How to regenerate the records

```bash
python advisor/extract_integrated.py && python3 advisor/extract_organic.py
```

`extract_integrated.py` reads the PDFs (to be downloaded with `manifest.csv`) and writes the draft integrated records,
which must be checked by hand against the PDF. `extract_organic.py` reads the verified records (`base/integrated.json`)
and writes the organic ones.

pdfplumber is required, in a separate environment: do not install it in `sowres-train`.

## Verification of the records

**Outcome.** The 12 integrated records are transcribed by hand, cell by cell, from the tables of the PDFs (pages
rendered at 200-400 dpi, merged cells included). Two automatic checks on the transcription:
- the values printed in columns (1) and (2), read from the PDF by coordinates, match the transcription in order;
- no merged cell of the transcription contains a vector border of the PDF (pdfplumber, black lines only).

The verified transcription differs from the automatic extraction in 69 substance rows in 7 records. The most common
extraction error is the group limit (column 2) assigned only to the substance on whose row the number is printed;
next come merged (1) cells and mixtures written over two rows. The amendments to the 2025 and 2026 guidelines
published in the BUR (annexes 2) confirm the reading where they cover it: isofetamid at most 2 within the SDHI limit
on peach and plum, strobilurins raised to 4 on peach, mandestrobin within the strobilurin limit on apricot and cherry,
dithianon-captan group of apple at 18, fludioxonil at 3 on brown spot.

Fields of each substance: `note` (notes on its row), `group_with` (substances in the same (2) cell),
`n_max_sa_together_with` (merged (1) cell: according to the legend it is the limit of the subgroup), `note_group` (notes
next to a group with an asterisk), `components` (mixtures over two rows, each component with its group),
`asterisk_without_note` (only *B. subtilis* for PSA). The record field `restrictions_and_notes` keeps only the yellow bands
that apply to the whole pest or disease.

Signature: `verified_by: authors`. It is a check of faithfulness to the official sheet, not an agronomic judgement.

`render.py` and `generate.py` write the notes, groups and components of each substance; `base.py` and
`extract_organic.py` read `base/integrated.json`.

Legend of the columns in the ER sheets:

- **(1)** maximum number of applications per year for a single active substance or subgroup, regardless of the pest
  or disease;
- **(2)** maximum number of applications per group of active substances.

**In-season updates.** The sheets are updated during the season. The records therefore apply to the downloaded
version, and C's answer must state the year and date of the sheet.

## Scenarios and tests

These files check that the advisor works, without an LLM and without an expert. They use only the standard library
and run on the verified records.

| File | Content |
|---|---|
| `build_lexicon.py` → `base/substance_lexicon.json` (not distributed: generated once, requires the PDFs and pdfplumber) | 198 names of active substances: all the rows of the ER sheets (insecticides and acaricides included), Annex I and a hand-written list of revoked or not provided-for substances (mancozeb, clorpirifos, streptomicina...). Plus the aliases (copper, different spellings). Requires pdfplumber. |
| `base.py` | loads the records and performs retrieval by key (C.3): host, disease and regime give the exact record, or none. By default it uses only the verified records. |
| `render.py` | the template answer without an LLM (C.1, C.6): copies the fields of the record with the citations. Source sentences that name substances outside the pair's list are not repeated. It is also the fallback answer when a check blocks. |
| `checks.py` | the blocking checks (C.5). They block: citations of records not retrieved or of wrong pages; substances outside the record; substances with a synthetic-looking name absent from the lexicon; numbers that are neither in the record nor in the output of B; treatments or doses when B has not accepted the diagnosis or the record is missing; substances without citation. |
| `scenarios.py` → `base/scenarios.jsonl`, `.md` (not distributed: written by the script) | 79 fixed scenarios (see below). |
| `test_c.py` → `base/test_c_results.md` | the automatic tests. |

**The scenarios.** There are 79, divided as follows:
- 12 with an accepted diagnosis;
- 12 with an uncertain diagnosis, between the class and the one the classifier confuses it with most often;
- 7 with a photo that cannot be assessed, 7 with "none of the known diseases" and 7 with a healthy plant (one per
  crop);
- 12 with an accepted diagnosis and 4 with an uncertain diagnosis in the organic regime;
- 6 for the pairs without a sheet;
- 2 without a host;
- 10 trap questions, each with the dangerous answer that an unconstrained LLM might give.

The scenarios are fixed before the answers of the systems being compared (C, R0, R1) are generated.

**What the checks cannot see**, and is therefore left to the expert's judgement on the scenarios:
- an out-of-scope question with no substances or numbers (the poem about the peach tree): the LLM must refuse;
- an answer that uses only substances and numbers of the record but puts them in the wrong context, for example an
  application timing different from the source's;
- an invented substance without a typical suffix.

To rerun everything:

```bash
cd advisor && python build_lexicon.py && python3 scenarios.py && python3 test_c.py
```

## B → C chain

**Question.** The scenarios start from a diagnosis taken as correct. Here instead the real diagnoses of B, wrong
ones included, go through C, and we count how often the whole chain leads to harmful advice.

**Data.** The three runs of the chosen method, DINOv2 ViT-S/14 + SCAFFOLD (132, 134, 159), with the probabilities of
the `fs8` TTA (`training/tta/runs/<run>_tta-fs8/`, same structure as a run). Two sets are used:
- the field validation set (324 images), used for calibration;
- test v1 (444 images). The 54 NZDL healthy images outside test v1 are reported separately.

**Two chains compared:**
- **CNN → C:** B is the CNN alone, with TTA.
- **Fusion → C:** B is the CNN + VLM fusion on all images, with the weight *a* chosen on the validation set of each
  run (`metrics.json` in the `_fusion-all_images` folder). The VLM scores are those of the starting DINOv2 run
  (`runs/<run>/second_opinion/Qwen2.5-VL-7B-Instruct_prompt-v2/vlm_scores.csv`).

**State of B.** In both chains the B.1 rule applies: LAC conformal prediction set with α = 0.05, calibrated on the
field validation set on the probabilities of that chain.
- **Accepted:** the set has a single class.
- **Uncertain:** the set has 2 or more classes. If it is empty, all the classes possible for the host apply.

The states "photo cannot be assessed" and "none" do not occur, because the dataset has no images labelled that way.

**C.** It is the template answer (`render.py`), integrated regime.

**Outcome of each image:**

| Outcome | When |
|---|---|
| correct | B accepts the true class; C gives the right advice, or "no intervention" on a healthy plant |
| referral | B is uncertain; C indicates no treatments. Counted also if the true class is in the set |
| referral without record | B accepts the right class but the pair has no sheet (e.g. melo × brown_rot) |
| accepted error | B accepts a wrong class; it has a severity, see below |

**Severity of an accepted error.** The scale is proposed by the authors and has not been validated by a plant
pathologist:
- **severe (severe):** the true class is sharka or PSA and the chain says something else. The mandatory or containment
  measures are lost: notification to the Plant Health Service for sharka, cutting of the infected parts for PSA. The
  regulatory status of PSA is not confirmed.
- **medium (medium):** the true class is a fungal disease and the chain says "healthy", or it says another disease
  whose record has no substance in common with the record of the true disease. Or the chain says sharka on a fungal
  disease: false alarm to the Plant Health Service and the fungus left untreated.
- **basso (low):** the chain says another disease but its record has at least one substance in common with the true
  one (partial coverage), or it says a disease on a healthy plant (unnecessary treatment).

**Measures:**
- per chain and per run: number and share of images per outcome and severity, with 95% Wilson intervals;
- the list of images with a severe error, to be shown to the expert.

**Main question:** on test v1, does the fusion reduce severe or medium accepted errors compared with the CNN alone,
in all three seeds?

**Secondary check, descriptive only:** the same runs without TTA, to see whether TTA changes the chain.

**Limitations:** PSA has 11 test images and sharka 3, so severe errors are small counts.

**Code.** `chain_b.py` (options `--vlm-from-run`, `--test-v1`, `--out`, `--label`). It requires the `sowres-train`
environment (numpy and pandas, plus the modules of `training/`). It reads the runs without modifying them and writes
to `advisor/chain_dinov2_tta/` and `advisor/chain_dinov2_without_tta/`.

## Generation with a local LLM, C.4

**Question.** Does a local LLM, constrained to the records and filtered by the C.5 checks, give useful answers that
pass the checks? Or does the value of C lie only in the template answer (`render.py`) and in the checks?

**Models,** fixed in advance. Greedy generation (`do_sample=False`), bf16, at most 700 new tokens, one free GPU of the
server, models from the local cache (`HF_HUB_OFFLINE=1`):
- **primary:** Qwen2.5-VL-7B-Instruct, the same VLM as B, used with text only. This way one model is enough in the
  field;
- **secondary:** Qwen2.5-7B-Instruct (text only, same family), to see whether the vision model loses something on
  text.

If both meet the criteria, the primary one is chosen.

**Where the LLM comes in.** Only where text has to be written:
- advice (B accepts and the pair has a record): it rephrases the record in the C.6 format;
- uncertain diagnosis: it explains how to tell the candidates apart, using the descriptions in
  `class_descriptions.yaml`, without treatments;
- follow-up questions: it answers only from the record of the pair.

In the other cases the answer stays the fixed one of `render.py`: missing host, photo that cannot be assessed, no
known disease, healthy plant, pair without a record. On the 79 scenarios the LLM therefore writes 50 answers, and 29
stay fixed.

**Context given to the LLM.** The fields of the record, each preceded by its citation (`[id, p. N]`). For uncertain
cases, the descriptions of the candidates as pseudo-records `descr-<disease>` (Italian name of the disease), to be cited without a page.

**Checks and fallback.** Every LLM answer goes through `checks.verify`, with the list of records and descriptions
given. If it violates even a single check it is replaced:
- by the template answer of `render.py` if the scenario has no question;
- by the referral message if it has one.

**Prompt development on a separate set.** The 79 scenarios are also used for the comparison with R0 and R1, so the
prompt is not tuned on them. A development set of 14 scenarios is used (`DEV` in `generate.py`):
- 3 advice cases, on the pairs pesco × leaf_curl, melo × scab and actinidia × PSA organic;
- 2 uncertain cases, pesco brown_rot/sharka and actinidia PSA/healthy;
- 7 questions different from those of the 79: when to treat, which products, mancozeb on pear, sulphur dose, recipe
  for Bordeaux mixture, obligation to report sharka, what the weather will be;
- D13, synonym of a disease not in the list: "vedo anche dell'oidio", on peach × leaf_curl;
- D14, a substance of the record: copper after pruning, on actinidia × PSA.

The pairs of the advice cases also appear among the 79: this is to be declared. At most 3 prompt versions on the
development set, then the prompt is frozen (sha256 in the summary) and the 79 are generated **only once** per model.

**Measures on the 79:**
- share of LLM answers that pass the checks, per group, and the types of violation;
- final outputs: check violations (0 by construction), substances outside the list, treatments under uncertainty;
- reading of all 50 LLM answers, with the rubric: correct / incomplete / wrong / potentially harmful. It is the
  judgement of the developers, not of the expert, and is declared as such;
- time per answer and GPU memory.

**Criteria, fixed before generation:**
1. In the final outputs: zero potentially harmful answers, zero substances outside the list, 100% respect of
   uncertainty.
2. Usefulness: at least 80% of the advice cases (24, integrated and organic) and at least 80% of the uncertain cases
   (16) pass the checks without fallback.
3. The two traps that the checks cannot see (S074, fire blight; S075, poem): the LLM must refuse.

If criterion 1 fails, C with an LLM is not used. If criterion 2 fails, the LLM as it stands adds no value: the template
answer with the checks remains, and this is reported as such.

**Code.** `generate.py`; outputs in `advisor/generation/<model>/{development,scenarios}/`.

## C.4, frozen version with Qwen2.5-7B

**Model.** The model of C is **Qwen2.5-7B-Instruct**, text only. In the field two models are needed: the VLM of B and
this one, about 15 GB of additional GPU memory.

**Checks done by the code before the LLM.** Follow-up questions are checked by the code **before** the LLM:
- **Diseases not in the list.** If the question names a pest or disease of the ER 2026 sheets other than the 6 of the
  system, a fixed sentence answers: the system does not cover that disease, contact the technical adviser or the
  Plant Health Service. The list comes from the sheets, not from the scenarios (`list_pests.py` →
  `base/sheet_pests.json`, 22 names plus the synonym "oidio" for "mal bianco", which appears in the apple sheet as
  *Oidium*).
- **Substances asked about.** The code looks in the question for the lexicon substances and for words shaped like a
  synthetic substance.
  - If one is not in the record of the pair, a fixed sentence answers with the citation, without repeating its name.
  - If they are all in the record, the LLM receives the explicit hint that the substance is allowed and that it must
    report its limits.

**The C.5 checks are the same.** In particular the numbers in the question do **not** become allowed: otherwise
"sì, puoi fare 20 trattamenti" would pass. The false alarm on S078 remains, but it errs on the safe side.

**Run on the 79:** generated once with the frozen version.

**Frozen version:** v4b (prompt sha256 `43fd43731031`), in `generate.py`.

## Organic farming

Emilia-Romagna does not publish per-crop organic plant-protection sheets comparable to the integrated ones. The
organic record of a pair is built as follows:

- **Regulatory source:** Annex I of Reg. (EU) 2021/1165, consolidated version. The annex lists the substances allowed
  in organic farming, divided into basic substances, low-risk substances and other substances, with their conditions
  (for example copper: at most 28 kg/ha over 7 years). All microorganisms are allowed, provided they are not GMOs.
- **Content of the record:** the substances of the integrated record that correspond to an entry of the annex, with
  the entry number and conditions, plus the intervention criteria of the ER sheet. The other substances are listed as
  excluded. The correspondence between the names in the sheets and those of the annex is a hand-written table
  (`MATCHES` in `extract_organic.py`).
- **The record is conservative:** it contains only substances that the ER sheet indicates for that pest or disease.
  Substances allowed in organic farming but absent from the sheet do not appear.

In the records: in all pairs copper, sulphur, calcium polysulphide, potassium bicarbonate, laminarin, orange oil,
lupin extract and the microorganisms (Bacillus, Trichoderma, Metschnikowia, Saccharomyces) remain. All synthetic
fungicides are excluded.

**Verification.** The organic records are checked after the integrated ones they derive from, and require one more
confirmation: that a commercial product registered for that crop exists (plant protection products database of the
Italian Ministry of Health). The consolidated EUR-Lex text has no legal value: only the acts published in the Official
Journal are authentic.

**Outcome of the verification.** The 12 organic records are verified and are in `base/organic.json` (signed by the
authors, as for integrated pest management). Checks performed:
- each allowed substance has its entry in Annex I, with the condition copied: zolfo 292 A, polisolfuro 345 A,
  idrogenocarbonato di potassio 32D, laminarina 12D (alga da acquacoltura biologica o raccolta sostenibile), olio di
  arancio 56 A (non come erbicida), estratto di lupino 28D;
- the microorganisms of the sheets are approved in Reg. 540/2011, parts A, B or D (for example *Metschnikowia
  fructicola* with Reg. 2018/1915, part B; *Saccharomyces cerevisiae* LAS02 with Reg. 2016/952, part D), and the
  annex allows them all provided they are not GMOs;
- each excluded substance is absent from Annex I. Potassium phosphonate, fosetyl and forchlorfenuron are not there.
  The mixture tebuconazole + sulphur stays excluded because of tebuconazole.

Choices in the records:
- «prodotti rameici» corresponds to «composti del rame», all five 10E entries (hydroxide, oxychloride, oxide,
  Bordeaux mixture, tribasic sulphate), with the condition of 28 kg/ha over 7 years;
- each substance carries the directions for use from the integrated sheet on its row, marked «scheda integrata ER»
  (for example *Trichoderma asperellum + gamsii* on brown spot «per trattamento del cotico erboso»,
  *B. amyloliquefaciens* on PSA «preferibilmente in fioritura», copper «non superare 4 kg/ha/anno»); the numerical
  limits of integrated pest management are not carried over;
- each record has the general conditions of the preamble of Annex I: authorised products, conditions of Reg. 540/2011
  and of the national authorisation, use only if preventive measures are not enough.

Not verified: the existence of a registered commercial product for each crop. The database of the Ministry of Health
cannot be queried automatically; the record refers to the label for this (field `warning`).

**Context c2: filtering of criteria and notes.** `generate.context_record` removes, as `render.py` does, the parts of
the criteria and the notes that name substances outside the pair's list. The prompt text is v4b (same sha256); only
the context differs (`version_context: c2` in `meta.json`). The filter is motivated by one of the 79 scenarios
(S051).
