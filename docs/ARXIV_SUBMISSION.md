# Submitting the paper to arXiv: checklist

Rules checked on 12 December 2026 against arXiv's help pages and blog. Re-check them on
info.arxiv.org before submitting, since arXiv changed several policies during 2026.

## 1. Before anything else

- [ ] **Read the whole paper yourself, line by line.** arXiv penalizes submissions with
      unchecked AI-generated content (a one-year ban for all authors has been announced), and it
      screens for fabricated references. Every number must match your logs; every reference must
      exist.
- [ ] Open each of the 11 references and confirm title, authors, year and arXiv number.
- [ ] Add your name, affiliation (or "Independent researcher") and email under the title.
- [ ] Replace "available from the author on request" in the Conclusion with the GitHub link.
- [ ] Optional: an acknowledgements line, including how AI tools were used in writing.

## 2. Get endorsed (first-time submitters)

Since 21 January 2026, an institutional email alone no longer qualifies a new author. A
first-time submitter needs a personal endorsement from an established arXiv author in the
same subject area.

1. Create an account at arxiv.org (use an institutional email if you have one).
2. Start a submission and pick the category, e.g. **cs.DC** (Distributed, Parallel, and
   Cluster Computing) as primary and **cs.LG** as cross-list. cs.PF (Performance) also fits.
3. If arXiv asks for endorsement, it shows an **endorsement code**. Send that code to someone
   who has published in that category (a professor, a colleague, an author of a paper you cite),
   with the abstract and the PDF. They enter the code on arXiv; you get an email.
4. Endorsement is per category group: being endorsed for cs covers cs.* categories.

## 3. Prepare the files

arXiv's order of preference is (La)TeX source, then PDF. It does **not** accept a PDF
produced from TeX/LaTeX: if you write in LaTeX you must upload the source.

**Option A — PDF (simplest):** export the Claude Doc as PDF (it is not made from LaTeX, so it
is accepted). Check that all four figures and all tables are in it, fonts are embedded, and
links work. Upload that one PDF; arXiv allows only a single PDF file.

**Option B — LaTeX (preferred by arXiv, looks like a typical arXiv paper):**
1. Convert the text to `paper.tex` (e.g. the `article` class), figures as PDF/PNG in the same
   folder, references as `refs.bib`.
2. Compile with pdfLaTeX locally or on Overleaf.
3. Upload the `.tex`, the figures and the generated `.bbl` (arXiv does not run BibTeX for you
   in every case; including the `.bbl` avoids broken references). No absolute paths.
   Overleaf's "Submit → arXiv" button builds the right zip.

## 4. Fill in the submission form

- **Title:** Trillions on a Desktop: Bit-Exact Inference of a 2.8T-Parameter Mixture-of-Experts
  Model on a Single Consumer GPU
- **Authors:** as on the paper.
- **Abstract:** paste the abstract as plain text (no markdown; arXiv limits it to 1,920
  characters, so trim if needed).
- **Comments:** e.g. "N pages, 4 figures, 5 tables. Code: https://github.com/<you>/trillions-on-a-desktop"
- **License:** CC BY 4.0 is the common choice for open work; arXiv's non-exclusive license is
  the minimum. This cannot be changed later.
- **MSC/ACM classes:** optional.

## 5. Check and submit

1. arXiv shows the processed PDF: open it and read it again (figures, tables, references).
2. Submit. Submissions received by 14:00 US Eastern are normally announced at 20:00 Eastern
   the same day (Sunday–Thursday); weekends and holidays shift this.
3. You get a paper ID (e.g. 2612.xxxxx). Before announcement you can still edit; after it,
   changes are new versions (v2, v3) and the old ones stay public.

## 6. After it is announced

- [ ] Put the arXiv link in the repository README and in `CITATION.cff`.
- [ ] Link the GitHub repo from the arXiv abstract page (it is in the Comments field).
- [ ] Note that arXiv limits how many submissions an author can have in a month and active at
      once; one paper is well within it.
