# Check of suggested data sources and ideas

Date: 2026-12-03. The list of suggestions (additional data, protein embedding usability study, model architecture) was checked against the papers, the data pages and the repository. "Verified" means that the page, the full text or a file was read and the statement was found there. "Not verified" means that it was not found or could not be opened.

## 1. Additional data

| Source | What was verified | Verdict for this project |
|---|---|---|
| POP-seq (Srivastava et al., Sci Rep 2021, 11:1175, PMC7806670) | K562 cells, three protocols (no crosslink, formaldehyde, UV), 319,657 / 288,129 / 320,310 peaks (Piranha, GEO GSE142460). The peaks are global protein occupancy, no protein identity per peak, ribosomal proteins included. No per-peak score, only replicate Spearman R2 of 0.64-0.65 per 10 kb. | Not usable as protein-RNA pair labels. A pairing could only come from intersecting with ENCODE eCLIP, which the project already has. Not verified: file list of GSE142460 (GEO page blocked). |
| NPBIP (Bioinformatics 2026, btag232, PMC13341135) | 420 RNAcompete experiments (380 RBPs) and 464 UniPROBE PBM experiments (464 DBPs, 36-nt probes). The "464 DNA-binding protein experiments" of the note is PBM, not ChIP-seq. Splits grouped by protein, Pearson per protein: RNA 0.414, DNA 0.581 (JPLE 0.321, SimBind alone 0.367). Code and data: github.com/OrensteinLab/NPBIP. | Method to compare with (already the model of the planned hybrid retrieval in `NEXT_STEPS.md`). The DNA part is a separate label type (probe intensities of one array design). Not verified: contents of the repository `data/` folder, licence file. |
| RBPtool (EMNLP 2025, 2025.emnlp-main.110) | 171 CLIP RBPs (Xu 2023) and 162 RNAcompete RBPs, random 80/20 splits inside each per-RBP dataset, RPI15223 from PDB with random cross-complex negatives. AUROC 0.824 (CLIP), 0.931 (RNAcompete). | Method to compare with only. No link to code, weights or the refined residue-level set was found. Not usable as data or as a benchmark (random pairing negatives). |
| ProRB (NAR 2026, gkag870) | Affinity, binding sites and RNA generation from ESMC and RNA-FM embeddings. Cluster splits (PSI-CD-HIT 20-25%, Foldseek 40-50%) on PRA201. PRI30K and PRA310 are on Hugging Face (`Jesse7/CoPRA_data`, MIT), code on Zenodo 10.5281/zenodo.21447682. | Comparison target for `scripts/84` (PRA310, PRA201), no new data. Not verified: the affinity table (RMSE, Spearman), the Zenodo content, whether PRA201 is a subset of PRA310. |
| OmniBioTE (PLOS ONE, e0341501, numbers from the preprint arXiv 2408.16245v3) | Pretraining on GenBank and UniRef100. ProNAB delta-G regression, 10 protein-grouped folds, PCC 0.41 (XL), 0.10 (DeePNAP), 0.20 (LucaOne). ProNAB: 5,323 protein-RNA and 14,606 protein-DNA entries. Weights public. | Method to compare with for affinity. Licences conflict (GitHub CC BY-NC-SA 4.0, Hugging Face "mit"), to be checked before any use. |
| ProNAB (Nucleic Acids Res 2022, PMC8728258) | Home page: 20,219 entries. Paper: 20,090 entries, 5,323 protein-RNA, mutation records 6,448 (protein), 2,288 (DNA), 5,323 (RNA), 76.4% single mutations. No public bulk file. All guessed download URLs returned 404. | Cannot be extracted automatically. The full table is requested from the authors (`data/raw/new_assays/pronab/FULL_DUMP_REQUEST.md`), or saved from the Download page of the site in a browser. The project holds the interim 217-row subset. |
| dbAMEPNI (Database 2018, bay034) | Core set of 577 quantitative alanine mutations, extended set of 282 qualitative ones, 859 in total. Protein-RNA core: 51 PDB entries, 193 residues. The text says 217 complexes, the counts by type add to 152, not reconciled. The site `zhulab.ahu.edu.cn/dbAMEPNI` did not answer from this machine. | Small, but the only source of alanine-scan ddG for the mutation test. Needs the file from a browser or the supplementary table of the paper. |
| PUF 2021, Pab1 RRM DMS 2013, PUF 2016 | The KDBI-RP table already in the project contains the human and yeast Pumilio mutant sets (PMIDs 31078383, 35927243), see `docs/KD_DATABASE_AUDIT.md`. Not verified: that all three named papers are in that table (Pab1 RRM DMS has no PMID in the audit list). | To be matched by PubMed ID against `data/external/kd_audit/row_flags.tsv.gz`, which requires the table on this machine. |

## 2. Protein embedding usability study

| Idea | State |
|---|---|
| Collect nucleic-acid-binding proteins and likely non-binding proteins | Implemented: `scripts/89_build_na_binding_protein_sets.py`, output `data/na_binding_sets/`. |
| Structural similarity against embedding cosine, several layers and models | Layer part implemented for sequence similarity: `scripts/88_embedding_vs_similarity.py`. Structure part: the script takes a Foldseek table, which was not produced (Foldseek is not installed here, structures are not downloaded). Only ESM-2 650M embeddings exist locally, so ESMC and ProtT5 are not covered. |
| Mutate domain and interface residues against other residues and measure embedding displacement | Not implemented. Needs the model on a GPU and the domain table. The mutagenesis part of `scripts/61` covers scores, not embeddings. |
| Separate mutations that change specificity from mutations that destabilise | Not implemented. Needs a stability predictor or ProteinGym-style labels plus a binding dataset with mutants (see section 4). |

## 3. Model architecture

| Idea | State |
|---|---|
| Confidence score for predictions | A per-protein confidence evaluation is implemented as `scripts/90_selective_prediction.py` (AUROC against coverage with a permutation null). A learned confidence head is not implemented and not trained. |
| Interaction module with cross-attention for contact maps | Not implemented. Needs 3D complexes (Track C in `NEXT_STEPS.md`) and GPU training. |
| Interpretation of ranking outputs (percentile against shuffles, sliding windows, k-mer scan, variant effect) | Implemented as `scripts/87_interpret_ranking_scores.py`. It works with any scorer function, a V2, V4 or frozen-head wrapper has to be written where the checkpoint is (checkpoints are on the GPU VM only). |
| Ranking over protein variants as well as RNAs (RNAcompete) | Not implemented. Proposal only, see the results section. |

## 4. Mutation screens and binding assays of DNA- and RNA-binding proteins

The search covered the families named in the suggestions. Entries marked "opened" were read on the MaveDB API, the GEO record or the paper page during this check. The remaining entries come from search snippets or from the subagent report and are not verified here.

| Dataset | Family, nucleic acid | Readout and size | Access | State |
|---|---|---|---|---|
| Pab1 RRM DMS (Melamed 2013), MaveDB `urn:mavedb:00000010-a-1` | RRM, RNA (cellular poly(A)) | growth complementation, 40,852 variants | CC0 | Extracted by `scripts/91` (37,710 substitution rows). The Pab1 paper is not in the KDBI-RP audit lists, so "already have" was not confirmed. |
| Gal4 DBD DMS, `urn:mavedb:00000012-a-3` | Zn2Cys6, DNA | yeast growth selection, 1,319 variants | CC0 | Extracted (1,196 rows). Set `a-1` is the non-selective control and is not used. |
| PAX6 paired domain DMS, `urn:mavedb:00000665-a-1` (Mol Syst Biol 2024) | HTH, DNA (LE9 element) | yeast one-hybrid enrichment, 7,764 variants | CC BY 4.0 (the sets b, c, d are CC0) | Extracted (7,017 rows). Sets b to d cover the second element and the no-geneticin condition and are not extracted. |
| SpCas9 DMS (Spencer and Zhang 2017), `urn:mavedb:00000071-a-1` | Cas9, DNA and guide RNA | positive selection in E. coli, 2,470 variants | CC0 | Extracted (2,469 rows). Cleavage activity, not binding. |
| MAX and Pho4 bHLH mutants (Hastings et al., bioRxiv 2023) | bHLH, DNA | 240 MAX single mutants, more than 1,700 Kd values | OSF `osf.io/jmz8t`, no licence stated | Direct binding constants. File layout not verified. Preprint only. |
| Forkhead variants, GEO GSE297784 | forkhead, DNA | universal PBM, 12 reference proteins, 61 natural and 22 designed variants | GEO | Record opened. Processed tables and paper not opened. |
| Homeodomain rare variants (Kock et al., Nat Commun 2024, GSE233827) | homeodomain, DNA | universal PBM, 122 alleles | GEO, Dataverse 10.7910/DVN/FDQHCF | Paper opened. Column layout not checked. |
| Barrera et al., Science 2016 | mixed TF families, DNA | universal PBM, 41 reference and 117 variant alleles | UniPROBE `BAR15A_*` files, academic-use licence for files with probe sequences | Download page opened. Files not downloaded, licence to be confirmed first. |
| Najafabadi et al., Nat Biotechnol 2015 | C2H2 zinc fingers, DNA | B1H s-scores and PBM z-scores of natural domains | hugheslab.ccbr.utoronto.ca/supplementary-data/C2H2_B1H/ | Natural domains, not engineered. Column layout and finger count not verified. |
| AncSR1 recognition-helix scan (Starr 2017, Metzger 2024) | nuclear receptor DBD, DNA | about 160,000 variants, two response elements, FACS-seq reporter | SRA PRJNA362734, GitHub, Dryad | Reporter activity, not binding. Not extracted. |
| Liu et al., NAR 2025 (gkaf831) | bHLH and homeodomain mutants, DNA | PBM and SELEX-seq | SRA PRJNA1244358 | Mutant counts not extracted. |
| RbFox RRM HiTS-Eq (Ye et al., Nat Commun 2023) | RRM, RNA | equilibrium binding of variants | Source Data of the paper | Probably a small variant set. Count not extracted. |
| RBM20 RRM, RBP6, Domainome 1.0, mega-scale stability | RRM, various DBDs | splicing, proliferation, abundance, stability | MaveDB | Readouts are not binding. Possible stability covariates for the idea of separating stability from binding. |

Not found in this search: a binding-readout DMS of MITF or MYC, protein-variant sets of Cas12 or Cas13, Sxl, hnRNPA1 or KH domains, and any PUF variant set beyond the Pumilio sets in KDBI-RP. A search of MaveDB by title is not exhaustive.

## 5. Results of the implemented checks

Scripts 87 to 91 pass their selftests. The numbers below were produced on this machine from files in the repository.

**Embedding cosine against sequence identity (`scripts/88`, 1,051 ENCODE proteins, 551,775 pairs, ESM-2 650M).** 93,496 pairs have an MMseqs2 hit (E <= 1e-3). The Spearman correlation between the centred cosine and pair identity (identity 0 without hit) is 0.197 at layer 0, 0.358 at layer 10, 0.318 at layer 22 and 0.261 at layer 33 (protein bootstrap 95% intervals 0.157-0.236, 0.316-0.391, 0.275-0.369, 0.219-0.296, 50 resamples). It peaks at layer 7 (0.476). Among pairs without an MMseqs2 hit, the AUROC of the cosine for same-family against different-family pairs is 0.728 at layer 0, 0.926-0.927 at layers 14 and 20-22 and 0.760 at layer 33. There are only 262 same-family pairs without a hit, so these AUROC values rest on few pairs and a few families. The Pfam family column of `proteins.tsv` is the family label, and its coverage was not checked here. The structural similarity comparison is not done (no Foldseek, no structures).

**Selective prediction (`scripts/90`, nearest-protein baseline `nn1_lr` on v3b).** The pooled AUROC reproduces the documented values (probe 0.627, standard test 0.676). Keeping only the proteins with the highest identity to a training protein does not raise it: probe 0.633 at 75% coverage, 0.605 at 50%, 0.579 at 25%, with the random-order interval at 50% coverage of 0.565-0.702. The standard test behaves the same (0.686, 0.653, 0.619). On v3b the identity to the nearest training protein therefore does not rank the proteins by prediction quality, which agrees with the low identity range of v3b (3% of test proteins at 50% identity or more). The agreement of two predictors (`nn3_lr` against `nn3_pwm`) as confidence also stays inside the null interval. Neural models were not scored this way because their per-row scores are on the GPU VM.

**Nucleic-acid-binding protein sets (`scripts/89`, UniProt release 2026_04, human, reviewed, length 50-1022).** 1,202 RNA-binding only, 1,914 DNA-binding only, 238 both and 9,976 without nucleic-acid annotation and with annotation score 5, in 930, 776, 194 and 5,641 MMseqs2 clusters (30% identity, 50% coverage). The negative set is "not annotated", so some members may bind nucleic acids.

**MaveDB tables (`scripts/91`).** The wild-type residue matched the translated target sequence for every substitution in the four sets (0 mismatches), so the numbering of `hgvs_pro` is consistent with the target.

## 6. Open items and what is needed

| Item | Needed, from whom |
|---|---|
| ProNAB full table | Download page of `web.iitm.ac.in/bioinfo2/pronab/` in a browser (the "Download Data" entry is JavaScript, no direct URL was found), or a request to the corresponding author. Target file: `data/raw/new_assays/pronab/pronab_full.csv`. Then `scripts/43 --pronab-full`. |
| dbAMEPNI | The site did not answer from this machine. Command from a machine with access: `curl -I http://zhulab.ahu.edu.cn/dbAMEPNI` (expect HTTP 200), or the supplementary table of doi 10.1093/database/bay034. Target folder `data/raw/new_assays/dbamepni/`. The 217 complexes against 152 core PDB entries is unresolved. |
| GSE142460 file list (POP-seq) | `curl -s https://ftp.ncbi.nlm.nih.gov/geo/series/GSE142nnn/GSE142460/suppl/` (expected: file names, bed or peak files). Low priority, the data are not usable as pair labels. |
| NPBIP repository content | `curl -s https://api.github.com/repos/OrensteinLab/NPBIP/contents/data` and the same for the repository root (look for LICENSE). |
| RBPtool code or data | No link found. The Downloads tab of the Underline lecture page, or the corresponding authors. |
| ProRB affinity table and Zenodo 10.5281/zenodo.21447682 | The PDF of the paper (target `docs/ProRB_gkag870.pdf`) and the Zenodo file list. |
| OmniBioTE licence | Model card on Hugging Face (`WeiHua/OmniBioTE`, listed MIT) against `LICENSE.txt` of the GitHub repository (CC BY-NC-SA 4.0). |
| LoL-align Nature Methods text | The PDF of doi 10.1038/s41592-026-03249-w (target `docs/lolalign_nmeth_2026.pdf`). The speed and licence statements here come from the bioRxiv preprint and the Foldseek README (GPL-3.0). Install: `conda install -c conda-forge -c bioconda foldseek`, not run here. |
| Barrera 2016, Najafabadi 2015, Hastings MAX file layouts | Open `BAR15A_PBM_full.tgz` (`tar tzf ... | head`), `OLS.info.xlsx` with `B1H.s_scores.xlsx`, and the OSF folders `Data/BindingAffinityDatasets` and `Data/KineticDatasets`. Licences are to be confirmed before use. |
| Structure similarity for the embedding comparison | AlphaFold DB models of the 1,051 UniProt accessions in `results/encode_map/proteins.tsv` and a Foldseek run (command in the header of `scripts/88`). |
| Pab1, PUF 2016, PUF 2021 "already in the project" | Matching by PubMed ID against `data/external/kd_audit/row_flags.tsv.gz` (the table `Database.xlsx` is not tracked). The Pab1 DMS was not found in the repository text. |
