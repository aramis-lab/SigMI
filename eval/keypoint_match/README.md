# One-shot landmark matching

`eval_keypoint_match.py` is the new evaluator. The legacy `eval_km.py` performs aligned patch-grid retrieval, not expert-annotated one-shot landmark localization; it is retained to preserve historical workflows/results.

## Protocol audit (2026-10-20)

Primary paper: https://papers.miccai.org/miccai-2026/paper/5323_paper.pdf (all 10 pages inspected).
Official landing page: https://papers.miccai.org/miccai-2026/1105-Paper5323.html explicitly says supplement not submitted, code N/A, datasets N/A. No released baseline weights established. Initial scope deliberately excludes reproducing or training that segmentation baseline.

Paper checklist: cardiac ACDC ED/ES, 74 slices/20 patients/two insertion points; lung inspiration/expiration, 10 subjects/300 points each at 1 mm; brain MNI template to 30 OASIS subjects/32 fiducials, FreeSurfer affine alignment, 193x229x193 at 1 mm. Independent global target-voxel argmax; reference uses summed per-layer cosine, all layers, linear upsampling, fine segmentation, softmax temperature .01. TRE is Euclidean physical-mm distance; SDR includes errors <=3 and <=6 mm. Published pooling, std denominator, exact image/annotation versions, cardiac/lung direction, full subject identities, intensity normalization and affine commands are not completely specified.

## Initial methods and decisions

- MIND-SSC from vendored ConvexAdam: Euclidean L2 nearest matching, radius 1/dilation 2; no cosine normalization.
- Anatomix: reuse registration loader and its sliding-window recipe, raw 16-channel features and Euclidean L2; no MIND concatenation or cosine normalization. Whole-volume intensity min-max normalization; this is existing project preprocessing, not a claimed paper setting.
- SigMI: reuse snapshot checkpoint loader, normalized whole-volume input, valid-convolution halo tiles, zero-padded image boundaries and stride 1. The query descriptor is trilinearly interpolated; every target voxel is a candidate. Maximize the model's PMI, including fixed prior correction. Padding and interpolation are explicit substitution choices.
- Feature tiling changes memory use, not the SigMI receptive field. Configurable tile size and candidate chunks do not reduce candidate search space. Anatomix sliding-window inference is its established project representation and is not claimed equivalent to whole-volume network inference.
- Query/target coordinates are explicit XYZ NIfTI voxel centers and RAS mm. Affines remain separate. Ground truth is used only for metrics/visualization after matching; it never restricts the search.
- Report pooled landmark mean/population std/median, inclusive SDR, case-level summaries, per-point predictions, elapsed case runtime, input hashes and resolved config. No outcome-dependent subset selection.
- SigMI maps: RdYlGn, symlog, fixed endpoints bias-prior_correction +/- temperature (the cosine score's theoretical range). Five predetermined landmark views by default. Display target planes through the true point and label predicted projections with the orthogonal coordinate so distant planes cannot masquerade as agreement.

## Data availability and frozen pilot selection

AFIDs-OASIS release: https://github.com/afids/AFIDs-OASIS ; template release: https://github.com/afids/tpl-MNI152NLin2009cAsym . Initial selection is lexicographically first subject `sub-0010`, all 32 released ground-truth fiducials, source template to subject. The template variant follows the paper's stated dimensions but is not confirmed by a released paper manifest. Read original ground-truth files, not individual rater files. FCSV CoordinateSystem=0 means RAS.

Nico explicitly authorized accepting dataset terms in this thread on 2026-10-20. OASIS terms were read before retrieving the first image (6,724,471 bytes, release MD5 72348d4de3d00c4583f82fad0b95b9f4). No new account or author contact. OASIS acknowledgment required: Data were provided in part by OASIS-1: Cross-Sectional; Principal Investigators D. Marcus, R. Buckner, J. Csernansky, J. Morris; P50 AG05681, P01 AG03991, P01 AG026276, R01 AG021910, P20 MH071616, U24 RR021382. Dataset paper: https://doi.org/10.1162/jocn.2007.19.9.1498 . AFIDs annotations: https://doi.org/10.1038/s41597-023-02330-9 . Do not identify/contact participants or redistribute source data.

Lung release https://github.com/multimodallearning/Lung250M-4B maps COPDgene test subjects to cases 104-113; this identifies a likely paper subset, not proof of exact paper IDs. Its evaluator confirms XYZ voxel landmark columns for `_1` to `_2`; the paper's exact direction remains unconfirmed. Original test images require DIR-Lab access and preprocessing, not replacement with arbitrary public validation pairs. Cardiac annotation source https://github.com/Cardio-AI/cmr-landmark-detection has RVIP labels and four-fold metadata, but does not identify this paper's exact selected 20 patients. Cardiac remains deferred: these 3D checkpoints have no authorized scientific 2D adaptation.

## Manifest contract

One JSON: `coordinate_system: RAS_mm`, `selection_rule`, `pairs`. Each pair has `id`, absolute `source_image`/`target_image` NIfTI paths, `landmark_ids`, `source_landmarks_ras_mm`, `target_landmarks_ras_mm`. Images must be 3D finite arrays with header length units mm; points must lie within the image. Record preprocessing, transformations, source versions and overlap audit in the manifest. Preserve raw annotations. A real-data result requires verified image/landmark geometry, not merely successful loading.

## Resources and execution

At 193x229x193, a float32 256-channel feature store is about 8.1 GiB; source store is freed before target encoding. Score maps for five visualizations add about 163 MiB. Use one H100 with ordinary 128 GiB host allocation and a short pilot time limit. Actual speed must be measured; no full benchmark runtime asserted before the pilot.

Use Hydra `config/keypoint_match.yaml` and `eval.keypoint_match.*` overrides. The supplied standard Hydra Submitit launcher supports JZ. New code is currently unstaged: do not use the project's indexed-file snapshot callback without including these files. A bounded single sbatch run against this checkout can validate without staging; record its code hashes and do not modify code while running. Leave at least two of ten global dev slots free; recheck queue before submission. No recurring monitor, no Table 1 job/artifact changes.

Pilot decision: Nico approved SimpleITK affine preprocessing on 2026-10-20. `prepare_afids.py` fits the affine from image intensities only (fixed template -> moving subject in LPS), resamples the subject onto the template grid, then uses the inverse transform for held-out target fiducials. It checks the round-trip. All optimizer parameters are in `config/keypoint_match_prepare.yaml`. This pilot must be labelled a preprocessing-deviating subset experiment, not exact reproduction.

Checkpoint preflight: RF9 is the existing `sigmi9_mask07` 100k checkpoint (128 channels, RF=9), temperature 8.4592447281, bias -5.7802934647, training prior 1/32. PMI limits are approximately [-10.80555, 6.11294]. The checkpoint's validation metadata names `ds/synthetic.json`; available metadata categories are allen, bigbrain, mida, skull, vascular_suj2. No literal OASIS subject overlap is identified, but synthetic source ancestry is not fully documented, and Anatomix pretraining overlap is not established. Do not claim guaranteed disjointness.

Top-k extension: rank every target voxel by descending PMI or ascending raw L2; exact ties use ascending XYZ C-order flat index. Retain nearby duplicates, no NMS. Top-1 remains prediction; min-TRE@1/5/20/100 and inclusive SDR@k are oracle evaluation metrics, not a GT-selected prediction. Registered pilot reports template_mm and native_mm separately using the cached template-to-subject affine. All 32 landmarks get source/GT/top-five 33-cube slice comparisons, trilinear centered query/GT patches, shared grayscale within each figure and explicit magenta padding. RF9/17 outlines are reference image extents, not claims about MIND/Anatomix support.

## Current brain protocol (2026-10-27, supersedes initial 1mm pilot)

Future brain keypoint experiments fit the image-only affine from the original-resolution files (internal optimization pyramid 4/2/1, smoothing 2/1/0mm), then resample source and target directly onto one shared 2mm physical grid. No permanently downsampled registration inputs. Use `keypoint_brain_common2mm` evaluator config and updated `prepare_afids`; all methods consume the same prepared images and candidate grid. Historical 1mm runs remain historical, not the default. No GT used for fitting. Anatomix retains standard128-cube inference, overlap0.8; MIND larger-support r5/d11 is an explicitly separate arm.
