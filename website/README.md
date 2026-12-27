# VideoLive project page

Open the [live demo](https://thronedoct.github.io/VideoLive/) or preview it locally. From the repository root, run `python -m http.server 8000 --bind 127.0.0.1 --directory website` and open [the preview](http://127.0.0.1:8000/). The local preview runs without a build step or remote scripts. It omits repository links by default.

## Paper and citation

The `CORRESPONDING_AUTHOR` setting in [sync_paper.py](tools/sync_paper.py) identifies one author by full name. The envelope appears only in the visible bylines. The email addresses in the project contact section are for code and data inquiries.

[CITATION.cff](../CITATION.cff) supplies the paper title, author order, affiliations and contact addresses. To update the README, project page and [BibTeX](data/videolive.bib), install PyYAML and run `python website/tools/sync_paper.py` from the repository root. Add `--check` to verify the generated text without writing files. CPU scoring and site export do not require PyYAML.

## Build and verify

```sh
python -X utf8 website/tools/build_data.py
python -X utf8 website/tools/export.py --offline VideoLive.html
python -X utf8 website/tools/export.py --site _site --repository OWNER/REPO
```

The first command rebuilds the public data, comparisons, slider values and summary regions from the packaged release. The second makes a self-contained HTML file, including the four video clips and local downloads. The last command writes a new directory for hosting. Pass `--repository OWNER/REPO` on either export to include links to code, data documentation and weights. Omit the option for a standalone preview.

For a browser check, install the Node package `playwright` and its Chromium browser, then run `node website/tools/check_site.cjs VideoLive.html`. Pass a local page URL as a second argument to verify both builds. The test exercises four widths, both model pairs, all four clips, seeking, playback, filters, sorting and all ten repair times.

Pages deployment is manual. For a public repository, select GitHub Actions as the Pages source and run **Publish the VideoLive project page** on the default branch. The workflow only exports static assets and data. A push never publishes the page.

## Benchmark data

[Table 2 as CSV](data/results.csv) and [JSON](data/results.json) contain eight metrics for 29 model configurations, MMDuet2 + SPOT, and the human reference. Qwen Omni-Flash labels spell out the Realtime versions specified in the table caption. The default sort uses Overall. The original table and natural trace checksums are listed in [provenance](data/provenance.json).

[Replay data](data/cases.json) covers one Perception Test excerpt for each lifecycle. The original MiniCPM-o and Qwen3.6 traces are preserved in [recorded.json](tools/recorded.json). Their publications are checked against baseline records on every rebuild. MMDuet2 uses only published actions from the baseline archive. MMDuet2 + SPOT uses the full recorded trajectory. The timeline shows publication times on the media clock. A gap in the base archive indicates a retained display, with no inferred WAIT labels.

Optional author-side checks use `--table main_results_reader_v4.tex` to compare the release with the manuscript table. Pass `--media-manifest core400-local.jsonl --ffmpeg ffmpeg` to cut the same clips from local source media with VP9 and Opus support.

## Scoring example and findings

The repair-time slider uses the annotation intervals of the bottle-opening and pouring clip. Its illustrative agent publishes the correct first answer at 0.50 s and makes a single correct repair at the selected time. The slider scores that hypothetical trace. The video player above it shows the recorded model traces.

The [public-answer counts](data/public-answer-status.csv) cover the 16 incremental baselines. For each correct independent post-change probe on a Changed trajectory, we take the last publication at or before the repair deadline and read its judgment against the updated reference. The pooled row sums model–video cases. The [transfer scores](data/transfer.csv) come from the repository’s held-out benchmark results.

Run `python website/tools/build_findings.py` from the repository root to regenerate both downloads, the interface selector, and the transfer table from the packaged benchmark records.

## Media

The four videos and derived stills, including the two cropped images in the [sharing preview](assets/social.png), are excerpts of **Perception Test** (Pătrăucean et al., NeurIPS 2023), © 2022 DeepMind Technologies Limited. Files were trimmed to the published trajectory interval, resized and transcoded. Each still was extracted from the corresponding excerpt. Source video IDs, start times and durations are in [provenance](data/provenance.json). [Original dataset and license notice](https://github.com/google-deepmind/perception_test#license-and-disclaimer) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Dataset paper](https://openreview.net/forum?id=HYEGXFnPoq).

- Replacement — `video_2418`
- Retention — `video_4154`
- Withdrawal — `video_2984`
- Formation — `video_4606`

## Figure 3

The project page features the [original Figure 3 PDF](assets/core400-figure3.pdf) from the paper. Its ring gives video counts by lifecycle and content family. The two duration plots summarize the source videos and the total observation time by lifecycle. The [figure data](data/figure3-videos.csv) contain one row per video.

The desktop layout joins the two columns of the PDF. Phones stack them so the sector labels and plots remain readable. To regenerate the two web images from the packaged PDF, install PyMuPDF and run `python website/tools/build_teaser.py`. The regular data build copies the composition CSV.
