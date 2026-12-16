#!/bin/bash
# Build the revised manuscript (Scientific Reports revision, 2026-12)
P=/mnt/project-files/thesis/paper4_xai
V=/mnt/attach/project-files/thesis/paper6_traveltime/code/validate_docx.py
cd $P && mkdir -p build
pandoc paper4_rev.md -o build/p4r_raw.docx --citeproc --bibliography references_rev.bib --csl jbd-vancouver.csl --resource-path . --number-sections --reference-doc ../paper1_jbd/reference_jbd.docx -M link-citations=true 2>&1 | tail -5
python3 restyle4.py build/p4r_raw.docx build/p4r_clean.docx | tail -1
cd /mnt/project-files/thesis/paper1_jbd && python3 -c "
import build_paper_jbd as B
B.normalize_docx_order('$P/build/p4r_clean.docx')" | tail -1
cd $P
python3 $V build/p4r_clean.docx | tail -3
