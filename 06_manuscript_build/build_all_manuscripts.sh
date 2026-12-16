#!/bin/bash
# Rebuild revised manuscript (clean + highlighted + PDF) from paper4_rev.md
set -e
P=/mnt/project-files/thesis/paper4_xai
R="$P/revision_scirep_2026-12"
C="$R/code"
V=/mnt/attach/project-files/thesis/paper6_traveltime/code/validate_docx.py
ORIG="$R/Original Manuscript.docx"
mkdir -p /tmp/lmf && ln -sfn /mnt/project-files/thesis/paper1_jbd/final_formatted/font_lmroman_ttf /tmp/lmf/ttf
bash $P/build_rev.sh
cd $P
python3 $C/drop_header.py build/p4r_clean.docx build/p4r_clean_nh.docx
python3 $C/make_highlighted.py "$ORIG" build/p4r_clean_nh.docx build/p4r_hl.docx build/hl_report.csv
(cd /mnt/project-files/thesis/paper1_jbd && python3 -c "
import build_paper_jbd as B
B.normalize_docx_order('$P/build/p4r_hl.docx')" | tail -1)
python3 $V build/p4r_hl.docx | tail -1
python3 $V build/p4r_clean_nh.docx | tail -1
cp build/p4r_clean_nh.docx "$R/Revised Manuscript – Clean Version.docx"
cp build/p4r_hl.docx "$R/Revised Manuscript – Highlighted Version.docx"
T=$(mktemp -d); cp build/p4r_hl.docx $T/hl.docx
(cd $T && timeout 300 soffice --headless --convert-to pdf hl.docx >/dev/null 2>&1)
cp $T/hl.pdf "$R/Revised Manuscript – Highlighted Version.pdf"; rm -rf $T
pdfinfo "$R/Revised Manuscript – Highlighted Version.pdf" | grep Pages
