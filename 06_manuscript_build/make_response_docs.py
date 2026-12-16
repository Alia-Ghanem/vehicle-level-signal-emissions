"""Build the Response to Reviewers, the Detailed Manuscript Change Log and the Final Reviewer
Compliance Checklist (Word). Comments are quoted verbatim from the decision letter."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import response_content as rc
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

OUT = "/mnt/project-files/thesis/paper4_xai/revision_scirep_2026-12/"
OLD_TITLE = "Who gains and who pays? Vehicle-level explanation of signal controllers and an explanation-guided controller in a digital twin"
NEW_TITLE = "Vehicle-level explanation shows that adaptive signal control shifts emissions from stopping to passing vehicles and guides a stop-avoiding controller"
SUB_ID = "3dbc83fb-9807-4955-9e59-25cee03f14d9"


def base(doc, size=11, landscape=False):
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"; st.font.size = Pt(size)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    st.paragraph_format.space_after = Pt(4)
    for s in doc.sections:
        if landscape:
            s.orientation = WD_ORIENT.LANDSCAPE
            s.page_width, s.page_height = Cm(29.7), Cm(21.0)
        else:
            s.page_width, s.page_height = Cm(21.0), Cm(29.7)
        s.left_margin = s.right_margin = Cm(2.0 if not landscape else 1.5)
        s.top_margin = s.bottom_margin = Cm(2.0 if not landscape else 1.5)
    for h in ("Heading 1", "Heading 2", "Heading 3"):
        hs = doc.styles[h]; hs.font.name = "Times New Roman"; hs.font.color.rgb = RGBColor(0, 0, 0)
        hs.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    doc.styles["Heading 1"].font.size = Pt(14)
    doc.styles["Heading 2"].font.size = Pt(12)
    doc.styles["Heading 3"].font.size = Pt(11)


def shade(par, fill="F2F2F2"):
    pPr = par._p.get_or_add_pPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    pPr.append(shd)


def cell_shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def labelled(doc, label, text, italic=False, sh=None):
    p = doc.add_paragraph()
    r = p.add_run(label + " "); r.bold = True
    r2 = p.add_run(text); r2.italic = italic
    if sh:
        shade(p, sh)
    return p


def page_numbers(doc):
    for s in doc.sections:
        p = s.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run()
        for t, v in (("begin", None), (None, "PAGE"), ("end", None)):
            if t:
                e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), t); r._r.append(e)
            else:
                e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = v; r._r.append(e)


# ------------------------------------------------------------------ response letter
def response_letter():
    C = rc.comments()
    doc = Document(); base(doc); page_numbers(doc)
    t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("Response to Reviewers"); r.bold = True; r.font.size = Pt(16)
    t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t.add_run("Scientific Reports – Submission ID " + SUB_ID).italic = True
    labelled(doc, "Original title:", OLD_TITLE)
    labelled(doc, "Revised title:", NEW_TITLE)

    doc.add_heading("Letter to the Editor", level=1)
    for para in [
        "Dear Editor,",
        "We thank you and the three reviewers for the careful assessment of our manuscript, submitted as “" + OLD_TITLE + "”. "
        "The reviewers’ comments led to a substantial revision. We have answered every comment point by point below, quoting each comment in full, and we have marked all added or changed text in the revised manuscript with a yellow highlight.",
        "The main changes are the following.",
    ]:
        doc.add_paragraph(para)
    items = [
        "Title. The title is now a declarative sentence that states the main finding and is not phrased as a question.",
        "Terminology and definitions. The simulation models are now described as calibrated digital models rather than digital twins, with the classification that supports this; gaining, bearing a cost and equity are defined explicitly, and the narrow, vehicle-level sense of equity is distinguished from transport equity across people and social groups.",
        "Literature and positioning. The related work now covers the families of signal control (fixed-time, actuated, model predictive, pressure-based and learned controllers), the three works pointed out by Reviewer 1 and other recent emission- and fairness-oriented controllers; the gap statement was rewritten and a structured comparison table (Table 1) was added.",
        "Methods. The Max-Pressure formulation (Eqs. 1–2), the construction and boundaries of the simulation network, the training of the PPO agents, a formal comparison of SAMP and Advanced-MP (Eqs. 8–10), a table of the compared controllers (Table 2) and a nomenclature table (Table A1) were added.",
        "Additional analyses. Post hoc analyses were run for this revision and are reported separately from the pre-specified results: ten simulation seeds, five definitions of the baseline status, demand at 0.8, 1.0 and 1.2 of the observed level, congestion terciles, an ablation of the SAMP term and of the decision interval, detector errors, traffic-performance indicators (delay, stopped time, stops, travel time, queues, throughput and approach-level delay), a NOx decomposition, a stopped-time exposure proxy, person-weighted delay and a PressLight-style deep reinforcement-learning agent (Sections 3.5 and 4.10–4.12, Tables 11–14).",
        "Moderated claims. The new analyses confirm the central finding, the transfer from stopping to non-stopping vehicles, for every pressure controller and every test. They also show that the advantage of SAMP over Max-Pressure is smaller than in the pre-specified test (0.8 rather than 1.3 points over ten seeds) and depends on demand and the decision interval, while its advantage over Advanced-MP is robust. The abstract, results, discussion and conclusion now say so.",
        "Discussion. A comparison with prior work, practical and normative implications for deployment, and a separation of inherent limitations from those that follow from design choices were added.",
        "Presentation. Figures 2, 3, 4, 8 and 10 were redrawn with larger text, Figures 5 and 10 use grayscale-safe encodings, companion tables were added for Fig. 6 and Fig. 8b (Tables A2 and A3), first-person wording was removed, and the abstract was rewritten with all acronyms defined and quantitative results.",
        "Code availability. A Code availability statement was added, and the code and derived tables were prepared for deposit in Zenodo.",
    ]
    for it in items:
        doc.add_paragraph(it, style="List Number")
    doc.add_paragraph(
        "Some requests could be met only in part, and we state this openly in the responses: no dispersion model was run, so exposure is represented by a proxy; particulate matter could not be decomposed because the simulation outputs contain CO2 and NOx only; "
        "of the stronger learned controllers, only a PressLight-style agent adapted to isolated intersections was implemented, because the others coordinate signals over arterials or networks, whereas the data are isolated intersections; and some suggested references were not added, for the reasons given in each response. "
        "We believe the revised manuscript reports the results more accurately and more completely, and we hope that it is now suitable for publication in Scientific Reports.")
    doc.add_paragraph("Yours sincerely,")
    doc.add_paragraph("Aliaa Ghanem, on behalf of all authors")

    doc.add_heading("Notes on this response", level=2)
    doc.add_paragraph(
        "Each comment is quoted in full, followed by our response, the changes made, their location and whether they are highlighted. "
        "Page numbers refer to the PDF of the highlighted version of the revised manuscript. In that version, added or changed text has a yellow highlight; renumbering of sections, equations, tables and citations is not highlighted, and deleted text is not shown. "
        "Figure images cannot carry a highlight; for redrawn figures the changed caption text is highlighted.")

    groups = [("Editor", "Editor and Editorial Office"), ("Reviewer 1", "Reviewer 1"), ("Reviewer 2", "Reviewer 2"), ("Reviewer 3", "Reviewer 3")]
    for key, title in groups:
        doc.add_heading("Response to " + title, level=1)
        for cid, (rev, num, text) in C.items():
            if rev != key:
                continue
            resp, changes, loc, hl, status, note = rc.R[cid]
            label = (key + ", comment " + num) if num != "General" else (key + ", general comments")
            doc.add_heading(label + " (" + cid + ")", level=2)
            p = labelled(doc, "Reviewer’s Comment:", text, italic=True, sh="F2F2F2")
            labelled(doc, "Response:", resp)
            labelled(doc, "Changes Made:", changes)
            labelled(doc, "Location in Revised Manuscript:", loc)
            labelled(doc, "Highlighted in Revised Version:", hl)
    fn = OUT + "Response to Reviewers – Scientific Reports.docx"
    doc.save(fn)
    return fn


# ------------------------------------------------------------------ change log
LOG = [
    # (reviewer, comment, section, original/issue, revised/action, justification, page)
    ("Editor", "E2", "Title", OLD_TITLE, NEW_TITLE, "In-house policy: the title must not be a question and should read as one informative sentence; “digital twin” removed (R1.1).", "p. 1"),
    ("R1, R3", "R1.1; R3.4–R3.6", "Abstract", "Abstract of the first version (“Signal controllers that cut emissions are judged by one number …”), with undefined acronyms (CI, SAMP, Advanced-MP), PPO reported qualitatively, “digital twin”.",
     "Abstract rewritten (196 words): acronyms defined, baseline stated, Max-Pressure decomposition, PPO net +10.0% to +19.5%, SAMP against Max-Pressure and Advanced Max-Pressure, ten-seed result.", "Accessible, quantitative abstract against declared benchmarks; reports the moderated SAMP result.", "p. 1"),
    ("R1", "R1.1", "Keywords", "explainable AI, digital twin, traffic signal control, vehicle emissions, paired counterfactual evaluation, explanation-guided design, Max-Pressure",
     "explainable artificial intelligence, traffic signal control, vehicle emissions, Max-Pressure, paired counterfactual evaluation, microscopic traffic simulation, explanation-guided design", "Terminology consistent with offline calibrated simulation.", "p. 1"),
    ("R1", "R1.1", "Introduction; whole text", "“a calibrated digital twin of 39 signalised intersections”; “the digital twin of the road network is a natural place to evaluate and run …”",
     "Models described as calibrated simulation models; one sentence classifies them as digital models, not digital twins (Kritzinger et al. 2018), and states that they are the layer on which a twin could be built.", "The models are calibrated offline and exchange no live data with the intersections.", "p. 2"),
    ("R1", "R1.3", "Introduction", "Gain/pay and equity not defined; “who gains and who pays” framing.",
     "New paragraph “Two terms need a definition”: gain and bear a cost defined on tailpipe emissions; equity used only in the narrow vehicle-level sense; transport equity across people and groups distinguished; no social-equity claim.", "Avoids conflating a vehicle-level proxy with social equity.", "p. 2"),
    ("R1", "R1.4", "Introduction", "“The contributions are five.” (five overlapping items)", "“The contributions are three.” (protocol and finding; explanation; explanation-guided controller) followed by “What distinguishes the study”.", "Removes overlap between contributions.", "p. 2"),
    ("R3", "R3.7, R3.9", "Introduction", "Grouped citation [1, 2] without individual elaboration.", "Each emission-oriented controller cited individually with what it did (Kovári; Agand; Wu).", "Each citation carries a reason to consult it.", "p. 1"),
    ("R1, R3", "R1.5; R3.1, R3.8, R3.10", "Introduction", "No mention of recent emission-/fairness-oriented controllers; proposed approach not placed in its lineage.",
     "Paragraph on equity in signal control (Christofa, Liang, MMD-TSC, Zhang 2023, Cederle 2025) and paragraph placing SAMP in the pressure lineage (Varaiya, PressLight, position-weighted back-pressure, travel-time pressure, Advanced-MP).", "Acknowledges the literature identified by the reviewers and explains the choice of the pressure family.", "pp. 1–2"),
    ("R1, R3", "R1.5; R3.1, R3.8", "Section 2 Related work", "Narrow review focused on pressure rules and PPO.",
     "New paragraph “Families of signal control” (fixed-time, actuated, MPC, feedback, learned; reviews of MPC and of RL; PressLight, MPLight; pressure variants) with a scope statement that MPC and network-wide controllers were not implemented.", "Places the study in the broader field without overstating the comparison.", "p. 3"),
    ("R1", "R1.5", "Section 2, Emissions and equity", "“Emissions and equity. Controllers designed for emissions [1, 2, 14] … whether a term of this kind changes who pays in emissions has not been measured.”",
     "Rewritten with individual descriptions and the three works named by the reviewer; ends with what is measured here.", "Accurate account of prior work.", "p. 3"),
    ("R1, R3", "R1.5; R3.3", "Section 2, Gap", "“Among the works we found, none measures, for emission-oriented controllers, what happens to each vehicle …”",
     "“Gap and position” rewritten: states that emissions and fairness are established topics and that the contribution is a specific combination; notes that the review is not systematic; first person removed.", "The original gap statement did not hold against the cited literature.", "p. 6"),
    ("R1, R3", "R1.5; R3.1", "Table 1", "Table 1 with fewer strands.", "Table 1 expanded to 11 strands, including MPC/RL reviews, pressure-based learned control, equitable control of delay and emission-/fairness-oriented control.", "Structured comparison with prior work.", "p. 5"),
    ("R1, R3", "R1.5", "Fig. 1", "Positioning figure of the first version.", "Fig. 1 redrawn with the new strands and caption stating that positions are not a systematic review.", "Consistency with the new related work.", "p. 6"),
    ("R1", "R1.6", "Section 3", "“Fig. 2 gives the architecture of the framework and Algorithm 1 its steps”", "“Fig. 2 shows the architecture of the framework, and Algorithm 1 lists its steps”; pointer to Table A1 added.", "Grammar (missing verb).", "p. 6"),
    ("R1", "R1.7", "Section 3.1", "Spatial coverage and construction of the network not stated.", "New paragraph “Simulation network”: links from observed trajectories, lengths from the median entry/exit distance; incoming lanes 14–74 m (median 28.5 m), 81% ≤ 40 m.", "Reproducibility; interpretation of counts.", "p. 8"),
    ("R1", "R1.8", "Section 3.1", "Treatment of outgoing queues and of vehicles beyond the footage not stated.", "New paragraph “Boundaries of the model”: no downstream congestion or spillback; insertion queue outside the model, not counted; check: entry 0.08–0.21 s earlier under the pressure controllers.", "States the boundary condition and shows it does not favour the controllers.", "p. 8"),
    ("R1", "R1.9", "Section 3.1", "Max-Pressure described in words only.", "Eqs. 1–2 added with definitions of n, movements, decision interval, maximum green; selection of interval and count on calibration recordings stated.", "Reproducibility of the controller.", "p. 9"),
    ("R2", "R2.3", "Section 3.1", "PPO described briefly.", "PPO paragraph: architecture, hyperparameters, decision period, reward, checkpoints, calibration results (+10.2%, +6.1%, +4.2%) and training-length check.", "Reproducibility; shows the result is not due to early stopping.", "p. 9"),
    ("R1", "R1.10", "Section 3.1", "Three seeds without rationale.", "Rationale added (smallest number giving two independent baseline runs) with pointer to the ten-seed check.", "Justifies the design choice.", "p. 9"),
    ("R2, R3", "R2.4; R3.11", "Section 3.3", "Noise ceiling stated in words.", "Eqs. 6–7 (leave-one-day-out R2 and noise ceiling) added.", "Makes the bound on predictive skill explicit.", "pp. 10–11"),
    ("—", "Accuracy", "Section 3.4", "“move faster than 3 m/s”; “a cut of the green”", "“move at 3 m/s or more”; “ending the green”", "Matches the implemented threshold (speed ≥ 3 m/s) and clarifies wording.", "p. 12"),
    ("R2", "R2.1", "Section 3.4", "SAMP vs Advanced-MP compared in words.", "Advanced-MP written as Eq. 10; three explicit differences (i)–(iii); nesting of SAMP with w = 1 stated; pointer to the ablation.", "Formal distinction of the two rules.", "pp. 12–13"),
    ("R1, R3", "R1.9; R3.15", "Section 3.4", "No summary of the controllers.", "New Table 2 (decision rule, information used, settings of each controller); later tables renumbered 3–14.", "Proximal definitions; reproducibility.", "p. 14"),
    ("R2", "R2.4", "Section 3.4", "SGA described without equation.", "Eq. 11 (status-gated additive model) added.", "Exact statement of the explanation model.", "p. 14"),
    ("R1, R2", "R1.2, R1.10–R1.12, R1.14; R2.1–R2.2, R2.5–R2.6", "New Section 3.5", "—", "New Section 3.5 “Robustness and operational analyses”: ten seeds, status definitions, demand and congestion, ablation, detector errors, traffic performance, exposure proxy, NOx and occupancy; marked as post hoc.", "Specifies the added analyses and their status.", "pp. 14–15"),
    ("R1", "R1.10", "Section 3.5, Ten seeds", "“with SUMO 1.29.0; the primary runs used SUMO 1.28.”", "SUMO 1.28.0 stated; the 117 actuated runs of seeds 0 to 2, repeated with SUMO 1.28.0, are identical to those made with SUMO 1.29.0, so the difference between the primary runs and the reruns lies in the rerun pipeline.", "Correct attribution of the rerun difference.", "p. 14"),
    ("R2", "R2.3", "Section 3.5", "—", "New paragraph “A pressure-based learned controller”: PressLight-style double deep Q-network adapted to isolated intersections (state, reward, training for 300,000 decisions, selection on the calibration recordings, single held-out run, hashed protocol).", "Adds a more competitive learned controller.", "p. 15"),
    ("R2", "R2.6", "Section 4.8", "SAMP advantage over Max-Pressure reported without the recording-level qualification in the abstract and conclusion.", "Section 4.8 adds stops (−4.3% vs +2.6%), NOx (−1.8%), the wording “consistent with weighing” and a pointer to the ten-seed result (0.8 points).", "Moderated claim consistent with all evidence.", "p. 23"),
    ("R2", "R2.4", "Section 4.9", "“exact” explanation without qualification.", "States that exactness belongs to the model, cites Rudin (2019), and places R2 against the noise ceiling.", "Avoids implying a causal mechanism.", "p. 25"),
    ("R1, R2", "R1.10; R2.1, R2.2, R2.5, R2.6", "New Section 4.10, Tables 11–12", "—", "Results of ten seeds, status definitions, demand, congestion, ablation and detector errors.", "Robustness of the transfer and of the SAMP advantage.", "pp. 26–29"),
    ("R2", "R2.3", "Section 4.10", "—", "New paragraph “A pressure-based learned controller”: same transfer (stoppers −8.9%, non-stoppers +7.8%, net −1.1%), SAMP 1.9 points lower, recording-level test, seed variation, delay and stops.", "Reports the new comparison with intervals.", "p. 28"),
    ("R1, R2", "R1.2; R2.6", "New Section 4.11, Table 13", "—", "Delay, stopped time, stops, travel time, queues, throughput, approach-level delay and queue for all controllers.", "Traffic performance alongside emissions.", "pp. 29–31"),
    ("R1", "R1.11, R1.12, R1.14", "New Section 4.12, Table 14", "—", "Stopped-time exposure proxy, NOx decomposition and person-weighted delay under three occupancy assumptions; bus delay.", "Relates vehicle-level emissions to exposure and to people.", "pp. 31–32"),
    ("R1", "R1.13", "Discussion", "No comparison with prior work.", "New paragraph “Relation to prior work”.", "Places the findings in the literature.", "p. 33"),
    ("R1, R2", "R1.15; R2.6", "Discussion, Implication for design", "“Implication for design” stated the SAMP gain without qualification.", "Paragraph moderated with the ten-seed, demand and interval results; robust parts named (vs Advanced-MP; stops).", "Accuracy of claims.", "p. 33"),
    ("R1, R2", "R1.15; R2.5", "Discussion, Implications for deployment", "“Implication for deployment. The recording-level outcome shows no relation to the site descriptors considered here, so these data give no basis for a gating rule on them. …”",
     "Rewritten as four points: reporting practice, sensing needs and detector errors, monitoring, and the normative question.", "Practical and normative implications requested.", "p. 34"),
    ("R1", "R1.14", "Discussion, limitations", "“Scope and next steps.” (one paragraph mixing all limitations)", "Two paragraphs: limitations inherent in the data and simulation; limitations from design choices and the checks that address them; separate “Next steps”.", "Distinguishes unavoidable limits from design choices.", "pp. 34–35"),
    ("R1, R2", "R1.11; R2.6", "Conclusion", "Conclusion used “who gains and who pays” and reported the SAMP gain without qualification.", "Conclusion rewritten with defined terms and the ten-seed qualification.", "Consistency with results.", "p. 35"),
    ("R2, R3", "R2.3; R3.6", "Section 2; Discussion; Conclusion; Code availability", "PressLight and MPLight “were not implemented”; “a change of simulator version”.", "PressLight-style agent named in Related work, Strengths, Limitations, Conclusion and Code availability; “a rerun with rebuilt simulation inputs”.", "Consistency with the added analysis and the version check.", "pp. 3, 33–35"),
    ("Editor", "E4", "Declarations", "“Derived tables and the code that produces the results are available from the corresponding author on request.”",
     "Code availability statement (Zenodo, DOI to be inserted after deposit; SUMO versions); Data availability points to the deposit.", "Journal policy on code deposition.", "p. 35"),
    ("R3", "R3.12", "Figs. 2, 3, 4, 8, 10", "Small or pixelated text.", "Figures redrawn with larger text and higher resolution.", "Legibility at print size.", "pp. 7, 10, 13, 21, 25"),
    ("R3", "R3.13", "Figs. 5, 10", "Groups distinguished by colour only; identical line styles in Fig. 10b–c.", "Fill patterns (solid, hatched, dotted) and line styles (solid, dashed, dotted) added; captions state the encodings.", "Readable in black and white.", "pp. 17, 25"),
    ("R3", "R3.14", "Appendix", "No companion values for Figs. 6 and 8b.", "Tables A2 (Fig. 6 by city) and A3 (Fig. 8b shares) added.", "Exact values for closely spaced plotted data.", "p. 40"),
    ("R3", "R3.15, R3.16", "Appendix", "No nomenclature.", "Table A1 (acronyms and symbols) added.", "Readers need not search for definitions.", "p. 39"),
    ("R3", "R3.3", "Whole text", "First-person wording (“we”, “our”).", "Removed throughout (e.g. “our analyses”, “the works we found”).", "Journal style requested by the reviewer.", "Whole manuscript"),
    ("—", "Consistency", "Whole text", "Section, table, equation and citation numbers of the first version.", "Renumbered: equations 1–11 (new Eqs. 1, 2, 6, 7, 10, 11), Tables 3–10 (former 2–9), new Tables 2 and 11–14 and A1–A3, new Sections 3.5 and 4.10–4.12; 14 references added (52 in total). Renumbering is not highlighted.", "Follows from the additions.", "Whole manuscript"),
    ("R1", "R1.11", "Whole text", "“who gains”, “who pays” in headings, captions and text.", "Replaced by “which vehicles gain”, “bear a cost”, “costs by baseline status”.", "Defined terms instead of a framing the reviewer found misleading.", "Whole manuscript"),
    ("—", "Accuracy", "Section 4.3, Table A2", "Values of Fig. 6 not tabulated; rounding to be checked.", "Table A2 computed directly from the analysis output with half-up rounding (e.g. median approach change for Changchun under Max-Pressure −2.1%).", "Exact reproduction of plotted values.", "p. 40"),
]


def change_log():
    doc = Document(); base(doc, size=8.5, landscape=True); page_numbers(doc)
    t = doc.add_paragraph(); r = t.add_run("Detailed Manuscript Change Log"); r.bold = True; r.font.size = Pt(14)
    doc.add_paragraph("Manuscript: " + NEW_TITLE + " (Scientific Reports, Submission ID " + SUB_ID + "). Page numbers refer to the PDF of the highlighted version. "
                      "The manuscript has no line numbers, so locations are given by section, paragraph and page. Deleted text appears in the column “Original Text/Issue”; it is not shown in the highlighted version.")
    cols = ["ID", "Reviewer", "Comment Number", "Manuscript Section", "Original Text/Issue", "Revised Text/Action", "Scientific Justification", "Page/Line"]
    widths = [1.0, 1.4, 2.0, 2.6, 6.0, 6.2, 4.4, 2.2]
    tb = doc.add_table(rows=1, cols=len(cols)); tb.style = "Table Grid"
    for i, c in enumerate(cols):
        cell = tb.rows[0].cells[i]; cell.text = ""; rr = cell.paragraphs[0].add_run(c); rr.bold = True
        cell_shade(cell, "D9D9D9")
    for k, (rev, com, sec, orig, new, just, pg) in enumerate(LOG, 1):
        row = tb.add_row().cells
        for i, v in enumerate(["C%02d" % k, rev, com, sec, orig, new, just, pg]):
            row[i].text = v
    for row in tb.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
    # repeat header row
    trPr = tb.rows[0]._tr.get_or_add_trPr(); h = OxmlElement("w:tblHeader"); h.set(qn("w:val"), "true"); trPr.append(h)
    fn = OUT + "Detailed Manuscript Change Log.docx"
    doc.save(fn)
    return fn, len(LOG)


# ------------------------------------------------------------------ checklist
CHECKS = [
    ("Title is not a question and reads as one sentence", "Yes (19 words)"),
    ("Abstract ≤ 200 words, acronyms defined, quantitative", "Yes (196 words)"),
    ("No first-person wording in the manuscript (we/our/us)", "Yes (searched)"),
    ("“Digital twin” used only in the definition sentence", "Yes (searched)"),
    ("Highlighted version uses Word highlight (w:highlight), no font colour, no manual markers", "Yes (checked in the file XML)"),
    ("Clean version has no highlight and no tracked changes", "Yes"),
    ("Original manuscript kept unchanged", "Yes (byte-identical copy of the submitted file)"),
    ("Every reviewer and editor comment answered and quoted in full", "Yes (45 items)"),
    ("All cited keys resolve to the reference list (52 references)", "Yes"),
    ("New results come from computed outputs, no invented numbers", "Yes (results folder of the revision)"),
    ("No claim of a deposit or DOI", "Yes (placeholder in Code availability)"),
    ("Word files validated (property order, no schema errors)", "Yes (0 problems)"),
]

AUTHOR_ITEMS = [
    "Deposit the code package in Zenodo and replace the DOI placeholder in the Code availability statement.",
        "Read the full text of Zhang et al. (2023, China Automation Congress) and confirm its description in the Introduction, Section 2 and Table 1; the reference has no DOI in the list.",
    "Decide on the AI-use declaration: Springer Nature asks authors to document the use of large language models in the Methods section; the current declaration names only Grammarly.",
    "Check the redrawn figures in the journal’s PDF proof.",
    "Choose the final title (alternatives are listed in the internal report) and confirm the author list and contributions.",
    "Upload the response letter as PDF, as requested by the journal.",
]


def checklist():
    C = rc.comments()
    doc = Document(); base(doc, size=9.5, landscape=True); page_numbers(doc)
    t = doc.add_paragraph(); r = t.add_run("Final Reviewer Compliance Checklist"); r.bold = True; r.font.size = Pt(14)
    doc.add_paragraph("Manuscript: " + NEW_TITLE + " (Submission ID " + SUB_ID + "). Status categories: Fully Addressed, Partially Addressed, Requires Additional Data, Requires Author Confirmation.")
    counts = {}
    for cid in C:
        counts[rc.R[cid][4]] = counts.get(rc.R[cid][4], 0) + 1
    doc.add_paragraph("Summary: " + "; ".join("%s: %d" % (k, v) for k, v in sorted(counts.items())) + " (of %d items)." % len(C))
    cols = ["ID", "Reviewer", "Comment", "Comment (first words)", "Action taken", "Location", "Status", "Note"]
    widths = [1.1, 1.7, 1.6, 6.0, 6.2, 4.4, 2.8, 3.0]
    tb = doc.add_table(rows=1, cols=len(cols)); tb.style = "Table Grid"
    for i, c in enumerate(cols):
        cell = tb.rows[0].cells[i]; cell.text = ""; cell.paragraphs[0].add_run(c).bold = True; cell_shade(cell, "D9D9D9")
    fills = {"Fully Addressed": "E2EFDA", "Partially Addressed": "FFF2CC", "Requires Author Confirmation": "FCE4D6", "Requires Additional Data": "F8CBAD"}
    for cid, (rev, num, text) in C.items():
        resp, changes, loc, hl, status, note = rc.R[cid]
        words = text.split()
        row = tb.add_row().cells
        for i, v in enumerate([cid, rev, num, " ".join(words[:22]) + (" …" if len(words) > 22 else ""), changes, loc, status, note]):
            row[i].text = v
        cell_shade(row[6], fills.get(status, "FFFFFF"))
    for row in tb.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
    trPr = tb.rows[0]._tr.get_or_add_trPr(); h = OxmlElement("w:tblHeader"); h.set(qn("w:val"), "true"); trPr.append(h)
    doc.add_heading("Manuscript-level checks", level=2)
    tb2 = doc.add_table(rows=1, cols=2); tb2.style = "Table Grid"
    tb2.rows[0].cells[0].text = "Check"; tb2.rows[0].cells[1].text = "Result"
    for a, b in CHECKS:
        r2 = tb2.add_row().cells; r2[0].text = a; r2[1].text = b
    doc.add_heading("Items that need the authors before submission", level=2)
    for it in AUTHOR_ITEMS:
        doc.add_paragraph(it, style="List Number")
    fn = OUT + "Final Reviewer Compliance Checklist.docx"
    doc.save(fn)
    return fn, counts


if __name__ == "__main__":
    print(response_letter())
    print(change_log())
    print(checklist())
