"""Content of the point-by-point response (shared by the response letter and the checklist).

Comments are cut verbatim from the decision letter (reviews.txt). Page numbers refer to the
highlighted PDF of the revised manuscript.
"""
import re

REVIEWS = "/tmp/claude-0/-home-claude/a7a6607c-af24-55aa-86a7-f789598226fb/scratchpad/rev/reviews.txt"

# (id, reviewer, number, start marker, end marker)
SEGMENTS = [
    ("E1", "Editor", "1", '"Based on the reviewers', "-Jiageng Liu"),
    ("E2", "Editor", "2", "“In-house editorial", "We recommend submitting"),
    ("E3", "Editor", "3", "We invite you to revise", "Please note that if your manuscript"),
    ("E4", "Editor", "4", "Please note that if your manuscript", "Editor Comments"),
    ("R1.0", "Reviewer 1", "General", "I thank the authors", "1. The manuscript frequently"),
    ("R1.1", "Reviewer 1", "1", "1. The manuscript frequently", "2. Although the proposed"),
    ("R1.2", "Reviewer 1", "2", "2. Although the proposed", "3. The manuscript frames"),
    ("R1.3", "Reviewer 1", "3", "3. The manuscript frames", "4. The five contributions"),
    ("R1.4", "Reviewer 1", "4", "4. The five contributions", "5. The gap statement"),
    ("R1.5", "Reviewer 1", "5", "5. The gap statement", "6. The manuscript would benefit"),
    ("R1.6", "Reviewer 1", "6", "6. The manuscript would benefit", "7. What was the spatial"),
    ("R1.7", "Reviewer 1", "7", "7. What was the spatial", "8. How were outgoing"),
    ("R1.8", "Reviewer 1", "8", "8. How were outgoing", "9. The description of the Max"),
    ("R1.9", "Reviewer 1", "9", "9. The description of the Max", "10. The authors use three"),
    ("R1.10", "Reviewer 1", "10", "10. The authors use three", "11. The manuscript's central"),
    ("R1.11", "Reviewer 1", "11", "11. The manuscript's central", "12. Even if we accept"),
    ("R1.12", "Reviewer 1", "12", "12. Even if we accept", "13. While the authors provide"),
    ("R1.13", "Reviewer 1", "13", "13. While the authors provide", "14. The authors deserve"),
    ("R1.14", "Reviewer 1", "14", "14. The authors deserve", "15. While the authors include"),
    ("R1.15", "Reviewer 1", "15", "15. While the authors include", "Reviewer 2"),
    ("R2.0", "Reviewer 2", "General", "This manuscript presents", "1.Firstly"),
    ("R2.1", "Reviewer 2", "1", "1.Firstly", "2. The baseline status"),
    ("R2.2", "Reviewer 2", "2", "2. The baseline status", "3. All three PPO"),
    ("R2.3", "Reviewer 2", "3", "3. All three PPO", "4. The predictive performance"),
    ("R2.4", "Reviewer 2", "4", "4. The predictive performance", "5. The practical applicability"),
    ("R2.5", "Reviewer 2", "5", "5. The practical applicability", "6. The experimental evaluation"),
    ("R2.6", "Reviewer 2", "6", "6. The experimental evaluation", "Reviewer 3"),
    ("R3.0", "Reviewer 3", "General", "Interesting research about", "• The manuscript is clear"),
    ("R3.1", "Reviewer 3", "1", "• The manuscript is clear", "• The manuscript is scientifically sound"),
    ("R3.2", "Reviewer 3", "2", "• The manuscript is scientifically sound", "• First-person tense"),
    ("R3.3", "Reviewer 3", "3", "• First-person tense", "The Abstract is okay"),
    ("R3.4", "Reviewer 3", "4 (Abstract)", "The Abstract is okay", "• Use of acronyms"),
    ("R3.5", "Reviewer 3", "5 (Abstract)", "• Use of acronyms", "• Results are only presented"),
    ("R3.6", "Reviewer 3", "6 (Abstract)", "• Results are only presented", "The Introduction is decently done"),
    ("R3.7", "Reviewer 3", "7 (Introduction)", "The Introduction is decently done", "• While readers already"),
    ("R3.8", "Reviewer 3", "8 (Introduction)", "• While readers already", "• Please elaborate a reason"),
    ("R3.9", "Reviewer 3", "9 (Introduction)", "• Please elaborate a reason", "• At the conclusion of the Introduction"),
    ("R3.10", "Reviewer 3", "10 (Introduction)", "• At the conclusion of the Introduction", "Equations (1)–(8)"),
    ("R3.11", "Reviewer 3", "11 (Equations)", "Equations (1)–(8)", "Figures are decently done"),
    ("R3.12", "Reviewer 3", "12 (Figures)", "Figures are decently done", "• Line styles"),
    ("R3.13", "Reviewer 3", "13 (Figures)", "• Line styles", "Tables 1–9 are decently"),
    ("R3.14", "Reviewer 3", "14 (Tables)", "Tables 1–9 are decently", "• For such a manuscript"),
    ("R3.15", "Reviewer 3", "15 (Tables)", "• For such a manuscript", "• Inclusion of a table"),
    ("R3.16", "Reviewer 3", "16 (Tables)", "• Inclusion of a table", "Reviewer's comments to the Editorial"),
    ("R3.17", "Reviewer 3", "17 (to the editorial staff)", "Reviewer's comments to the Editorial", "How to submit your revision"),
]

TRAIL = ["Abstract", "Introduction & Literature Review", "Equations, Figures, and Tables"]


def comments():
    s = open(REVIEWS, encoding="utf-8").read()
    out = {}
    for cid, rev, num, a, b in SEGMENTS:
        i = s.index(a)
        j = s.index(b, i + len(a))
        t = s[i:j].strip()
        for tr in TRAIL:
            if t.endswith("\n" + tr):
                t = t[: -len(tr)].strip()
        out[cid] = (rev, num, t)
    return out


# id: (response, changes made, location, highlighted, status, status note)
R = {}

R["E1"] = (
    "We thank the editor for the opportunity to revise the manuscript. Every comment of the three reviewers has been answered below, point by point. "
    "The revision rewrites the title, the abstract, the introduction and the related work, adds the methodological detail that was missing (Max-Pressure formulation, network boundaries, PPO training, the formal comparison of SAMP and Advanced-MP), "
    "and adds a set of post hoc analyses that were run for this revision: ten seeds, five definitions of the baseline status, three demand levels, congestion terciles, an ablation of the SAMP term, detector errors, traffic-performance indicators, a NOx decomposition, an exposure proxy and person-weighted delay. "
    "Claims that the new analyses do not support at full strength have been moderated, in particular the advantage of SAMP over Max-Pressure.",
    "Revision throughout; see the responses below and the Detailed Manuscript Change Log.",
    "Whole manuscript.", "Yes", "Fully Addressed", "")

R["E2"] = (
    "The title is no longer a question. It now reads as one declarative sentence that states the main finding and the design outcome: "
    "“Vehicle-level explanation shows that adaptive signal control shifts emissions from stopping to passing vehicles and guides a stop-avoiding controller” (19 words). "
    "The term “digital twin” was removed from the title (see the response to Reviewer 1, comment 1).",
    "Title rewritten.", "Title page, p. 1.", "Yes", "Fully Addressed", "Authors may prefer one of the alternative titles listed in the internal report.")

R["E3"] = (
    "All results were re-checked against the analysis outputs. Overstated wording was rewritten, most importantly: the advantage of SAMP over Max-Pressure is now reported as small and condition-dependent (0.8 points over ten seeds, interval upper bound at zero), the phrase “who gains and who pays” was replaced by defined terms, the mechanism of SGA is described as a property of the model and not of the simulator, and the deployment section separates practical from normative implications. "
    "The limitations are now in two paragraphs, those inherent in the data and the simulation and those that follow from design choices, with the checks that address the latter.",
    "Abstract, Sections 4.8–4.10, Discussion (Implication for design; Implications for deployment; two limitation paragraphs) and Conclusion revised.",
    "Abstract p. 1; Sections 4.8–4.10, pp. 23–29; Discussion pp. 32–35; Conclusion p. 35.", "Yes", "Fully Addressed", "")

R["E4"] = (
    "A Code availability statement was added to the Declarations. It names the code that builds the simulation models, runs the six controllers and the PressLight-style agent, computes the decomposition, the explanation and the robustness analyses, and draws the figures, and it states the SUMO versions used. "
    "The code and derived tables have been assembled into a deposit package for Zenodo, a DOI-assigning repository. The DOI will be inserted in the statement once the deposit is published.",
    "Code availability statement added; Data availability statement updated to point to the same deposit.",
    "Declarations, Code availability, p. 35.", "Yes", "Requires Author Confirmation",
    "The deposit has not been made yet; the DOI placeholder must be replaced before submission.")

R["R1.0"] = (
    "We thank the reviewer for the careful reading and for recognising the pairing methodology, the simulation work and the reporting of limitations. "
    "The conceptual concerns about framing and interpretation have been taken seriously: the digital-twin terminology, the meaning of gaining and bearing a cost, equity, exposure and occupancy are now defined or analysed explicitly, as described below.",
    "See comments 1–15.", "—", "—", "Fully Addressed", "")

R["R1.1"] = (
    "We agree. The simulation models are calibrated offline on historical drone recordings and exchange no data with the physical intersections while they run. "
    "Following the classification of Kritzinger et al. (2018), they are digital models, not digital twins, which require an automatic two-way flow of data. "
    "The term has been removed from the title, abstract, keywords and text; the only remaining occurrence is the sentence that states this classification and notes that the calibrated models are the layer on which a digital twin could be built.",
    "Terminology changed throughout; definition sentence with citation added (Introduction); keywords updated (“microscopic traffic simulation” replaces “digital twin”).",
    "Title; Abstract; Keywords p. 1; Introduction, paragraph beginning “The microscopic simulation of an intersection”, p. 2.", "Yes", "Fully Addressed", "")

R["R1.2"] = (
    "We agree that the emission result needs to be read together with traffic performance. A full set of operational indicators has been added (new Section 4.11 and Table 13), for all six controllers: delay, stopped time, number of stops, travel time, mean queue per approach (from stopped time by Little’s law), the largest approach queue and throughput, plus the approach-level distribution of delay and queue changes. "
    "For SAMP the emission benefit does not come at the cost of mean traffic performance: delay falls by 12.6% (95% CI −16.5 to −3.8; −1.33 s per vehicle), stopped time by 16.5%, the number of stops by 4.3% (−9.1 to −1.1) and travel time by 6.8%; the mean queue falls by 15.0%, the largest mean approach queue falls from 3.53 to 2.69 vehicles, and throughput changes by −0.04%. "
    "The approach-level analysis shows the trade-off that the reviewer anticipated: green time is redistributed, and delay rises on 43% of the 148 approaches under SAMP (on 13% by more than 2 s per vehicle). These redistributional costs are now reported and discussed rather than hidden in the mean. Over ten seeds the delay reduction of SAMP is 9.2% (−11.9 to −3.3).",
    "New Section 3.5 (definitions of the indicators), new Section 4.11 and Table 13; Discussion updated.",
    "Section 3.5 “Traffic performance”, p. 15; Section 4.11 and Table 13, pp. 29–31.", "Yes", "Fully Addressed", "")

R["R1.3"] = (
    "We agree. The Introduction now defines the terms explicitly: a vehicle gains when its own tailpipe emissions fall under a controller and bears a cost when they rise. "
    "The distribution of these gains and costs is called an equity measure only in the narrow sense used in signal control, where the unit is the vehicle and the burden is its own delay or emissions. "
    "The text states that transport equity in the broader sense concerns how benefits and burdens fall on people and social groups (Di Ciommo and Shiftan, 2017), that vehicle-level emissions are a proxy for neither, and that no claim about social equity is made. A person-weighted analysis (Section 4.12) links the vehicle-level results to people under stated occupancy assumptions.",
    "Definition paragraph added to the Introduction; Related work and Discussion aligned with the definition.",
    "Introduction, paragraph beginning “Two terms need a definition”, p. 2; Section 4.12, p. 31.", "Yes", "Fully Addressed", "")

R["R1.4"] = (
    "We agree. The five contributions have been consolidated into three: (1) a paired counterfactual protocol for signal controllers and its main finding, the gain–cost balance; (2) a model-agnostic explanation of which vehicles gain, including the two-feature rule and the status-gated additive model; and (3) the explanation-guided controller SAMP with its held-out test and robustness checks.",
    "Contributions list rewritten (5 → 3).", "Introduction, p. 2.", "Yes", "Fully Addressed", "")

R["R1.5"] = (
    "We thank the reviewer for these references; the gap statement as written in the first version was too strong. "
    "All three works are now cited and described in the Introduction, in Related work and in Table 1: MMD-TSC (Zhang et al., 2024), which adapts the weight between efficiency and energy objectives and measures energy by per-capita carbon emissions with regard to passenger fairness; the equitable emission-based signal control system of Zhang et al. (2023); and the fairness-oriented multi-objective reinforcement-learning approach for autonomous intersection management of Cederle et al. (2025). "
    "The search was also widened to families of signal control that were missing (model predictive control, systematic reviews of reinforcement learning for urban networks, PressLight and MPLight, person-based control, position-weighted and travel-time variants of back-pressure). "
    "The gap statement has been rewritten accordingly. It no longer claims that emissions or fairness in signal control are unexplored; it states that these works build fairness or emissions into the objective of a controller, whereas this study measures after the fact how the emission change of a given controller is distributed across vehicles against each vehicle’s own counterfactual, explains it and uses the explanation in design. The text also states that the review is not systematic.",
    "Introduction paragraph on equity rewritten; Related work extended (Families of signal control; Emissions and equity); Table 1 expanded to 11 strands; Gap and position rewritten; Fig. 1 updated; 14 references added.",
    "Introduction p. 1; Section 2 pp. 3–6; Table 1 p. 5; Fig. 1 p. 6.", "Yes", "Requires Author Confirmation",
    "Zhang et al. (2023, CAC) is described from its title and published aim; the authors should confirm the description against the full text.")

R["R1.6"] = (
    "Thank you. The sentence now reads “Fig. 2 shows the architecture of the framework, and Algorithm 1 lists its steps”. The whole manuscript was proofread, first-person wording was removed and long sentences were split.",
    "Sentence corrected; proofreading throughout.", "Section 3, first paragraph, p. 6; whole manuscript.", "Yes", "Fully Addressed", "")

R["R1.7"] = (
    "The SUMO network of each recording is built from its own trajectories and therefore covers the field of view of the drone, not the road geometry beyond it. "
    "Each arm with observed traffic becomes one incoming and one outgoing link at the bearing of the observed entry and exit points, with a length equal to the median distance of those points from the centre of the intersection and a number of lanes from their lateral spread. "
    "The incoming lanes of the 156 approaches are 14 to 74 m long (median 28.5 m), and 81% of them are at most 40 m. This is now stated in a new paragraph “Simulation network”.",
    "New paragraph “Simulation network” in Section 3.1.", "Section 3.1, p. 8.", "Yes", "Fully Addressed", "")

R["R1.8"] = (
    "All vehicles on each outgoing lane are counted, moving or halted, over the whole modelled lane; the same holds for incoming lanes. "
    "Because the outgoing links end at the edge of the footage, the model has no downstream congestion and no spillback; this is now stated as a boundary of the model and as a limitation. "
    "A vehicle that cannot enter because its incoming lane is full waits in the SUMO insertion queue outside the modelled lane; it is not counted in any pressure, and its waiting is not part of the vehicle outcomes. "
    "We checked that this does not favour the controllers: in the ten-seed reruns the same vehicles enter on average 0.08 to 0.21 s earlier under Max-Pressure, Advanced-MP and SAMP than under actuated control.",
    "New paragraph “Boundaries of the model” in Section 3.1; insertion-delay check added; limitation added to the Discussion.",
    "Section 3.1, p. 8; Discussion, “Limitations inherent in the data and the simulation”, p. 34.", "Yes", "Fully Addressed", "")

R["R1.9"] = (
    "The Max-Pressure controller is now specified mathematically (Eqs. 1 and 2). For a phase group g with movements M_g, the pressure is P_g = Σ_(i,o)∈M_g (n_i − n_o), where n is the number of vehicles on a lane, moving or halted, over the whole modelled lane, and a lane that serves several movements enters once for each. "
    "After the pedestrian minimum green the controller decides every Δt = 10 s and ends the green of g if the other group has the larger pressure or the green has lasted 60 s; a yellow of 3 s follows. "
    "The decision interval (5 or 10 s) and the count (all vehicles or only halted vehicles) were chosen on the 16 calibration recordings with the pre-specified selection rule. Table 2 summarises the information used and the settings of every controller.",
    "Eqs. 1–2 and definitions added; new Table 2 (controllers compared); later equations renumbered.",
    "Section 3.1, “Controllers”, p. 9; Table 2, p. 14.", "Yes", "Fully Addressed", "")

R["R1.10"] = (
    "The rationale is now stated: three seeds were fixed in advance as the smallest number that lets the baseline status of every vehicle-cell come from two other independent runs. "
    "Whether they suffice was checked post hoc by rerunning actuated control, Max-Pressure, Advanced-MP and SAMP with ten seeds (Section 3.5, Section 4.10, Table 11). "
    "The transfer from stoppers to non-stoppers appears in each of the ten seeds. Over ten seeds the net CO2 change is −1.7% for Max-Pressure (−3.1 to −0.04), −0.9% for Advanced-MP (−1.9 to +0.6) and −2.5% for SAMP (−3.5 to −1.0); per seed it ranges from −4.1% to +0.3%, −3.2% to +1.8% and −4.0% to −0.5%, respectively. "
    "The reruns also changed one conclusion: the advantage of SAMP over Max-Pressure is 0.8 points over ten seeds instead of 1.3, and this is now reported in the abstract, results, discussion and conclusion. "
    "The reruns used a newer SUMO version (1.29.0) and are analysed separately from the primary runs, which they reproduce closely but not exactly. The version is not the cause: the 117 actuated runs of seeds 0 to 2, repeated with SUMO 1.28.0, are identical vehicle by vehicle to those made with SUMO 1.29.0, so the difference lies in the rerun pipeline (Section 3.5).",
    "Rationale added (Section 3.1); ten-seed reruns described (Section 3.5) and reported (Section 4.10, Table 11); abstract and conclusion updated.",
    "Section 3.1, p. 9; Section 3.5, p. 14; Section 4.10 and Table 11, pp. 26–27.", "Yes", "Fully Addressed", "")

R["R1.11"] = (
    "We agree that tailpipe emissions are not exposure. The manuscript now separates the two. The decomposition is described as attributing tailpipe emissions to the vehicle that produces them, the terms gain and bear a cost are defined in that sense, and the “who gains and who pays” framing was removed from the title and text. "
    "To relate the result to the burden of the vehicles that are made to stop, a proxy of exposure at the intersection was added: the stopped time of each vehicle, during which it waits in the queue, decomposed by baseline status (Section 4.12, Table 14). Under the pressure controllers the vehicles that stop under actuated control spend 3.7 to 4.2 s less in the queue and the others 2.3 to 2.9 s more, and SAMP moves the least of this time onto the non-stoppers. "
    "No dispersion model was run, so these figures do not measure concentrations or doses; this is stated in the text and listed as a limitation and a next step.",
    "Definitions added (Introduction); exposure proxy added (Sections 3.5 and 4.12, Table 14); framing and title changed; limitation and next step added.",
    "Introduction p. 2; Section 3.5 p. 15; Section 4.12 and Table 14, pp. 31–32; Discussion p. 34.", "Yes", "Partially Addressed",
    "A proxy was added; a dispersion model was not run.")

R["R1.12"] = (
    "We agree. SinD records vehicles and not occupants, so a person-weighted analysis was added under three stated occupancy assumptions for cars, buses and trucks (1.1/10/1, 1.3/20/1 and 1.6/50/1 persons per vehicle). "
    "Under the central assumption buses carry 3.3% of the persons and the person-weighted delay change differs from the vehicle-weighted one by at most 0.18 s for any controller. "
    "The 19 buses in the analysed periods (57 bus vehicle-cells) are delayed under every controller, by 0.5 to 1.0 s under the pressure controllers and by 3.9 to 9.1 s under the PPO agents. "
    "The text notes that this estimate rests on few vehicles and that a person-based objective would weigh it more heavily, which is also taken up in the Discussion.",
    "Occupancy assumptions added (Section 3.5); person-weighted delay and bus delay reported (Section 4.12, Table 14); Discussion updated.",
    "Section 3.5 p. 15; Section 4.12 and Table 14, pp. 31–32; Discussion, “Relation to prior work”, p. 33.", "Yes", "Fully Addressed", "")

R["R1.13"] = (
    "A paragraph “Relation to prior work” has been added to the Discussion. It relates the decomposition to equitable control of delay (Liang et al.), to person-based control (Christofa et al.), to controllers that put per-capita carbon, fairness or equity into their objective (MMD-TSC, Zhang et al. 2023, Cederle et al. 2025), to city-scale and reinforcement-learning emission savings reported as means or totals, and to the original Advanced-MP study. "
    "It states where the results support these works (Max-Pressure produces the kind of vehicle-level spread that equitable controllers are designed to limit), where they differ (the PPO agents here did not save emissions, unlike those of the cited studies in their settings; Advanced-MP was not better than Max-Pressure here), and possible reasons for the differences, without treating them as evidence against those methods.",
    "New Discussion paragraph “Relation to prior work”.", "Discussion, p. 33.", "Yes", "Fully Addressed", "")

R["R1.14"] = (
    "We agree with the distinction, and the limitations are now in two paragraphs. The first lists limitations inherent in the data and the simulation (simulation, not field trial; 16 recording days; field-of-view network without spillback; no occupancy data; tailpipe emissions without dispersion; noise ceiling). "
    "The second lists limitations that follow from design choices and states what was done about each in this revision: ten seeds were added (with the same conclusion on the transfer and a smaller advantage of SAMP), NOx is now decomposed, and occupancy is now handled by stated assumptions. "
    "Particulate matter could not be decomposed because the emission outputs of the simulations contain CO2 and NOx only. The remaining design limitations (single configurations, no model predictive or network-wide controllers, PPO training budget, a single post hoc PressLight-style agent, post hoc status of the new analyses, approximate reproduction of the primary runs by the reruns) are stated with their consequences.",
    "Limitations split into two paragraphs; NOx decomposition and occupancy analysis added; ten seeds added.",
    "Discussion, pp. 34–35; Sections 4.10–4.12, pp. 26–32.", "Yes", "Partially Addressed",
    "Particulate matter not decomposed (not in the simulation outputs).")

R["R1.15"] = (
    "The section has been rewritten as “Implications for deployment” with four points. Three are practical: reporting the gain, the cost and their ratio alongside the mean, and possibly bounding the cost when selecting a controller; the sensing needs of SAMP (local detectors within 40 m, no communication link) and its behaviour under missed detections; and the absence of a site-level gating rule, with a vehicle-level monitoring alternative. "
    "The fourth is normative: how large a cost to non-stopping vehicles, to buses or to one approach is acceptable for a given net saving is a decision for road authorities and the public, not for the controller, and the decomposition makes this trade-off explicit.",
    "Discussion subsection rewritten.", "Discussion, “Implications for deployment”, p. 34.", "Yes", "Fully Addressed", "")

R["R2.0"] = (
    "We thank the reviewer for the positive assessment of the topic and for the specific suggestions, each of which is answered below.",
    "See comments 1–6.", "—", "—", "Fully Addressed", "")

R["R2.1"] = (
    "We agree that the difference needed to be made formal. Advanced-MP is now written in the form implemented (Eq. 10) next to SAMP (Eqs. 8 and 9), and the text states three differences: "
    "(i) SAMP adds the moving vehicles to the pressure of the green next to the waiting ones and keeps the outgoing terms, whereas Advanced-MP compares the running demand of the green with the halting pressure of the red, so the queue of the green no longer enters; "
    "(ii) SAMP counts only vehicles moving at 3 m/s or more within D = 40 m, the ones a cut would turn into stoppers, whereas Advanced-MP counts every vehicle running faster than 0.1 m/s within reach of the stop line; "
    "(iii) SAMP with w = 1 is exactly Max-Pressure, so its difference from Max-Pressure is due to the added term alone, whereas Advanced-MP has no such nesting. "
    "An ablation was run (Section 3.5, Table 12): w ∈ {2, 3, 4} at D = 40 m, D ∈ {20, 40, 80} m and the whole lane at w = 3, and a 5 s decision interval for both SAMP and Max-Pressure. "
    "The ablation gives an honest picture of the independent contribution: at the 10 s interval the term alone does not produce a CO2 difference from Max-Pressure that can be told from zero in these reruns (differences −0.06 to +0.48 points), although it lowers the number of stops in four of five configurations; with a 5 s interval SAMP saves 2.4 points more than Max-Pressure at the same interval (−3.6 to −0.8). "
    "The advantage of SAMP over Advanced-MP is robust (1.3 to 1.6 points in every test). These results are reported and the claims moderated accordingly.",
    "Eq. 10 and the three-way comparison added (Section 3.4); Table 2 added; ablation added (Sections 3.5, 4.10, Table 12).",
    "Section 3.4, pp. 12–13; Table 2 p. 14; Section 4.10 “Design choices” p. 28; Table 12 p. 29.", "Yes", "Fully Addressed", "")

R["R2.2"] = (
    "The number of seeds was increased to ten for actuated control, Max-Pressure, Advanced-MP and SAMP, and the baseline status was varied in two ways (Table 11). "
    "With ten seeds the status is taken from the two other seeds of a triplet, as in the primary design, from any of the nine other seeds, or from at least half of them. "
    "On the primary runs four alternative definitions were applied: stopped in both other seeds (B), mean stopped time of at least 5 s (C) or 10 s (D), and, for contrast only, the same-seed actuated run (E), the circular rule that the design avoids. "
    "The net does not depend on the status definition, and under every non-circular definition the stoppers gain and the non-stoppers bear a cost; with B to D the gain-to-cost ratio of Max-Pressure lies between 1.31 and 1.41, whereas only the circular definition E inflates the split.",
    "Status sensitivity and ten seeds added (Sections 3.5, 4.10; Table 11).",
    "Section 3.5 p. 14; Section 4.10 and Table 11, pp. 26–27.", "Yes", "Fully Addressed", "")

R["R2.3"] = (
    "The PPO details are now given in Section 3.1: Stable-Baselines3, policy and value networks with two hidden layers of 64 units, learning rate 3 × 10^−4, 512 steps per environment and update in four parallel environments, minibatches of 64, 10 epochs per update, discount 0.99, other settings at the library defaults; a decision every 5 s after the minimum green; reward equal to the negative CO2 of all vehicles in the model over the interval, scaled by 1/100. "
    "Checkpoints were saved every 50,000 decisions and chosen on the calibration recordings, where the chosen agents still emitted more CO2 than actuated control (+10.2%, +6.1% and +4.2%), and the local agent stayed at +10% to +12% from 150,000 decisions on; the result is therefore not explained by stopping training early, and it is stated as a property of these configurations and this reward. "
    "As suggested, a more competitive learned controller has been added. A PressLight-style agent (Wei et al., 2019), the pressure-based deep reinforcement-learning controller of the literature, was adapted to the isolated intersections of this study with the decision points and limits of the other controllers, trained for 300,000 decisions on the 16 calibration recordings, selected there with the rule used for SAMP, and run once on the 39 held-out recordings with seeds 0 to 2, under a protocol whose hash was recorded before training (Sections 3.5 and 4.10). "
    "It shows the same transfer as the other controllers: the stoppers gain 8.9% of the total baseline CO2 (95% CI −12.4 to −7.1) and the non-stoppers bear 7.8% (+6.2 to +11.2), for a net of −1.1% (−2.8 to +0.5). On the same seeds SAMP saves 3.0% (−4.2 to −1.0), 1.9 points more than the agent (−3.2 to −0.3), mostly through a smaller cost to the non-stoppers; at recording level SAMP is lower in 23 of the 39 recordings (Wilcoxon p = 0.26), and the agent cannot be told from Max-Pressure. "
    "The decomposition and its main finding therefore extend to a stronger, pressure-based learned controller. MPLight and the arterial form of PressLight coordinate several intersections and cannot be applied to these isolated recordings; this, and the single configuration and training run of the agent, are stated in the limitations. "
    "The text states that the comparison describes these configurations and is not a benchmark of the field.",
    "PPO architecture, hyperparameters, reward and training checks added (Section 3.1); PressLight-style agent implemented, trained, selected and tested once (Sections 3.5 and 4.10); PressLight, MPLight and the reviews of RL control added (Section 2, Table 1); limitations updated.",
    "Section 3.1, p. 9; Section 3.5, p. 15; Section 4.10, p. 28; Section 2, p. 3; Table 1, p. 5; Discussion pp. 33–35.", "Yes", "Fully Addressed",
    "Post hoc addition with one configuration and one training run, stated in the text.")

R["R2.4"] = (
    "We agree that exactness does not guarantee reliability, and the text now says so: the exactness belongs to the model, the heads state what the model predicts and not a causal mechanism inside the simulator, and SGA is offered as an interpretable model in place of a post hoc explanation of a black box (Rudin, 2019). "
    "The low R2 values are explained by their target: the vehicle-level effect is the difference of two single noisy runs, so any model of the expected effect is bounded by a noise ceiling (0.46 for Max-Pressure and 0.40 for SAMP). Against this ceiling SGA reaches about a quarter of the explainable variance, as do the eleven other predictors (0.099 to 0.143 for Max-Pressure). "
    "The reliability of the explanation is therefore judged not by SGA alone but by the agreement of eleven predictors and eleven explanation outputs, the leakage audit and the held-out test of the controller designed from it. The text also states that SGA does not match the best predictor under the pre-specified claim rule and costs 0.02 to 0.03 of R2.",
    "Section 4.9 rewritten; noise ceiling defined (Eq. 7); limitations updated.",
    "Section 3.3 (Eq. 7), p. 11; Section 4.9, p. 25; Discussion p. 35.", "Yes", "Fully Addressed", "")

R["R2.5"] = (
    "We agree that sensing errors matter for SAMP, and this was tested by simulation rather than only discussed. Each vehicle on a lane was missed independently with probability 10% or 30% at every decision, and the positions and speeds read by SAMP received Gaussian errors (standard deviations 2 m and 1 m/s). "
    "The transfer remains under both error levels; SAMP saves 3.2% and 2.4% with intervals that exclude zero, 1.4 points more than Max-Pressure under the same errors at 10% (−2.3 to −0.6) and 0.8 points at 30% (−1.9 to +0.1), and it keeps fewer stops than actuated control. "
    "The deployment discussion now states that SAMP needs only local detectors within 40 m of the stop line and no upstream report or communication link, so failures of or attacks on such a link do not affect it, while the detectors themselves remain a point of failure. "
    "We read the four suggested studies with interest. They address localization integrity, UWB localization, UAV–UGV cooperative control and the control of autonomous surface vehicles under denial-of-service attacks. Because SAMP uses neither localization of the controlled agents nor a communication network, we judged that citing them would not help readers of this manuscript, and we have not added them; we hope the reviewer finds the simulated detector-error analysis a more direct answer to the concern.",
    "Detector-error analysis added (Sections 3.5 and 4.10, Table 12); deployment discussion updated.",
    "Section 3.5 p. 15; Section 4.10 “Detector errors” p. 28; Table 12 p. 29; Discussion p. 34.", "Yes", "Fully Addressed",
    "The suggested references were not added (reason given).")

R["R2.6"] = (
    "We agree, and the claims have been moderated. The recording-level result (SAMP better in 59% of recordings, Wilcoxon p = 0.29) and the interval of the non-stopper cost reduction that includes zero are now stated explicitly in Section 4.8. "
    "Additional evaluations were run: demand scaled to 0.8, 1.0 and 1.2 of the observed demand, terciles of congestion, ten seeds, the ablation and detector errors (Table 12), and throughput, queue length and approach-level delay were analysed (Section 4.11, Table 13). "
    "They show that the advantage of SAMP over Max-Pressure is small and depends on the conditions (clear at the lowest demand, with a 5 s interval and with 10% missed detections; not distinguishable from zero at the observed demand in the reruns; 0.8 points over ten seeds), whereas its advantage over Advanced-MP holds in every test and SAMP has fewer stops than actuated control in every test. "
    "The abstract, results, discussion and conclusion now report the result in these terms. Throughput changes by less than 0.05% for the pressure controllers, and the approach-level analysis reports the share of approaches whose delay and queue rise.",
    "Section 4.8 moderated; demand, congestion and robustness analyses added (Section 4.10, Table 12); traffic performance added (Section 4.11, Table 13); abstract and conclusion updated.",
    "Abstract p. 1; Section 4.8 p. 23; Section 4.10 pp. 26–29; Section 4.11 pp. 29–31; Conclusion p. 35.", "Yes", "Fully Addressed", "")

R["R3.0"] = (
    "We thank the reviewer for the encouraging assessment and for the detailed suggestions, which are answered below.",
    "See comments 1–17.", "—", "—", "Fully Addressed", "")

R["R3.1"] = (
    "We agree that the first version narrowed too quickly to pressure rules and PPO. Section 2 now opens with the families of signal control, from fixed-time plans and actuated control through model-based optimisation (model predictive control) and decentralised feedback rules to learned policies, with reviews of each, and Table 1 sets out what each strand did, reached and leaves open. "
    "The text states which families are compared here and that model predictive and network-wide controllers were not implemented, so the comparison is not a benchmark of the field. The specific references suggested in comment 8 are discussed there.",
    "Related work extended (Families of signal control); Table 1 expanded; scope statement added.",
    "Section 2, pp. 3–6; Table 1, p. 5.", "Yes", "Fully Addressed", "")

R["R3.2"] = (
    "We thank the reviewer. The figure improvements requested are described in the responses to comments 12 and 13.",
    "See comments 12–13.", "—", "—", "Fully Addressed", "")

R["R3.3"] = (
    "First-person wording has been removed throughout the manuscript; the sentence quoted now reads “None of the works reviewed here, which do not form a systematic review, reports this combination.”",
    "First-person wording removed.", "Whole manuscript; Section 2, Gap and position, p. 6.", "Yes", "Fully Addressed", "")

R["R3.4"] = (
    "The abstract has been rewritten to lead with the problem (controllers judged by one mean change), state the design in plain terms, and give the main results as numbers against declared benchmarks (actuated control, Max-Pressure and Advanced Max-Pressure); it stays within 200 words.",
    "Abstract rewritten (196 words).", "Abstract, p. 1.", "Yes", "Fully Addressed", "")

R["R3.5"] = (
    "All acronyms in the abstract are now defined at first use (CO2, PPO, SAMP, Advanced Max-Pressure written in full), “CI” is written as “confidence interval”, and the baseline is stated (each vehicle compared with itself under actuated control). Table A1 in the Appendix defines all acronyms and symbols.",
    "Abstract revised; Table A1 added.", "Abstract, p. 1; Appendix, Table A1, p. 39.", "Yes", "Fully Addressed", "")

R["R3.6"] = (
    "The abstract now reports the PPO result quantitatively (net CO2 +10.0% to +19.5%), the Max-Pressure result with its decomposition (−2.2% as the balance of −9.3% and +7.1%), SAMP against both pressure baselines (3.6% against 2.1% for Advanced Max-Pressure, with 1.3 s less delay per vehicle) and the ten-seed reruns. "
    "On broader benchmarks, the related work now describes the main families of signal control, including model predictive control and coordinated learned controllers, and states that they were not implemented; a PressLight-style agent adapted to isolated intersections was added as a further learned benchmark (see Reviewer 2, comment 3).",
    "Abstract rewritten; Related work extended.", "Abstract, p. 1; Section 2, p. 3.", "Yes", "Partially Addressed",
    "Only a PressLight-style agent added; model predictive and network-wide controllers not implemented; scope stated.")

R["R3.7"] = (
    "We agree. In the Introduction every work is now cited individually with a short statement of what it did. In Section 2 the grouped citations have been replaced by individual citations with a reason to consult each one. "
    "Grouped citations remain only in Table 1, where each row summarises a strand whose works are described one by one in the text, and in one summary sentence of the Discussion that refers back to works described individually earlier.",
    "Citations individualised in Sections 1 and 2.", "Introduction pp. 1–2; Section 2 pp. 3–6.", "Yes", "Fully Addressed", "")

R["R3.8"] = (
    "We agree with the general point and have broadened the literature review to the families of signal control (comment 1), so that readers see why a pressure-based rule was chosen: it needs only lane counts, is throughput-optimal under idealised assumptions, and its pressure also serves as the reward of learned controllers, and the explanation of Max-Pressure points to one term that can be added to it. "
    "We read the suggested deterministic artificial intelligence (DAI) works carefully. They address trajectory tracking and guidance of autonomous vehicles, trajectory generation and convex optimisation for aerospace systems, a comparison of deep learning and DAI for modelling and estimation, control-algorithm comparisons for nonlinear dynamical systems, and the discretization of models of marine systems. "
    "The present manuscript does not control vehicle trajectories or the dynamics of a single plant; its object is the vehicle-level effect of signal-timing decisions and its explanation. We therefore judged that these works are outside the scope of the comparison and have not cited them, as adding them would not give readers a comparable alternative for signal control. "
    "We did take up the substantive point raised through the discretization study: the choice of the decision interval was tested directly in the ablation, where a 5 s interval roughly doubles the saving of SAMP but not that of Max-Pressure (Section 4.10, Table 12).",
    "Related work broadened; decision-interval ablation added.",
    "Section 2, p. 3; Introduction p. 2; Section 4.10 “Design choices”, p. 28; Table 12, p. 29.", "Yes", "Partially Addressed",
    "Suggested DAI references not added (reason given).")

R["R3.9"] = (
    "Done; see the response to comment 7. Each cited work in Sections 1 and 2 is now introduced with what it contributes.",
    "Citations individualised with reasons.", "Introduction pp. 1–2; Section 2 pp. 3–6.", "Yes", "Fully Addressed", "")

R["R3.10"] = (
    "The end of the Introduction now places the proposed controller in its lineage before the contributions: pressure rules refined by position weighting, travel-time pressure and Advanced-MP, to which SAMP adds the one term that the explanation calls for, and it states the controllers against which SAMP is compared (Max-Pressure, Advanced-MP as its closest relative, and three PPO agents). A paragraph “What distinguishes the study” follows the contributions.",
    "Final paragraphs of the Introduction rewritten.", "Introduction, p. 2–3.", "Yes", "Fully Addressed", "")

R["R3.11"] = (
    "We thank the reviewer. The equations have been extended (Max-Pressure, Eqs. 1–2; the noise ceiling, Eq. 7; Advanced-MP, Eq. 10; the status-gated model, Eq. 11) and renumbered.",
    "Equations added and renumbered.", "Sections 3.1–3.4, pp. 9–14.", "Yes", "Fully Addressed", "")

R["R3.12"] = (
    "Figures 2, 3, 4, 8 and 10 were redrawn with larger text, so that schematic labels, axis labels, ticks, legends and equation callouts are legible at print width, and they were re-rendered at higher resolution to remove pixelation. The other figures were checked in the same way.",
    "Figures 2, 3, 4, 8 and 10 redrawn; other figures checked.", "Figs. 2 (p. 7), 3 (p. 10), 4 (p. 13), 8 (p. 21) and 10 (p. 25).", "Captions only (figure images cannot be highlighted)", "Fully Addressed",
    "Authors should check the figures in the final PDF proof.")

R["R3.13"] = (
    "Figures 5a and 10a now distinguish the groups by fill pattern (solid, hatched, dotted) as well as colour, and Figures 10b–c use a solid line for Max-Pressure and a dashed line for SAMP, with dotted horizontal lines for the head intercepts. The captions state these encodings so that the figures can be read in black and white.",
    "Figures 5 and 10 redrawn with grayscale-safe encodings; captions updated.", "Fig. 5 (p. 17); Fig. 10 (p. 25).", "Captions only (figure images cannot be highlighted)", "Fully Addressed", "")

R["R3.14"] = (
    "Two companion tables were added in the Appendix: Table A2 gives the values behind Fig. 6 by city (number of approaches, median, 10th and 90th percentiles, and the shares of approaches with clear gains or costs) for Max-Pressure and SAMP, and Table A3 gives the exact importance shares behind Fig. 8b for each of the eleven explanation outputs.",
    "Tables A2 and A3 added; Figs. 6 and 8 captions point to them.", "Appendix, Tables A2–A3, p. 40; Sections 4.3 and 4.5.", "Yes", "Fully Addressed", "")

R["R3.15"] = (
    "A nomenclature table (Table A1) was added, and proximal definitions were added in the text: Table 2 summarises the controllers next to their description, the symbols of each equation are defined directly after it, and the first paragraph of Section 3 points readers to Table A1.",
    "Table 2 and Table A1 added; definitions after equations.", "Section 3 p. 6; Table 2 p. 14; Table A1 p. 39.", "Yes", "Fully Addressed", "")

R["R3.16"] = (
    "Added as Table A1 (acronyms and symbols).", "Table A1 added.", "Appendix, Table A1, p. 39.", "Yes", "Fully Addressed", "")

R["R3.17"] = (
    "We thank the reviewer for the transparency of these remarks. The writing has been revised throughout, the literature review now covers the broader field and states what was not compared, and the presentation of the results has been reorganised around tables with intervals, companion tables for the figures and a nomenclature table.",
    "See comments 1–16.", "—", "—", "Fully Addressed", "")
