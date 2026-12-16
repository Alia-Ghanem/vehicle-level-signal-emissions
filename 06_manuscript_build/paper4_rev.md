---
title: "Vehicle-level explanation shows that adaptive signal control shifts emissions from stopping to passing vehicles and guides a stop-avoiding controller"
---

::: {custom-style="Author"}
Aliaa Ghanem^1,\*^, M. A. Elsabagh^2^, T. Medhat^2^ and Mahmoud Y. Shams^2^
:::

::: {custom-style="Affiliation"}
^1^ Department of Artificial Intelligence, Faculty of Artificial Intelligence, Delta University for Science and Technology, Egypt
:::

::: {custom-style="Affiliation"}
^2^ Department of Machine Learning and Information Retrieval, Faculty of Artificial Intelligence, Kafrelsheikh University, Kafrelsheikh 33516, Egypt
:::

::: {custom-style="Affiliation"}
^\*^ Correspondence: Aliaa Ghanem, aliaa.ghanem@deltauniv.edu.eg
:::

::: {custom-style="Affiliation"}
E-mail addresses: aliaa.ghanem_0567@ai.kfs.edu.eg (A. Ghanem); mahmoud_mohsen@fci.kfs.edu.eg (M. A. Elsabagh); tmedhatm@eng.kfs.edu.eg (T. Medhat); mahmoud.yasin@ai.kfs.edu.eg (M. Y. Shams)
:::

# Abstract {.unnumbered}

Signal controllers designed to cut emissions are usually judged by one mean change against a reference controller. This study opens that mean in calibrated microscopic simulations of 39 drone-recorded signalised intersections in four Chinese cities. Each vehicle is compared with itself under actuated control, and its baseline status (stopping or not) comes from independent simulation runs. Max-Pressure, a pressure-based rule, lowers carbon dioxide (CO~2~) emissions by 2.2% (95% confidence interval 0.7% to 3.3%) as the balance of −9.3% for the 59% of vehicles that stop under actuated control and +7.1% for the others. Three proximal policy optimisation (PPO) reinforcement-learning controllers shift emissions between the same groups and raise net CO~2~ by 10.0% to 19.5%. Eleven predictive models agree that a vehicle's baseline delay and stopping rank its gain. Guided by this, a stop-avoiding Max-Pressure controller (SAMP) also counts moving vehicles that ending the green would stop. It lowers CO~2~ by 3.6% (1.5% to 4.7%), against 2.1% for Advanced Max-Pressure, while delay per vehicle falls by 1.3 s. In ten-seed reruns its advantage holds against Advanced Max-Pressure (1.6 points) but is smaller against Max-Pressure (0.8 points). For the pressure-based controllers the transfer persists in every robustness test.

**Keywords:** explainable artificial intelligence, traffic signal control, vehicle emissions, Max-Pressure, paired counterfactual evaluation, microscopic traffic simulation, explanation-guided design

# Introduction

At a signalised intersection vehicles decelerate, idle and accelerate again, and these changes of driving mode make intersections hot spots both of vehicle emissions and of exposure to them [@goel2014]. Signal control is therefore increasingly designed with emissions in mind. A reinforcement-learning controller has been trained with a reward that penalises vehicle emissions [@kovari2021], deep reinforcement learning has been used to optimise the CO~2~ emissions of an intersection [@agand2023ecolight], and a city-scale study estimated how much carbon could be saved by signal timing that draws on large traffic data [@wu2025natcomm]. Pressure-based rules are the main alternative to learned policies: Max-Pressure needs only the numbers of vehicles on the incoming and outgoing lanes and is throughput-optimal under idealised assumptions [@varaiya2013], and its pressure serves as the reward of learned controllers that coordinate signals along an arterial [@wei2019presslight].

These controllers are evaluated in one way: a simulation or field trial reports the mean change in CO~2~, NO~x~ or delay against a reference controller. A mean answers whether a controller helps on average. It does not show which vehicles obtain the saving and which bear a cost, whether controllers of different kinds spread it differently, or whether the outcome can be anticipated before the controller is switched on. Equity has entered signal control mainly through delay: person-based control weights each vehicle by its occupancy, so that a bus is not delayed for a few cars [@christofa2013], and an equitable controller for connected vehicles bounds the delay of the worst-served vehicle and measures the spread of individual delays [@liang2020]. Recent work adds emissions and fairness to the objective of the controller. MMD-TSC adapts the weight between efficiency and energy objectives and measures energy by per-capita carbon emissions with regard to passenger fairness [@zhang2024mmdtsc]; an emission-based signal control system has been proposed with equity as its aim [@zhang2023cac]; and a fairness-oriented multi-objective reinforcement-learning approach has been proposed for autonomous intersection management [@cederle2025]. These works build fairness or emissions into what a controller optimises. The question taken up here is complementary: how the emission change produced by a given controller is distributed across vehicles, measured against each vehicle's own counterfactual, and whether this distribution can be explained and used in design.

Two terms need a definition. In this study a vehicle *gains* when its own tailpipe emissions fall under a controller and *bears a cost* when they rise; this attributes emissions to the vehicle that produces them and is not a measure of exposure, which is examined separately with a proxy (Section 4.12). The distribution of these gains and costs across vehicles is an equity measure only in the narrow sense used in signal control, where the unit is the vehicle and the burden is its own delay or emissions [@liang2020]. Transport equity in the broader sense concerns how benefits and burdens fall on people and social groups [@diciommo2017]; vehicle-level emissions are a proxy for neither, and no claim about social equity is made. A person-weighted analysis with stated occupancy assumptions links the vehicle-level results to people (Section 4.12).

Explainability work on signal control has concentrated on the controller itself: interpretable reinforcement learning, surveyed in [@glanois2024], and programmatic policies for signal control that can be read as code [@gu2024] aim to make the decision rule readable. The effect of a controller on the vehicles it governs is a different object. It is a counterfactual quantity, the difference between what a vehicle experiences under the controller and what it would have experienced without it, and it needs a design that observes both.

The microscopic simulation of an intersection offers this design. Two runs with the same demand differ only in the controller, so each vehicle can be paired with itself, as in the potential-outcomes view of causal effects [@rubin1974]. Two pitfalls must be avoided. Grouping vehicles by what happened to them in the reference run produces regression to the mean, part of the apparent effect being the reversion of an extreme draw [@barnett2005]; and the performance of a predictive model of the effect is overstated unless cross-validation respects the grouped structure of the data [@roberts2017]. The simulation models used here are calibrated offline on drone recordings and exchange no data with the intersections while they run. In the classification of Kritzinger et al. [@kritzinger2018] they are digital models, not digital twins, which require an automatic flow of data in both directions; they are the calibrated layer on which a digital twin of these intersections could be built.

The controller proposed here stays in the pressure family on purpose. Pressure rules need only lane counts and have been refined by weighting vehicles by their position on the lane [@li2019pwbp], by measuring pressure from travel times [@mercader2020] and, in Advanced Max-Pressure (Advanced-MP), by holding the green while running vehicles can still reach the stop line [@zhang2022advancedmp]. The stop-avoiding Max-Pressure (SAMP) controller adds to this line the one term that the explanation calls for: the moving vehicles near the stop line that ending the green would force to stop. It is compared on the same vehicles with Max-Pressure, with Advanced-MP, its closest relative, and with three reinforcement-learning agents trained with proximal policy optimisation (PPO) [@schulman2017ppo] on an emission reward. The contributions are three.

1. A paired counterfactual protocol for signal controllers and its main finding. Each vehicle is compared with itself, its baseline status comes from independent seeds, a placebo bounds the remaining artefact, and the same protocol is applied to six controllers. For every controller the net emission change is the balance of a gain for vehicles that would have stopped and a cost for vehicles that would not, and only the ratio of gain to cost separates a saving controller from one that does not. Reruns over ten seeds, five definitions of the baseline status, three demand levels, congestion terciles and detector errors, together with delay, queue and throughput indicators, bound this finding.
2. A model-agnostic explanation of which vehicles gain. Eleven predictors and eleven explanation outputs, scored against a stated noise ceiling and checked by a leakage audit, agree that the baseline experience of a vehicle ranks its effect; a two-feature rule and a status-gated additive model (SGA), with one glass-box head per baseline status, state this ranking in a form that can be read exactly.
3. An explanation-guided controller, SAMP, whose pressure counts the moving vehicles that ending the green would force to stop. With settings frozen on calibration recordings it lowers the cost to non-stopping vehicles and the net CO~2~ on held-out recordings; ablations and reruns show that its advantage over Advanced-MP is robust and its advantage over Max-Pressure is smaller and depends on demand and on the decision interval.

*What distinguishes the study.* It judges a controller against the counterfactual of each vehicle rather than a mean, with an independent baseline whose remaining artefact is measured by a placebo. It applies one protocol to a classical rule, to learned policies and to a new controller, which separates what any re-timing does from what a good controller does. And it uses the explanation to design a controller and tests that controller on recordings that were not used to set it.

All results are simulation results in calibrated SUMO models of four Chinese cities; they explain the controllers as simulated and make no field claim.

# Related work

*Explaining controllers.* Reinforcement learning for traffic signal control, and the way it is evaluated, is surveyed in [@wei2021survey]. Interpretable reinforcement learning in general is surveyed in [@glanois2024], and programmatic interpretable policies have been proposed for signal control [@gu2024]. SHAP has also been used to relate the phases chosen by a reinforcement-learning agent to detector states [@rizzo2019]. These works explain how a controller decides. The present study explains what a controller does to the vehicles it governs.

*Families of signal control.* Signal control ranges from fixed-time plans and actuated control, which extends a green on detector calls, through model-based optimisation and decentralised feedback rules such as Max-Pressure, to learned policies, and the survey of Wei et al. sets these families side by side [@wei2021survey]. Model predictive control optimises the timing over a short horizon with a traffic model and is reviewed in [@ye2019mpc]; reinforcement learning for urban networks is reviewed systematically in [@noaeen2022]. Among learned policies, pressure enters the reward of PressLight, which coordinates the signals of an arterial [@wei2019presslight], and of MPLight, which shares one decentralised policy over a large number of intersections [@chen2020mplight]. Within the pressure family, position-weighted back-pressure weights vehicles by where they are on the lane [@li2019pwbp], a travel-time variant replaces queue counts by measured travel times and was analysed experimentally [@mercader2020], and Advanced-MP keeps the green while running vehicles that can reach the stop line are present [@zhang2022advancedmp]. The present study compares Max-Pressure, Advanced-MP and PPO agents, which represent the pressure family and learned policies, and, post hoc, a PressLight-style agent adapted to isolated intersections; model predictive and network-wide optimisation controllers were not implemented, and the comparison is not a benchmark of the field.

*Emissions and equity.* Controllers designed for emissions, a reinforcement-learning controller rewarded for lower emissions [@kovari2021] and deep reinforcement learning with optimised CO~2~ [@agand2023ecolight], and assessments of the air-quality impact of deep-reinforcement-learning control [@haydari2021] and of the city-scale carbon of data-driven control [@wu2025natcomm] report the mean or total change in CO~2~ or air-quality indicators. Equity among vehicles has been treated as a design objective for delay: person-based control minimises the delay of people rather than vehicles [@christofa2013], and an equitable controller caps the maximum delay of any vehicle and measures the Gini coefficient of individual delays [@liang2020]. More recent controllers bring emissions or fairness into the objective: MMD-TSC with per-capita carbon emissions and passenger fairness [@zhang2024mmdtsc], an equitable emission-based signal control system [@zhang2023cac], and fairness-oriented multi-objective reinforcement learning for autonomous intersections [@cederle2025]. Equity in the broader transport sense concerns people and social groups [@diciommo2017]. How the emission change of a given controller is distributed across vehicles, against each vehicle's counterfactual, is what is measured here.

*Counterfactual evaluation and explanation.* The potential-outcomes view treats the effect on a unit as the difference between two states of the same unit [@rubin1974]. In a simulation both states can be observed, but a unit that is selected on a noisy reference observation shows spurious change [@barnett2005]. Causal machine learning estimates heterogeneous effects when the counterfactual is not observed: causal trees partition the data into subgroups with different effects [@athey2016], and meta-learners estimate the effect of each unit with any regression method [@kunzel2019]. Here the effect of each vehicle is observed by pairing in the simulator, so the question is what explains it and how its artefacts are removed.

*Models and explanation methods.* SHAP attributes the output of a model to its features [@lundberg2017] and has an exact and fast form for tree ensembles [@lundberg2020]; permutation importance measures how much a fitted model loses when a feature is scrambled [@fisher2018permutation]; the explainable boosting machine is a glass-box additive model that reports the contribution of each feature directly [@lou2013ebm], implemented in the InterpretML library [@nori2019interpretml]. Tree ensembles remain strong on tabular data of moderate size [@grinsztajn2022tabular]. For high-stakes decisions, models that are interpretable by construction have been argued to be preferable to post hoc explanations of black boxes [@rudin2019]; the status-gated model of Section 3.4 follows this view. Comparing several predictors and several explanation methods on the same task shows whether an explanation belongs to the data or to the chosen model; this is done here, with cross-validation grouped by recording day [@roberts2017].

*What has been done, and what is left open.* Table 1 summarises, strand by strand, what the cited works did, what they reached and what they leave open for the question of this study.

::: {custom-style="Table Caption"}
Table 1 What the related work did, what it reached and what it leaves open, against the contribution of this study. The entries follow the stated aims and reported outcomes of the cited works.
:::

| Strand and works | What was done | What was reached | What is left open |
|:----------|:--------------|:--------------|:--------------|
| RL signal control and its evaluation [@wei2021survey] | Survey of reinforcement-learning controllers and of how they are evaluated | A map of states, rewards and evaluation settings | Evaluation by network averages; effects on individual vehicles not addressed |
| Emission-oriented control [@kovari2021; @agand2023ecolight] | Reinforcement learning with emissions in the reward, in simulation | Lower mean or total CO~2~ than the baseline controllers | How the saving is spread over vehicles and approaches |
| Emission assessment [@haydari2021; @wu2025natcomm] | Air quality of learned control; city-scale carbon of big-data signal control | Emission changes from the intersection to the city | Reported as a mean or a total; distribution across vehicles not measured |
| Pressure-based control [@varaiya2013; @li2019pwbp; @mercader2020; @zhang2022advancedmp] | Max-Pressure; weighting by position on the lane; pressure from travel times; Advanced-MP adds running vehicles near the stop line | Throughput-optimal rule and refinements for efficiency | Designed and judged on delay or travel time; effect on emissions per vehicle not measured |
| Pressure-based learned control [@wei2019presslight; @chen2020mplight] | Reinforcement learning with pressure in the reward, along an arterial and over many intersections | Efficiency gains reported against conventional and learned baselines | Emissions and their distribution not the objective |
| Equitable control of delay [@christofa2013; @liang2020] | Person-based optimisation; control with connected vehicles and equity of individual delay | Objectives in persons; delay equity measured by maximum delay and Gini coefficient | Delay, not emissions; no counterfactual per vehicle |
| Emission- and fairness-oriented control [@zhang2024mmdtsc; @zhang2023cac; @cederle2025] | Multi-objective control with per-capita carbon; emission-based control aimed at equity; fairness-oriented multi-objective RL for autonomous intersections | Fairness or equity built into the objective of the controller | Effect of a given controller on each vehicle against its own counterfactual not the object |
| Interpretable control [@rizzo2019; @glanois2024; @gu2024] | SHAP on the decisions of an agent; interpretable and programmatic policies | Readable decision rules | Explains how the controller decides, not what it does to vehicles |
| Causal machine learning [@athey2016; @kunzel2019] | Trees and meta-learners for heterogeneous effects | Estimators of effects that vary between units | Counterfactual estimated, not observed; not applied to signal control |
| Attribution and glass-box models [@lundberg2017; @lundberg2020; @lou2013ebm; @rudin2019] | Feature attribution; additive models that show each feature; the case for interpretable models | Exact and fast explanations of one predictive model | Explanation of one model at a time, without the structure of the effect |
| **This study** | Paired counterfactual per vehicle with independent baseline, placebo and leakage audit; six controllers; eleven models and eleven explanations; explanation-guided controller (SAMP) and status-gated model (SGA); reruns over seeds, demand, congestion and detector errors | Max-Pressure: −2.2% net as −9.3% for stoppers and +7.1% for non-stoppers; SAMP: −3.6%, 1.3 points better than Max-Pressure (0.8 over ten seeds) and 1.4 better than Advanced-MP (1.6 over ten seeds); SGA explains each prediction exactly | Simulation of four cities; no field claim; model predictive and network-wide controllers not compared |

*Gap and position.* Table 1 and Fig. 1 show where this study sits. Fig. 1 maps the cited strands by what they measure and what they explain. Emission-oriented control and assessment report a mean or a total; fairness- and person-based controllers, including recent ones that consider emissions and per-capita carbon, build equity into the objective of the controller; interpretable-control work explains the decision rule; causal machine learning estimates heterogeneous effects where the counterfactual is not observed; and attribution methods explain a predictive model. The contribution of this study is therefore not the idea that emissions, or their fair distribution, matter in signal control, which these works establish. It is a specific combination: the emission change of each vehicle against its own simulated counterfactual, separated from the artefact of selecting vehicles on a noisy reference, compared across controller families with one protocol, explained by models that agree with each other, and used to design and test a controller. None of the works reviewed here, which do not form a systematic review, reports this combination. It matters because a controller that is better on average must also be acceptable to the vehicles and approaches it serves.

![Fig. 1 Positioning of the study among the cited strands. (a) Each strand sits at what its works measure about the emission effect (horizontal) and what they explain (vertical); lighter circles mark a partial treatment (a spread over groups, or an effect that is estimated and not observed). The dashed cell, the effect per vehicle against its own counterfactual together with an explanation, holds none of the reviewed works and is where this study sits. (b) Why this matters, with the Max-Pressure results of Section 4.1: a mean of −2.2% is the balance of −9.3% for vehicles that stop and +7.1% for those that do not. Positions follow the stated aims of the cited works and are not a systematic review.](figures/xai_fig_related_rev.png){#fig:related width=100%}

# Material and methods

Fig. 2 shows the architecture of the framework, and Algorithm 1 lists its steps: recordings and their simulation models feed paired runs of the reference and the controllers, each vehicle is paired with itself, four analyses and their safeguards turn the pairs into explanations, and the explanation feeds back into the design of a new controller. Table A1 in the Appendix defines all symbols and acronyms.

![Fig. 2 Architecture of the framework. (1) A drone-recorded intersection becomes a calibrated simulation model. (2) Actuated control, Max-Pressure, Advanced-MP, PPO and the proposed SAMP run on it with the same demand and three seeds. (3) Each vehicle is paired with itself, and its baseline status (stopper or non-stopper) comes from the other seeds. (4) Four analyses read the pairs: A gains and costs by baseline status, B approaches, C ranking of vehicles with eleven models and the status-gated additive model (SGA), D explanation outputs. (5) The outputs; the loop arrow is the explanation-guided design that sets the objective of SAMP. The safeguards protect against artefacts and include reruns over seeds, demand, congestion, ablations and detector errors. The small plots illustrate each step and are not results.](figures/xai_fig_architecture_rev.png){#fig:arch width=100%}

::: {custom-style="Table Caption"}
Algorithm 1 Explanation-guided evaluation and design framework (the steps used in this paper). Input: drone recordings split into calibration and held-out sets, a reference controller (actuated) and candidate controllers. Output: decomposition, explanation, and a controller built from it.
:::

| Step | Action | Equation, section |
|:-:|:------------------------------------------------------------|:----------|
| 1 | Build a calibrated SUMO model of each recording from the drone trajectories and its emission chain. | Section 3.1 |
| 2 | Run the reference and every controller on the same demand with three seeds; record each vehicle. | Eqs. 1, 2; Section 3.1 |
| 3 | Pair every vehicle with itself and compute its pair differences. | Eq. 3 |
| 4 | Take the baseline status and the baseline features of each vehicle-cell from the other two seeds only. | Eq. 4 |
| 5 | Split the net change into the gain of the stoppers and the cost of the non-stoppers and their ratio; bootstrap over days; bound the artefact with the placebo. | Eq. 5 |
| 6 | Repeat at approach level and test site descriptors at recording level. | Section 3.3 |
| 7 | Predict the vehicle-level effect with eleven models leave-one-day-out, score against the noise ceiling, and compute eleven explanation outputs and the two-feature rule. | Eqs. 6, 7 |
| 8 | Fit the status-gated additive model and read its heads. | Eq. 11 |
| 9 | Audit leakage (L1 to L6). | Section 3.3 |
| 10 | Turn the explanation into a controller term (SAMP), fix its grid and selection rule in a time-stamped protocol, select on the calibration recordings and run once on the held-out recordings. | Eqs. 8 to 10; Algorithm 2 |
| 11 | Explain the new controller with steps 3 to 9 and compare it vehicle by vehicle with the rules it modifies. | Section 4.8 |
| 12 | Check robustness and traffic performance: ten seeds, status definitions, demand, congestion, ablations, detector errors, delay, queues, throughput, NO~x~, an exposure proxy and occupancy. | Section 3.5 |

## Data, simulation and controllers

*Data.* The 39 held-out recordings of the SinD collection are used, a drone dataset of signalised intersections in China [@xu2022sind] extended to several cities in [@li2026sind2]: signalised intersections in Changchun (4 recordings), Chongqing (5), Tianjin (19) and Xi'an (11), recorded on 16 days. The 16 other recordings were used only to calibrate the simulation and to select and train the controllers.

*Simulation network.* Each recording is rebuilt as a SUMO model [@lopez2018sumo] from its own trajectories, not from a road map. Each arm with observed traffic becomes one incoming and one outgoing link at the bearing of the observed entry and exit points, with a length equal to the median distance of those points from the centre of the intersection and a number of lanes from their lateral spread; all arms meet at one signalised junction, with a speed limit of 50 km/h and a step of 0.5 s. The modelled links therefore cover the field of view of the drone: the incoming lanes of the 156 approaches are 14 to 74 m long (median 28.5 m), and 81% of them are at most 40 m. Each observed vehicle enters at the upstream end of its observed arm at its observed entry time, follows its observed route and leaves the model at the downstream end of its outgoing link. Car-following parameters [@krauss1998] are calibrated per city on the other recordings. CO~2~ per vehicle comes from NeuralMOVES, a lightweight surrogate of the MOVES emission model evaluated on the simulated speed and acceleration [@ramirezsanchez2026neuralmoves], and NO~x~ from the operating-mode rates of MOVESTAR [@wang2020movestar]; NO~x~ is available for the primary runs.

*Boundaries of the model.* Because the outgoing links end at the edge of the footage, the model has no downstream congestion and no spillback into the intersection. A vehicle that cannot enter because its incoming lane is full waits in the insertion queue of SUMO at the upstream boundary, outside the modelled lane; it is not counted in any pressure, and its waiting time and emissions are not part of the vehicle outcomes. This waiting is small and does not favour the controllers: in the ten-seed reruns (Section 3.5) the same vehicles enter on average 0.08 to 0.21 s earlier under Max-Pressure, Advanced-MP and SAMP than under actuated control, and about 4% enter more than 1 s later and 4% more than 1 s earlier.

*Controllers.* The reference is the actuated control of SUMO, which extends a green while vehicles are detected. Max-Pressure [@varaiya2013] serves the two phase groups of an intersection. Let $M_g$ be the movements of group $g$, a movement $(i, o)$ leading from incoming lane $i$ to outgoing lane $o$, and let $n$ be the number of vehicles on a lane, moving or halted, over the whole modelled lane; a lane that serves several movements enters once for each. The pressure of a group is

$$P_g = \sum_{(i,o) \in M_g} \big( n_i - n_o \big). \qquad (1)$$

At the onset of a green the controller holds it for the pedestrian minimum green; afterwards, every $\Delta t = 10$ s, it decides

$$\text{end the green of } g \iff P_{g'} > P_g \ \text{ or } \ t_{\text{green}} \geq 60\ \text{s}, \qquad (2)$$

where $g'$ is the other group, after which a yellow of 3 s follows. The interval (5 or 10 s) and the count (all vehicles or only halted vehicles) were chosen on the 16 calibration recordings with the selection rule of Section 3.4; 10 s and all vehicles were selected. Because the modelled lanes cover only the field of view, the counts are those a detector of that range would give.

PPO [@schulman2017ppo] is trained with Stable-Baselines3 [@raffin2021sb3] on the calibration recordings. Every 5 s after the minimum green the agent decides whether to keep or end the green, and its reward is the negative CO~2~ of all vehicles in the model over the interval, scaled by 1/100. The policy and value functions are multilayer perceptrons with two hidden layers of 64 units, trained with a learning rate of 3 × 10^−4^, 512 steps per environment and update in four parallel environments, minibatches of 64, 10 epochs per update and a discount of 0.99; the other settings are the library defaults. Three agents are evaluated: one that observes the local queues and the phase (275,000 decisions of training), one that also observes a look-ahead report of the vehicles about to arrive, with noisy entry times (275,000 decisions), and a longer run of the second (800,000 decisions). Checkpoints were saved every 50,000 decisions and the reported checkpoint was chosen on the calibration recordings. On those recordings the chosen agents still emitted more CO~2~ than actuated control (+10.2%, +6.1% and +4.2%), and the local agent stayed at +10% to +12% from 150,000 decisions on, so the result is not explained by stopping its training early; it is a property of these configurations and this reward.

All controllers respect the pedestrian minimum green, a maximum green of 60 s and a yellow of 3 s, and none was tuned on the 39 test recordings; Table 2 (Section 3.4) summarises them. Each controller is run with three evaluation seeds (driver noise) on the same demand; the reference is actuated control with the same demand and the same seeds. Three seeds were fixed in advance as the smallest number that lets the baseline status of every vehicle-cell come from two other independent runs; whether they suffice was checked post hoc with ten seeds (Section 3.5). The analysed vehicles are those that enter after the first five minutes of a recording, in whole five-minute windows (between 8,500 and 8,750 per seed over the 39 recordings; 26,247 vehicle-cells for Max-Pressure and for the new controller of Section 3.4, and between 25,590 and 26,149 for the PPO agents).

## Paired design

A vehicle is identified by recording and vehicle id, and its scheduled departure is the same in every run. For a cell (controller $c$ and seed $k$), the pair difference of vehicle $i$ is the value under the controller minus the value under actuated control, for CO~2~ (g), delay (SUMO time loss, s) and stopped time (s):

$$\Delta_{i,k} = y_{i,k}^{c} - y_{i,k}^{\text{act}}. \qquad (3)$$

 The *baseline status* of a vehicle in a cell is derived from the actuated runs of the other two seeds only, never from the seed of the cell: a *baseline stopper* is a vehicle with positive stopped time in at least one of them, and its baseline stop probability, time loss, speed and stopped time are averages over those two seeds:

$$s_{i,k} = \mathbb{1}\Big[\max_{k' \neq k} \text{stop}_{i,k'}^{\text{act}} > 0\Big], \qquad \bar{x}_{i,k} = \tfrac{1}{2} \sum_{k' \neq k} x_{i,k'}^{\text{act}}. \qquad (4)$$

 Fig. 3 summarises the design. The artefact that the rule removes is measured by a *placebo*: the same decomposition on pairs of actuated runs of different seeds, with the status taken from the third seed (six ordered pairs), and, for comparison, with a status that wrongly includes the reference run. Four alternative definitions of the status are examined in Section 3.5.

![Fig. 3 Paired vehicle-level design. The same vehicles are run under actuated control and under another controller (schematic time-space diagrams with illustrative signal times; stopping vehicles dashed, non-stopping vehicles solid, red intervals hatched: a green held longer lets vehicles that stopped before pass on approach A, and makes vehicles that passed before stop on approach B). Each vehicle is compared with itself, its baseline status comes from the other seeds, and three analyses follow (thumbnails show the real results for Max-Pressure of Figs. 5 to 7).](figures/xai_v2_fig_design_rev.png){#fig:design width=100%}

## Analyses

*Decomposition.* The pair differences of all vehicle-cells are summed by baseline status of the cell, which splits the net change into a gain $G$ of the stoppers and a cost $C$ of the non-stoppers, with the ratio $\rho$ that tells a saving controller from one that does not:

$$G = \frac{100 \sum_{s_{i,k}=1} \Delta_{i,k}}{\sum_{i,k} y_{i,k}^{\text{act}}}, \quad C = \frac{100 \sum_{s_{i,k}=0} \Delta_{i,k}}{\sum_{i,k} y_{i,k}^{\text{act}}}, \quad \text{net} = G + C, \quad \rho = \frac{-G}{C}. \qquad (5)$$

Estimates are ratios of sums, expressed as a percentage of the total baseline CO~2~ of all vehicles and of the baseline CO~2~ of the group, with 95% percentile intervals from 5,000 bootstrap draws that resample the 16 recording days, because recordings of one day share conditions [@efron1993bootstrap]. For the comparison of controllers the same decomposition is run on each (2,000 draws). At approach level, approaches with at least 30 vehicles are evaluated in the same way, and an approach is called *clearly* different from zero if the t-statistic of the mean pair difference over its vehicles exceeds 1.96 in absolute value; the same statistic is computed for single placebo pairs.

*Recording level.* The outcome of a recording is its percentage change in CO~2~ (and its mean change in delay) against actuated control over the three seeds. Eleven descriptors of the recording that are known before deployment (city, duration, cycle length, vehicles per hour, actuated time loss, stopped share, speed, share of trucks and buses, trip length, variability and dispersion of the arrivals) are related to the outcome by Spearman correlation with Holm correction [@holm1979], and predicted by ridge regression (penalty 10), random forest [@breiman2001] (500 trees, minimum leaf 3) and gradient boosting [@friedman2001] (200 trees, depth 2, learning rate 0.05) with leave-one-day-out cross-validation over the 16 days. The random forest is the primary model, its R^2^ is measured against the training mean, and the permutation p-value uses 200 permutations of the outcome.

*Vehicle level: eleven predictors.* The pair difference of CO~2~ of a vehicle in a cell is predicted from features that are known before deployment: baseline stop probability, time loss, speed and stopped time, vehicle class, approach, approach share of demand, cycle length and vehicles per hour. Eleven predictors are compared under the same leave-one-day-out cross-validation, R^2^ against the training mean: a single-feature linear model on baseline time loss, ridge regression, a depth-3 decision tree, an explainable boosting machine [@lou2013ebm], random forest [@breiman2001], extremely randomised trees [@geurts2006extratrees], histogram gradient boosting, LightGBM [@ke2017], XGBoost [@chen2016xgboost], CatBoost [@prokhorenkova2017catboost] and a neural network with two hidden layers of 32 units. Hyperparameters are fixed and not tuned, with the minimum leaf size scaled to the sample. The intervals come from a bootstrap over days (300 draws). The score is the leave-one-day-out

$$R^2 = 1 - \frac{\sum (\Delta - \hat{\Delta})^2}{\sum (\Delta - \bar{\Delta}_{\text{train}})^2}, \qquad (6)$$

where $\hat{\Delta}$ is predicted by a model that never saw the day. The *noise ceiling* is the mean pairwise correlation of the pair difference of the same vehicle across the three seeds,

$$r_{\max} = \operatorname{mean}_{k<k'} \operatorname{corr}(\Delta_{\cdot,k}, \Delta_{\cdot,k'}): \qquad (7)$$

a model that predicts the expected effect of a vehicle cannot explain more than this share of the variance of a single run. The main model is LightGBM with the features above and city indicators; the reported deciles are those of its predictions.

*Explanation.* Eleven explanation outputs are computed for the ten non-city features: TreeSHAP [@lundberg2020] for LightGBM on 20,000 sampled vehicle-cells, the native term importance of the explainable boosting machine, and permutation importance [@fisher2018permutation] on 8,000 sampled vehicle-cells for nine of the predictors. Agreement is measured by the Spearman correlation of the importances with TreeSHAP, by the share of importance carried by the four *baseline-experience* features (stop probability, time loss, stopped time, speed), and by whether the two leading features are of this family. Stability across places is checked by fitting the model to each city. A depth-3 decision tree on baseline time loss and baseline stop probability is the *two-feature rule*. The SHAP values describe the fitted model, not the controller.

*Across controllers.* The correlation of the per-vehicle effect (mean over seeds) between controllers shows whether the same vehicles gain and bear a cost; the Max-Pressure model (out of fold) is applied to the other controllers.

*Leakage audit.* Six checks were fixed beforehand. (L1) The baseline features of every vehicle-cell are recomputed independently from the actuated runs of the other two seeds and compared with the stored values. (L2) The feature set is checked to contain no outcome of a controller run (CO~2~, delay, stops). (L3) No recording or vehicle may belong to two recording days; the day is the unit of cross-validation, so that all cells of a vehicle fall in the same fold by construction. (L4) The CO~2~ effect is shuffled within each day and the whole cross-validation repeated (10 permutations); the out-of-fold R^2^ must not exceed zero. (L5) Features are removed by family (recording-level descriptors, baseline-experience features, and everything except city, cycle length and demand). (L6) The validation is repeated leaving out one city at a time.

## Explanation-guided controller and explanation model

*Stop-avoiding Max-Pressure (SAMP).* The explanation of Max-Pressure (Section 4) shows that its cost falls on vehicles that would not have stopped under actuated control, and that the pressure rule does not see them: a vehicle that approaches a green at speed adds no more to the pressure than one that waits. SAMP keeps the Max-Pressure loop and changes only the pressure of the group that holds the green (Fig. 4, Algorithm 2). With the notation of Eq. 1,

$$P_{\text{green}} = \sum_{(i,o) \in M_g} \big[\, n_i + (w-1)\, a_i - n_o \,\big], \qquad P_{\text{red}} = \sum_{(i,o) \in M_{g'}} \big[\, n_i - n_o \,\big], \qquad (8)$$

where $g$ holds the green and $a_i$ is the number of vehicles on lane $i$ that are within $D$ m of the stop line and move at 3 m/s or more, that is, the vehicles that ending the green would force to stop. Every 10 s after the minimum green the decision is

$$\text{end the green} \iff P_{\text{red}} > P_{\text{green}} \ \text{ or } \ t_{\text{green}} \geq 60\ \text{s}; \qquad (9)$$

 the maximum green, yellow and pedestrian minimum are those of Max-Pressure. With $w = 1$, SAMP reduces to Max-Pressure (Eqs. 1 and 2), and this identity was verified on a calibration recording. The controller needs the positions and speeds of vehicles within $D$ m of the stop line, as a radar or video detector provides, and no upstream report, forecast, model of the intersection or communication link. A protocol fixed beforehand (time-stamped) defines the grid $w \in \{2, 3\}$, $D \in \{40, 80\}$ m and the selection rule used for Max-Pressure: on the 16 calibration recordings, among the settings whose mean paired delay change against actuated control is not positive, the one with the lowest mean paired CO~2~ change. The selected setting ($w = 3$, $D = 40$ m: CO~2~ −5.0%, delay −15.1% on the calibration recordings) was run once on the 39 held-out recordings with three seeds and is reported whatever the result. SAMP is analysed on exactly the vehicle-cells, baseline statuses and day-level bootstrap draws of Max-Pressure, so the two are compared vehicle by vehicle.

*Advanced-MP and how SAMP differs from it.* The closest rule in the literature, Advanced-MP [@zhang2022advancedmp], also keeps the green for vehicles that are still moving. In the form implemented here it keeps the green of $g$ while

$$W\, d_g \geq Q_{g'}, \qquad Q_{g'} = \sum_{(i,o) \in M_{g'}} \big( h_i - h_o \big), \qquad (10)$$

where $d_g$ is the number of running vehicles (speed at least 0.1 m/s) on the incoming lanes of $g$ within $L = v_{\max} \times 10$ s of the stop line, the vehicles that can reach it within one decision interval, $h$ is the number of halted vehicles on a lane and $W$ a weight. It was added as a further baseline after the held-out run of SAMP, with the same loop, calibration recordings and selection rule ($W \in \{0.5, 1, 2, 3\}$; selected $W = 3$, also at the edge of its grid), and run once on the held-out recordings; this addition is recorded as a deviation from the protocol. Eqs. 8 and 10 make three differences explicit. (i) SAMP adds the moving vehicles to the pressure of the green next to the waiting ones and keeps the outgoing terms, so the decision still compares two pressures; Advanced-MP compares the running demand of the green with the halting pressure of the red, and the queue of the green no longer enters. (ii) SAMP counts only vehicles that move at 3 m/s or more within $D = 40$ m, the ones that a cut would turn into stoppers; on 81% of the approaches 40 m is the whole modelled lane, so the speed threshold, more than the distance, selects them. Advanced-MP counts every vehicle running faster than 0.1 m/s within 139 m at 50 km/h, here the whole lane. (iii) SAMP with $w = 1$ is exactly Max-Pressure, so its difference from Max-Pressure is due to the added term alone; Advanced-MP has no such nesting. An ablation of $w$, $D$ and the decision interval (Section 3.5) tests the independent contribution of the term. The term comes from the emission explanation rather than from throughput.

![Fig. 4 How SAMP counts vehicles (schematic). On the lanes of the group on green, vehicles that move at 3 m/s or more within D of the stop line (hatched), which ending the green would force to stop, enter the pressure with weight w; all other vehicles count once, as in Max-Pressure. After the minimum green, every 10 s, the green ends when the pressure of the group on red is larger, and after at most 60 s (Eqs. 8 and 9).](figures/xai_fig_samp_schematic_rev.png){#fig:sampschem width=100%}

::: {custom-style="Table Caption"}
Algorithm 2 Stop-avoiding Max-Pressure (SAMP) for one green of phase group $g$. Inputs: green movements of $g$ and of the other group, weight $w$, distance $D$, decision interval $\Delta t = 10$ s, pedestrian minimum green, maximum green 60 s, yellow 3 s.
:::

| Step | Action |
|:-:|:----------------------------------------------------------------------|
| 1 | At the onset of the green of $g$, set its duration to the maximum green. |
| 2 | Keep the green until the pedestrian minimum green has elapsed. |
| 3 | Every $\Delta t$ s, count on each incoming lane $i$ of $g$ the vehicles $n_i$ and the moving vehicles $a_i$ within $D$ m of the stop line (speed at least 3 m/s), and on each lane the vehicles $n$ for the other group and the outgoing lanes. |
| 4 | Compute $P_{\text{green}}$ over the movements of $g$ and $P_{\text{red}}$ over the movements of the other group (Eq. 8). |
| 5 | Apply the decision rule (Eq. 9): end the green (yellow, then the other group) or keep it for another $\Delta t$ s and return to step 3. |

::: {custom-style="Table Caption"}
Table 2 Controllers compared, with the information each one uses and its settings. All were selected or trained on the 16 calibration recordings and respect the pedestrian minimum green, a maximum green of 60 s and a yellow of 3 s.
:::

| Controller | Decision rule | Information used | Settings |
|:--|:----------|:----------|:----------|
| Actuated (reference) | SUMO actuated logic: extend the green while vehicles are detected | Detector calls | As above |
| Max-Pressure | End the green when the other group has the larger pressure (Eqs. 1, 2) | Vehicles on the incoming and outgoing lanes | $\Delta t$ = 10 s, all vehicles counted |
| Advanced-MP | Keep the green while weighted running demand covers the halting pressure of the other group (Eq. 10) | Running vehicles within $v_{\max} \times \Delta t$; halted vehicles | $W$ = 3, $\Delta t$ = 10 s |
| SAMP (proposed) | Max-Pressure with moving vehicles near the stop line added to the pressure of the green (Eqs. 8, 9) | Vehicle counts; positions and speeds within $D$ of the stop line | $w$ = 3, $D$ = 40 m, $\Delta t$ = 10 s |
| PPO, local | Learned policy: keep or end the green | Local queues and phase | Reward −CO~2~; every 5 s; 275,000 decisions |
| PPO, look-ahead | Learned policy: keep or end the green | Local queues, phase and report of arriving vehicles | As above; 275,000 and 800,000 decisions |

*Status-gated additive model (SGA).* The finding that the effect is a gain for one status and a cost for the other is built into an explanation model. SGA has two additive glass-box heads, explainable boosting machines without interactions [@lou2013ebm], one fitted on the vehicle-cells whose vehicle stopped in at least one other seed and one on the others; the prediction of a vehicle is the head of its status,

$$\hat{y} = \beta_{s} + \sum_{j} f_{s,j}(x_j), \qquad s \in \{\text{stopper}, \text{non-stopper}\}, \qquad (11)$$

so each prediction is the sum of a status intercept and one term per feature, without approximation. The features are the ten non-city features of the other predictors, the settings (64 bins, learning rate 0.03, at most 2,000 rounds, four outer bags, minimum leaf 100) are fixed in the protocol, and the evaluation is the leave-one-day-out scheme of the eleven predictors with 2,000 bootstrap draws over days. The protocol fixes the claim rule beforehand: SGA matches the other models if the interval of its R^2^ difference against the best of the eleven includes zero.

## Robustness and operational analyses

The analyses of this section were specified after the pre-specified test and are post hoc. They test the robustness of the findings and the traffic performance of the controllers; they do not replace the pre-specified results of Sections 4.1 to 4.9, which remain the primary estimates.

*Ten seeds.* Actuated control, Max-Pressure, Advanced-MP and SAMP were rerun with ten seeds (0 to 9) on the same recordings, demand and settings with SUMO 1.29.0; the primary runs used SUMO 1.28.0. A rerun of seeds 0 to 2 reproduces the primary runs closely but not exactly (total CO~2~ within 0.6%, per-vehicle correlation 0.88 to 0.91), so the reruns are analysed on their own and not pooled with the primary runs. The difference does not come from the simulator version: the 117 actuated runs of seeds 0 to 2 on the held-out recordings (38,052 vehicles), repeated with SUMO 1.28.0, are identical vehicle by vehicle to those made with SUMO 1.29.0 (largest CO~2~ difference below 10^−13^ g, no difference in delay or stops), and so are the Max-Pressure and SAMP runs of the one recording checked with both versions. It therefore lies in the rerun pipeline, which rebuilt the simulation inputs in a new software environment; its exact source was not isolated. The baseline status of a vehicle-cell is taken from the two other seeds of its triplet (seeds 0 to 2, 3 to 5 and 6 to 8; seed 9 with seeds 0 and 1), as in the primary design, and, as alternatives, from any of the nine other seeds or from at least half of them.

*Status definitions.* On the primary runs the stopper is also defined as a vehicle that stopped in both other seeds (B), whose mean stopped time in the other seeds is at least 5 s (C) or at least 10 s (D), and, for contrast only, from the same-seed actuated run (E), the circular rule that the design avoids.

*Demand and congestion.* Demand was scaled to 0.8 and 1.2 of the observed demand by removing vehicles at random or by duplicating vehicles with an entry time shifted by up to 30 s, keeping the observed routes and vehicle classes (seeds 0 to 2, SUMO 1.29.0); the baseline status comes from the actuated runs at the same demand. On the primary runs the recordings were split into terciles of their actuated mean delay (13 recordings each).

*Ablation.* With seeds 0 to 2 (SUMO 1.29.0), SAMP was run with $w \in \{2, 3, 4\}$ at $D$ = 40 m, with $D \in \{20, 40, 80\}$ m and the whole lane at $w$ = 3, and both SAMP and Max-Pressure with a decision interval of 5 s. In these runs and in those with detector errors, the actuated reference is rerun with the same simulator version and the baseline status is that of the primary design.

*Detector errors.* In the same setting, each vehicle on a lane is missed independently with probability 10% or 30% at every decision, and the distance and speed of the detected vehicles that enter the SAMP term receive Gaussian errors with standard deviations of 2 m and 1 m/s. Max-Pressure is SAMP with $w = 1$ under the same errors.

*A pressure-based learned controller.* A PressLight-style agent [@wei2019presslight] was added after the pre-specified test, under a protocol whose SHA-256 hash was recorded before its training. PressLight coordinates the signals of an arterial; here it is adapted to an isolated intersection with the decision points and limits of the other controllers: every 5 s after the pedestrian minimum green it keeps or ends the green, with a maximum green of 60 s. Its state is that of PressLight, the vehicles on the incoming lanes of each arm in three segments by distance to the stop line, the vehicles on the outgoing lanes and whether the arm has the green, with the elapsed green added; its reward is minus the absolute pressure of the intersection, so it never sees an emission. A double deep Q-network (two hidden layers of 64 units, learning rate 10^−3^, minibatches of 64, discount 0.9, replay memory of 100,000 decisions, exploration falling from 1 to 0.05 over 150,000 decisions, target network copied every 1,000 updates) was trained once for 300,000 decisions on the 16 calibration recordings, with a checkpoint every 25,000 decisions. The checkpoint was chosen on the calibration recordings with the selection rule of SAMP (225,000 decisions: CO~2~ −3.6% and delay −10.2% against actuated control), and the chosen agent was run once on the 39 held-out recordings with seeds 0 to 2 (SUMO 1.28.0). It is compared with the reruns of the same seeds, with the baseline status and the bootstrap of the ten-seed reruns.

*Traffic performance.* Besides CO~2~, the changes in delay (time loss), stopped time, number of stops (SUMO waiting count) and travel time are decomposed by baseline status and bootstrapped over days as in Eq. 5. The mean queue of an approach is the mean number of stopped vehicles, obtained from the total stopped time of its vehicles divided by the analysed period (Little's law); throughput is the number of vehicles that have left the intersection by the end of the recording. At approach level the same 148 approaches with at least 30 vehicle-cells are compared for delay and queue.

*Exposure proxy, NO~x~ and occupancy.* The emissions of a vehicle are not its exposure, which depends on the concentrations it drives through, and signalised intersections are recognised hot spots of exposure to vehicle-emitted particles [@goel2014]. No dispersion model was run; the stopped time of a vehicle, the time it spends halted in the queue near the stop line, is used as a proxy of its exposure there. NO~x~ is decomposed in the same way as CO~2~. Because SinD contains no occupancy data, person-weighted delay is computed under three assumed occupancies for cars, buses and trucks: 1.1, 10 and 1 (low), 1.3, 20 and 1 (central) and 1.6, 50 and 1 (high) persons per vehicle.

# Results

## The net saving is a balance of two larger effects

Over the 39 recordings Max-Pressure lowers the CO~2~ of the analysed vehicles by 2.2% (95% CI −3.3 to −0.7), or by 1.8% on average over recordings, with a gain in 67% of the recordings and on 10 of the 16 days. Table 3 shows how the net arises. The 59% of vehicles (95% CI 53 to 63) that stop under actuated control emit 9.3% of the total baseline CO~2~ less (−11.9 to −7.9), which is 13.2% of their own baseline CO~2~ (−17.8 to −10.9), or 5.6 g per vehicle (−6.6 to −4.7), with 4.8 s less delay. The other 41% emit 7.1% of the total baseline CO~2~ more (+5.3 to +10.6), which is 24.2% of their own baseline (+19.2 to +32.2), or 6.1 g per vehicle (+5.1 to +7.1), with 3.8 s more delay. The saving of the first group is 4.2 times the net saving and the cost of the second group is 3.2 times the net saving. Pooled over all vehicles, delay falls by 1.27 s per vehicle (−2.04 to −0.33) and stopped time by 1.34 s (−2.16 to −0.34), again as the sum of a gain for stoppers and a cost for non-stoppers.

::: {custom-style="Table Caption"}
Table 3 Pair differences (Max-Pressure minus actuated) by baseline status of the vehicle, over 39 held-out recordings and 3 seeds (26,247 vehicle-cells). CO~2~ in % of the total baseline CO~2~ of all vehicles and in % of the baseline CO~2~ of the group; 95% bootstrap intervals over recording days in brackets.
:::

| Baseline status | Share of vehicles | CO~2~ (% of total) | CO~2~ (% of group) | CO~2~ per vehicle (g) | Delay per vehicle (s) |
|:--|:-:|:-:|:-:|:-:|:-:|
| Stopper | 58.9% [53.4, 62.7] | −9.3 [−11.9, −7.9] | −13.2 [−17.8, −10.9] | −5.58 [−6.59, −4.68] | −4.81 [−5.96, −3.47] |
| Non-stopper | 41.1% | +7.1 [+5.3, +10.6] | +24.2 [+19.2, +32.2] | +6.09 [+5.05, +7.11] | +3.79 [+3.03, +4.51] |
| All vehicles | 100% | −2.2 [−3.3, −0.7] | — | −0.78 [−1.21, −0.21] | −1.27 [−2.04, −0.33] |

The decomposition is not an artefact of selecting vehicles by their reference experience. With the same status rule, the placebo gives changes of −0.7% to +0.7% for stoppers, −1.6% to +1.6% for non-stoppers and −0.9% to +0.9% in total over the six ordered pairs (three independent comparisons). If the status wrongly included the reference run, the placebo would produce a split of −2.8% to −3.8% for stoppers and +2.5% to +4.0% for non-stoppers, a spurious effect that for stoppers is about a third of the one reported, which is why the other seeds are used. Part of the split is structural: a vehicle that does not stop has no stop to save, so any perturbation of the signals can only cost it. The next subsection measures how much of the split any controller produces.

## Every controller transfers; only the balance tells them apart

Table 4 and Fig. 5 apply the same decomposition to the PPO agents. All of them move emissions between the same two groups, and the group that bears the cost is the same: vehicles that do not stop under actuated control emit 10.9% to 13.3% more. What differs is the other side. Under Max-Pressure the stoppers save 9.3%, which is 1.3 times the cost of the non-stoppers; under the PPO agents they save nothing that can be told from zero (+1.2%, +6.1% and −0.9% of the total baseline CO~2~, with intervals that include zero), so that the net is +10.0% to +19.5% and delay rises by 4.6 to 8.3 s per vehicle. The longer training run of the look-ahead agent moves the stoppers from +1.2% to −0.9% and the net from +12.9% to +10.0%, which is the right direction and far from a saving. A controller that cuts emissions is therefore not one that avoids the transfer, but one whose gain for the vehicles that stop exceeds the cost for the vehicles that do not.

::: {custom-style="Table Caption"}
Table 4 Decomposition for the controllers on the same 39 recordings and 3 seeds. CO~2~ in % of the total baseline CO~2~ of all vehicles; gain-to-cost ratio = −(stoppers)/(non-stoppers); delay in s per vehicle; 95% bootstrap intervals over recording days in brackets.
:::

| Controller | Stoppers | Non-stoppers | Net CO~2~ | Gain-to-cost ratio | Delay (s) | Recordings with a CO~2~ gain |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| Max-Pressure | −9.3 [−11.9, −7.9] | +7.1 [+5.3, +10.6] | −2.2 [−3.3, −0.7] | 1.31 | −1.27 [−2.04, −0.33] | 67% |
| PPO, local, 275k steps | +6.1 [−7.1, +16.0] | +13.3 [+9.0, +17.1] | +19.5 [+6.3, +32.0] | −0.46 | +8.31 [+2.96, +14.43] | 21% |
| PPO, look-ahead, 275k steps | +1.2 [−5.3, +5.5] | +11.7 [+8.3, +15.8] | +12.9 [+7.9, +17.4] | −0.10 | +5.15 [+3.39, +7.35] | 5% |
| PPO, look-ahead, 800k steps | −0.9 [−7.9, +3.3] | +10.9 [+8.1, +14.5] | +10.0 [+3.3, +15.2] | +0.09 | +4.59 [+2.43, +6.66] | 26% |

![Fig. 5 Controllers compared with the same protocol. (a) Change in CO~2~ by baseline status of the vehicle (baseline stoppers solid, baseline non-stoppers hatched) and net (dotted), in % of the total baseline CO~2~, with 95% intervals over recording days; the grey band is the range of the placebo; the percentages give the recordings with a CO~2~ gain. (b) Change in delay per vehicle.](figures/xai_v2_fig_controllers_rev.png){#fig:controllers width=100%}

The same vehicles tend to gain under different controllers. The per-vehicle effect, averaged over the seeds, correlates between Max-Pressure and the three PPO agents with Spearman coefficients of 0.39, 0.46 and 0.50, and between the PPO agents with 0.46 to 0.60 (8,555 vehicles present under all four controllers). A Max-Pressure model that predicts the effect out of fold ranks the vehicles under the PPO agents as well: Spearman 0.29 for each of the three PPO agents (0.39 for Max-Pressure itself) between its prediction and the observed effect; the decile with the largest predicted saving changes by −1.8 to −6.9 g per vehicle, against +8.7 to +11.5 g for the decile with the largest predicted cost, around a mean of +3.5 to +6.7 g. Which vehicles gain is, to a good part, a property of the vehicle and its approach, not of the algorithm.

## The saving is distributed unevenly across approaches

Of the 104 approaches with at least 30 vehicles (37 recordings) under Max-Pressure, 62% have a lower CO~2~ and 38% a higher one, and 11.5% and 5.8% respectively differ clearly from zero (|t| > 1.96; Fig. 6). On single pairs of actuated runs, the placebo gives 4.7% to 8.5% of the approaches below −1.96 and 4.7% to 8.5% above +1.96, and 44% to 56% with a lower CO~2~. Against this, the share of approaches that clearly gain is above the noise of the rule, whereas the share that clearly lose is at the placebo level: no approach can be singled out as a loser at this sample size of about 50 vehicles per approach, although the point estimates differ in sign between the approaches of one intersection in 76% of the 33 recordings with at least two such approaches. The median change of an approach is −2.0%, the 10th percentile −12.4% and the 90th percentile +10.5%; Table A2 in the Appendix gives these values by city. The approaches that clearly gain or clearly lose lie mostly in Changchun (6 and 4 of its 16 approaches), whose approaches carry about four times as many vehicles as those of the other cities (median 206.5 against 44.5 to 50), so that a change of a given size is easier to detect there; the placebo was not computed by city. The objective of Max-Pressure, the pressure, does not constrain this distribution; approach-level delay and queues are reported in Section 4.11.

![Fig. 6 Change in CO~2~ of each approach (n = 104) under Max-Pressure, ordered by effect; saturated bars with an outline are clearly different from zero (|t| > 1.96), pale bars are not. 62% of the approaches emit less, 11.5% clearly so; 38% emit more, 5.8% clearly so. In single placebo pairs 4.7% to 8.5% of the approaches fall clearly on each side. Table A2 lists the values by city.](figures/xai_v2_fig_approaches_rev.png){#fig:arms width=62%}

## Which recording gains cannot be inferred from site descriptors, which vehicle gains can be ranked

At recording level Max-Pressure helps in 67% of the recordings (CO~2~, mean over the three seeds), and the descriptors of the site give no evidence of predicting the size of the gain (Table 5): no Spearman correlation survives Holm correction (smallest adjusted p = 0.055, for delay and the city of Changchun), and the leave-one-day-out R^2^ of the random forest is −0.02 for CO~2~ (permutation p = 0.23) and 0.08 for delay (p = 0.07); ridge regression and gradient boosting reach at most 0.03 for CO~2~ and are negative for delay. With 39 recordings in 16 days the study excludes large site effects, and none of the considered descriptors identifies a site on which the controller should be withheld or promised.

::: {custom-style="Table Caption"}
Table 5 Predictability of the effect of Max-Pressure at recording level. Leave-one-day-out cross-validation over 16 recording days; R^2^ against the training mean.
:::

| Target | Ridge | Random forest (permutation p) | Gradient boosting |
|:--|:-:|:-:|:-:|
| Recording, CO~2~ | −0.32 | −0.02 (0.23) | 0.03 |
| Recording, delay | −0.03 | 0.08 (0.07) | −0.01 |

At vehicle level the pair difference is noisy by nature: its correlation across seeds is 0.46, which caps the R^2^ that any model can reach near 0.46. Within that ceiling the LightGBM model reaches a leave-one-day-out R^2^ of 0.111 (95% CI 0.043 to 0.202), about a quarter of what is attainable, and it ranks the vehicles well (Fig. 7a): the decile with the largest predicted saving saves 13.1 g per vehicle (−16.3 to −9.2) and carries 168% of the net saving of all vehicles (112% to 466%; a ratio to a small net, so the grams are the stable figure), and the decile with the largest predicted cost emits 7.4 g more per vehicle (+5.7 to +8.9). The observed means fall monotonically over the ten deciles, and the predictions are somewhat too extreme in the tails (calibration slope 0.83, 0.60 to 1.02). Sorting by baseline time loss alone puts the decile with the largest saving at −12.4 g (−15.5 to −7.6), so for this controller most of the ranking is already in one feature.

![Fig. 7 (a) Predicted (dashed, circles) and observed (solid, squares) mean CO~2~ change per vehicle by decile of the predicted effect for Max-Pressure (leave-one-day-out). (b) Mean absolute SHAP contribution of the eight leading features; the three baseline-experience features are filled, the others open.](figures/xai_v2_fig_ranking_shap_rev.png){#fig:shap width=100%}

## The explanation does not depend on the model

Table 6 and Fig. 8a compare eleven predictors. For Max-Pressure the leave-one-day-out R^2^ lies between 0.099 (one feature, linear) and 0.143 (ridge regression), and all intervals overlap: ridge regression, CatBoost, extremely randomised trees, the explainable boosting machine and the neural network reach 0.133 to 0.143, the boosted trees and the forest 0.109 to 0.126, and the depth-3 tree 0.125. Model choice moves R^2^ by 0.04; the information lies in the baseline experience of the vehicle, not in the learner. The finding is in line with the observation that tree ensembles and simpler models are close on tabular data of this size [@grinsztajn2022tabular], and it means that the explanation can be given by the simplest adequate model. For the longest PPO agent the predictors are less skilful (R^2^ 0.00 to 0.10, extremely randomised trees best) and the single feature does not predict at all.

::: {custom-style="Table Caption"}
Table 6 Eleven predictors of the vehicle-level CO~2~ effect, leave-one-day-out. R^2^ with 95% bootstrap intervals over days; mean CO~2~ change (g per vehicle) in the decile of the largest predicted saving and of the largest predicted cost for Max-Pressure. Features as in the Methods without city indicators.
:::

| Predictor | Max-Pressure R^2^ | Largest saving (g) | Largest cost (g) | PPO look-ahead 800k R^2^ |
|:--|:-:|:-:|:-:|:-:|
| One feature (baseline time loss), linear | 0.099 [0.051, 0.147] | −11.7 | +8.3 | 0.004 [−0.012, 0.036] |
| Ridge regression | 0.143 [0.090, 0.252] | −14.6 | +7.5 | 0.052 [0.010, 0.113] |
| Decision tree (depth 3) | 0.125 [0.088, 0.203] | −11.6 | +7.5 | −0.016 [−0.047, 0.030] |
| Explainable boosting machine | 0.135 [0.092, 0.250] | −13.7 | +8.6 | 0.057 [0.042, 0.108] |
| Random forest | 0.126 [0.069, 0.224] | −13.9 | +8.0 | 0.051 [0.023, 0.115] |
| Extremely randomised trees | 0.140 [0.087, 0.245] | −14.7 | +7.8 | 0.100 [0.071, 0.135] |
| Histogram gradient boosting | 0.119 [0.072, 0.223] | −13.9 | +7.7 | 0.065 [0.046, 0.107] |
| LightGBM | 0.109 [0.058, 0.200] | −13.1 | +7.4 | 0.068 [0.042, 0.108] |
| XGBoost | 0.119 [0.075, 0.200] | −12.9 | +7.3 | 0.076 [0.055, 0.135] |
| CatBoost | 0.142 [0.092, 0.232] | −13.9 | +7.9 | 0.049 [0.027, 0.118] |
| Neural network (2 x 32) | 0.133 [0.068, 0.240] | −13.9 | +7.9 | 0.015 [−0.109, 0.085] |

The explanations agree as well (Fig. 8b; Table A3 in the Appendix lists the shares). For Max-Pressure the importances of the other explanation outputs correlate with TreeSHAP at Spearman 0.66 to 0.95 (ridge regression 0.66, the neural network 0.72, the other tree models and the explainable boosting machine 0.78 to 0.95), the four baseline-experience features carry 59% to 100% of the importance, and in nine of the eleven outputs both leading features belong to this family; the two exceptions, XGBoost and CatBoost, put the approach share of demand second. Whatever the learner and whatever the explanation method, the question of which vehicles gain is answered by what the vehicle experiences under actuated control. For the PPO agent the picture changes: the outputs of the boosted trees agree among themselves (Spearman 0.87 to 0.99), but outside ridge regression (98%) the baseline-experience features carry 29% to 62% of the importance, and the approach share of demand and the demand of the recording rank high. The effect of a learned policy depends more on the approach and the demand it faces than on the experience of the individual vehicle, and its ranking from baseline experience is weak.

![Fig. 8 (a) Leave-one-day-out R^2^ of eleven predictors of the vehicle-level CO~2~ effect for Max-Pressure, with 95% intervals over days; the noise ceiling is the cross-seed correlation. (b) Share of the importance held by each of the four baseline-experience features (fill patterns) and by all other features (open) in eleven explanation outputs; the labels give the four features together (values in Table A3).](figures/xai_v2_fig_models_rev.png){#fig:models width=100%}

## What describes the ranking

SHAP attributes the ranking mainly to three baseline-experience features (Fig. 7b): the baseline stop probability of the vehicle (mean absolute contribution 3.34 g), its baseline stopped time (2.11 g) and its baseline time loss (1.73 g); they are followed by the demand of the recording (1.07 g), the approach share of demand (0.98 g) and the baseline speed (0.95 g). Fitted to each city separately, the model has baseline-experience features in all three leading places in Changchun, Tianjin and Xi'an; in Chongqing the demand of the recording takes the third place. The leading features are correlated with each other, so their individual shares are not separable; together they restate the stopper split in a graded form. The partial dependence is monotone (Table 7). A vehicle that never stopped in the other seeds has its predicted change raised by 3.1 g (observed +6.1 g), one that stopped in both has it lowered by 4.0 g (observed −7.9 g), and almost no baseline time loss (at most 0.9 s) raises the prediction by 3.4 g and more than 8.5 s lowers it by 1.0 to 2.0 g (observed +8.6 g against −5.0 and −10.7 g).

::: {custom-style="Table Caption"}
Table 7 SHAP contribution (g CO~2~ per vehicle, relative to the average prediction) and observed mean pair difference (g) by level of the two leading features for Max-Pressure; negative values mean a saving.
:::

| Baseline time loss of the vehicle (s) | SHAP (g) | Observed (g) | Baseline stop probability | SHAP (g) | Observed (g) |
|:--|:-:|:-:|:--|:-:|:-:|
| ≤ 0.9 | +3.39 | +8.59 | 0 (never stopped) | +3.12 | +6.09 |
| 0.9 to 3.0 | −0.18 | +3.60 | up to 0.5 | +2.21 | +0.09 |
| 3.0 to 8.5 | −1.22 | −0.25 | above 0.5 | −4.04 | −7.94 |
| 8.5 to 17.4 | −2.01 | −4.97 | | | |
| above 17.4 | −1.01 | −10.70 | | | |

A rule that can be read gets all of the way: the depth-3 decision tree on baseline time loss and baseline stop probability alone (Fig. 9), with at least 522 vehicle-cells per leaf, reaches a leave-one-day-out R^2^ of 0.126 (0.124 to 0.126 for depths 2 to 4), a little more than the LightGBM model used for TreeSHAP (0.111). Its leaves say that a vehicle that stopped in both of the other seeds and lost more than 52 s saves 21.9 g and one that lost 14 to 52 s saves 10.5 g, whereas a vehicle that stopped in at most one seed and lost less than 0.47 s emits 9.3 g more. The ranking can be monitored without the model by tracking the share of vehicles with low baseline delay on each approach.

![Fig. 9 Two-feature rule for the CO~2~ effect of Max-Pressure on a vehicle: a depth-3 decision tree on baseline stop probability and baseline time loss. Follow *yes* when the condition holds and *no* otherwise; each box under the root gives the share of vehicles and their mean effect, and each leaf gives the mean CO~2~ change of a vehicle (blue: saving, orange: cost; darker means larger).](figures/xai_v3_fig_rule_rev.png){#fig:rule width=100%}

## Leakage audit of the explanation

The audit found no leakage in the checks applied (Table 8). The baseline features recomputed from the other two seeds equal the stored values (largest difference 4 × 10^−15^ in all four features and three seeds), and the status of the own seed differs from the status used in 17% to 19% of the vehicle-cells, so the own seed is not used. No feature contains an outcome of a controller run, and no recording or vehicle belongs to two days. Shuffling the effect within days gives an out-of-fold R^2^ of −0.012 on average (largest −0.010 over 10 permutations), so the pipeline creates no skill from structure alone. Removing the recording-level descriptors, which are known for a recording but not when a vehicle arrives, leaves the skill unchanged (R^2^ 0.113); the baseline-experience features alone give 0.115; without them R^2^ is −0.014 and the top decile 0.0 g; with city, cycle length and demand only it is −0.004; leaving out one city at a time gives 0.112 and a top decile of −12.4 g. The ranking therefore comes entirely from the baseline experience of the vehicle, and it carries over to an unseen city. That experience is observed under actuated control, so the model explains the effect against a simulated or before-period reference; it is not a run-time forecast for an individual vehicle.

::: {custom-style="Table Caption"}
Table 8 Leakage audit for Max-Pressure: out-of-fold R^2^ and mean CO~2~ change in the decile of the largest predicted saving (the model of Fig. 7 gives 0.111 and −13.1 g).
:::

| Analysis | Out-of-fold R^2^ | Largest-saving decile (g) |
|:--|:-:|:-:|
| Full model, leave-one-day-out | 0.111 | −13.1 |
| Without recording-level descriptors (approach share, cycle length, vehicles per hour) | 0.113 | −13.3 |
| Baseline-experience features only | 0.115 | −13.0 |
| Without baseline-experience features | −0.014 | 0.0 |
| City, cycle length and vehicles per hour only | −0.004 | −0.2 |
| Leave-one-city-out (no city indicators) | 0.112 | −12.4 |
| Effect shuffled within days (10 permutations) | −0.012 (largest −0.010) | — |

## From explanation to design: the stop-avoiding controller

SAMP was run once on the held-out recordings with the setting selected on the calibration recordings. It lowers the CO~2~ of the analysed vehicles by 3.6% (95% CI −4.7 to −1.5), against 2.2% for Max-Pressure on the same vehicle-cells, a difference of −1.3 points (−1.9 to −0.3) with the same day-level draws for both controllers (Table 9, Fig. 10a). The gain comes from the side the explanation pointed to: the saving of the vehicles that stop is unchanged (−9.2% against −9.3% of the total baseline CO~2~), while the cost to the vehicles that would not have stopped falls from 7.1% to 5.7% (difference −1.4, −2.2 to +0.1, an interval that just includes zero), so the ratio of gain to cost rises from 1.31 to 1.62 (difference +0.31, +0.03 to +0.79). Delay does not pay for it: delay per vehicle changes by −1.33 s against −1.27 s for Max-Pressure, and the added delay of non-stoppers falls from 3.8 s to 3.1 s. SAMP also lowers the number of stops by 4.3% (−9.1 to −1.1), where Max-Pressure raises it by 2.6% (−4.3 to +7.3), a difference of −6.9 points (−8.9 to −3.7), and it lowers NO~x~ by 1.8% (−3.3 to −0.3), 2.2 points more than Max-Pressure (−2.8 to −1.2; Section 4.12). SAMP saves more CO~2~ than Max-Pressure in each of the three seeds (−3.2%, −5.0% and −2.5% against −2.2%, −2.7% and −1.8%), in 72% of the recordings against 67% and on 11 of the 16 days against 10. At recording level the advantage over Max-Pressure is not uniform: SAMP is better in 59% of the recordings (Wilcoxon p = 0.29), so the gain is a shift of the balance over the network, not an improvement at every site. Against Advanced-MP, which also holds the green for moving vehicles, the advantage is clearer: Advanced-MP saves 2.1% (−3.5 to +0.2) with the same cost to non-stoppers as Max-Pressure (+7.2%), and SAMP saves 1.4 points more (−2.3 to −0.8), lowers the cost to non-stoppers by 1.5 points (−2.2 to −0.9) and is better in 72% of the recordings (Wilcoxon p = 0.001). Holding the green for every vehicle in reach, as Advanced-MP does, therefore does not reproduce the gain; the result is consistent with weighing the vehicles that a cut would stop against those that already wait. At approach level 19% of the approaches emit clearly less under SAMP, against 12% under Max-Pressure, and 4% clearly more, against 6% (Table A2). The reruns of Section 4.10 qualify the size of the advantage over Max-Pressure: over ten seeds it is 0.8 points rather than 1.3, whereas the advantage over Advanced-MP is 1.6 points.

::: {custom-style="Table Caption"}
Table 9 SAMP, Max-Pressure and Advanced-MP on the 39 held-out recordings and 3 seeds (26,247 vehicle-cells; 26,249 for Advanced-MP). CO~2~ in % of the total baseline CO~2~; delay in s per vehicle; 95% intervals from 5,000 day-level bootstrap draws, the same draws for all controllers and for the differences.
:::

| Quantity | Max-Pressure | Advanced-MP | SAMP | SAMP minus Max-Pressure | SAMP minus Advanced-MP |
|:--|:-:|:-:|:-:|:-:|:-:|
| Vehicles that stop | −9.3 [−11.9, −7.9] | −9.3 [−12.1, −7.6] | −9.2 [−12.3, −7.6] | +0.1 [−0.9, +0.7] | +0.0 [−0.9, +0.6] |
| Vehicles that do not stop | +7.1 [+5.3, +10.6] | +7.2 [+4.8, +11.7] | +5.7 [+3.4, +10.2] | −1.4 [−2.2, +0.1] | −1.5 [−2.2, −0.9] |
| Net | −2.2 [−3.3, −0.7] | −2.1 [−3.5, +0.2] | −3.6 [−4.7, −1.5] | −1.3 [−1.9, −0.3] | −1.4 [−2.3, −0.8] |
| Ratio of gain to cost | 1.31 [1.07, 1.57] | 1.30 [0.99, 1.69] | 1.62 [1.16, 2.34] | +0.31 [+0.03, +0.79] | +0.33 [+0.14, +0.70] |
| Delay, all vehicles | −1.27 [−2.04, −0.33] | −1.09 [−1.99, +0.03] | −1.33 [−2.13, −0.28] | −0.06 [−0.23, +0.15] | −0.23 [−0.46, −0.04] |
| Delay, vehicles that do not stop | +3.79 [+3.03, +4.51] | +3.88 [+3.01, +4.78] | +3.13 [+2.14, +4.21] | −0.66 [−1.35, +0.19] | −0.75 [−1.11, −0.33] |
| Recordings with a CO~2~ gain | 67% | 59% | 72% | SAMP better in 59% | SAMP better in 72% |

The explanation of SAMP repeats the structure found for the other controllers. The eleven predictors reach R^2^ of 0.07 to 0.12 against a noise ceiling of 0.40, baseline time loss is one of the two leading features in all eleven explanation outputs and both leading features are baseline experience in nine, the two-feature rule reaches 0.108, and the shuffled effect gives −0.009. The rule also shows the limit of the new objective: vehicles with almost no baseline delay and no stop still emit more: 9.6 g under SAMP for time loss below 0.21 s, and 9.3 g under Max-Pressure for time loss below 0.47 s; SAMP protects the vehicles that would slow down, not those that pass freely, which a detector of longer range could reach.

![Fig. 10 Explanation-guided design. (a) Change in CO~2~ by baseline status and net under Max-Pressure (solid), Advanced-MP (hatched) and SAMP (dotted) on the same recordings, with 95% day-level intervals. (b) Head of the status-gated additive model for vehicles that do not stop: head intercept plus the term of baseline time loss, fitted on all days, for Max-Pressure (solid line) and SAMP (dashed line); dotted horizontal lines are the head intercepts. (c) The same for vehicles that stop.](figures/xai_fig_samp_sga_rev.png){#fig:samp width=100%}

## A status-gated model reads the difference between controllers

SGA explains each prediction exactly: the head intercept plus the ten terms reproduces every prediction to within 2 × 10^−14^ g. The exactness belongs to the model: the heads state what the model predicts, not a causal mechanism inside the simulator, and they are offered as an interpretable model in place of a post hoc explanation of a black box [@rudin2019]. Under the claim rule of the protocol SGA does not match the best predictor: its leave-one-day-out R^2^ is 0.116 (0.070 to 0.212) for Max-Pressure against 0.143 for ridge regression (difference −0.027, −0.041 to −0.008), 0.092 for SAMP against 0.117 for extremely randomised trees (−0.024, −0.042 to −0.018), and 0.045 for the PPO agent against 0.100 (Table 10). These values are low in absolute terms because the target is the difference of two single noisy runs: against the noise ceiling of 0.46 for Max-Pressure and 0.40 for SAMP, SGA reaches about a quarter of the variance that a model of the expected effect could explain, as do the eleven predictors (0.099 to 0.143 for Max-Pressure), and it uses the same features and the same day-level folds as the audited predictors of Table 8. The structure costs between 0.02 and 0.03 of R^2^ for the two pressure controllers, and the decile of its largest predicted saving still saves 13.5 g per vehicle for Max-Pressure, against 11.6 to 14.7 g for the other predictors. What SGA gives in return is a direct reading of the effect: about half of the variance of its predictions lies between the two heads (52% for Max-Pressure, 47% for SAMP), against 19% for the PPO agent, whose effect depends less on the status. Read across controllers, the heads locate the gain of SAMP (Fig. 10b and c): the intercept of the stopping head is unchanged (−5.58 g for Max-Pressure, −5.52 g for SAMP), the intercept of the non-stopping head falls from +6.09 g to +4.87 g, and the term of baseline time loss in that head lies below the Max-Pressure curve for vehicles that lose between about 0.2 and 10 s, the vehicles that SAMP lets through, while the two curves come close for vehicles without delay. A model fitted on one pressure controller transfers to the other with almost no loss (Spearman 0.34 from Max-Pressure to SAMP against 0.34 for SAMP's own model, and 0.36 from SAMP to Max-Pressure against 0.39), and less well to and from PPO (0.25 to 0.27).

::: {custom-style="Table Caption"}
Table 10 Status-gated additive model (SGA) against the best of the eleven predictors, leave-one-day-out. 95% intervals from 2,000 bootstrap draws over days; the difference uses the same draws. Between heads: share of the variance of the SGA predictions that lies between the two status heads.
:::

| Controller | SGA R^2^ | Best of eleven (R^2^) | Difference | Largest saving (g) | Between heads |
|:--|:-:|:-:|:-:|:-:|:-:|
| Max-Pressure | 0.116 [0.070, 0.212] | Ridge regression (0.143) | −0.027 [−0.041, −0.008] | −13.5 | 52% |
| SAMP | 0.092 [0.049, 0.192] | Extremely randomised trees (0.117) | −0.024 [−0.042, −0.018] | −13.2 | 47% |
| PPO, look-ahead, 800k steps | 0.045 [0.013, 0.067] | Extremely randomised trees (0.100) | −0.055 [−0.109, −0.024] | −7.6 | 19% |

## Robustness of the transfer and of the SAMP advantage

*Ten seeds and the definition of baseline status.* Table 11 repeats the decomposition with ten seeds and with alternative definitions of the baseline status. The transfer is robust: for Max-Pressure, Advanced-MP and SAMP the stoppers gain and the non-stoppers bear a cost under every definition, in each of the ten seeds and in both the primary runs and the reruns. With definitions B to D, which classify fewer vehicles as stoppers, the gain-to-cost ratio of Max-Pressure lies between 1.31 and 1.41; only the circular definition E, which the design avoids, inflates the split, to −14.8% and +12.6%. For the longest PPO agent the non-stoppers bear +12.8% to +12.9% under definitions B to D, and the stoppers gain no more than 3.0%. Over ten seeds the net saving is 1.7% for Max-Pressure (−3.1 to −0.04), 0.9% for Advanced-MP (−1.9 to +0.6) and 2.5% for SAMP (−3.5 to −1.0); per seed it ranges from −4.1% to +0.3% for Max-Pressure, from −3.2% to +1.8% for Advanced-MP and from −4.0% to −0.5% for SAMP, so that a single seed can show no saving for the first two. SAMP saves more than Advanced-MP in all ten seeds and in 30 of the 39 recordings (Wilcoxon p = 0.0001), by 1.6 points (−2.7 to −0.8). It saves more than Max-Pressure in eight of the ten seeds and in 21 of the 39 recordings (p = 0.10), by 0.8 points, with an interval whose upper bound is at zero (−1.6 to −0.003). A rerun of the three primary seeds changes the total CO~2~ of SAMP by +0.6% and that of Max-Pressure by −0.3% against the primary runs, and on those seeds the difference between them is 0.2 points (−1.3 to +0.9; Table 12). The advantage of SAMP over Max-Pressure is therefore consistent in direction but small, of the order of the change between the primary runs and the reruns, whereas its advantage over Advanced-MP is robust.

::: {custom-style="Table Caption"}
Table 11 Gain of baseline stoppers and cost of baseline non-stoppers (G / C, in % of the total baseline CO~2~) and their ratio ρ for ten seeds and five definitions of the baseline status. Primary runs: 3 seeds, SUMO 1.28.0; reruns: 10 seeds, SUMO 1.29.0, analysed separately. The net does not depend on the status definition. 95% intervals from day-level bootstrap draws.
:::

| Runs and baseline status | Stoppers | Max-Pressure G / C (ρ) | Advanced-MP G / C (ρ) | SAMP G / C (ρ) |
|:--|:-:|:-:|:-:|:-:|
| Primary, A: stopped in at least one other seed (design) | 58.9% | −9.3 / +7.1 (1.31) | −9.3 / +7.2 (1.30) | −9.2 / +5.7 (1.62) |
| Primary, B: stopped in both other seeds | 41.5% | −9.4 / +7.2 (1.31) | −9.3 / +7.2 (1.30) | −9.0 / +5.5 (1.65) |
| Primary, C: mean stopped time in other seeds ≥ 5 s | 39.3% | −9.0 / +6.8 (1.33) | −8.9 / +6.8 (1.31) | −8.5 / +5.0 (1.72) |
| Primary, D: mean stopped time in other seeds ≥ 10 s | 27.2% | −7.6 / +5.4 (1.41) | −7.4 / +5.3 (1.40) | −7.1 / +3.6 (2.00) |
| Primary, E: same seed (circular, for contrast) | 48.5% | −14.8 / +12.6 (1.18) | −15.2 / +13.0 (1.16) | −14.8 / +11.3 (1.32) |
| Ten seeds, other two seeds of the triplet | 56.2% | −10.0 / +8.2 (1.21) | −9.5 / +8.6 (1.11) | −9.4 / +6.9 (1.36) |
| Ten seeds, stopped in any of the nine other seeds | 68.5% | −8.6 / +6.9 (1.25) | −8.2 / +7.3 (1.13) | −8.6 / +6.1 (1.41) |
| Ten seeds, stopped in at least half of the nine other seeds | 47.9% | −11.0 / +9.3 (1.19) | −10.6 / +9.7 (1.10) | −10.1 / +7.6 (1.33) |
| Net, primary runs | | −2.21 [−3.25, −0.67] | −2.14 [−3.45, +0.15] | −3.55 [−4.71, −1.50] |
| Net, ten seeds | | −1.72 [−3.06, −0.04] | −0.94 [−1.88, +0.57] | −2.49 [−3.53, −1.00] |
| Net, range over the ten seeds | | −4.08 to +0.31 | −3.20 to +1.83 | −3.96 to −0.52 |
| SAMP minus Max-Pressure, primary / ten seeds | | | | −1.34 [−1.92, −0.34] / −0.76 [−1.62, −0.00] |
| SAMP minus Advanced-MP, primary / ten seeds | | | | −1.42 [−2.33, −0.78] / −1.55 [−2.70, −0.83] |

*Demand and congestion.* For the pressure controllers the stoppers gain 9.1% to 10.5% of the total baseline CO~2~ and the non-stoppers bear 4.8% to 8.4% at every demand level from 0.8 to 1.2 of the observed demand (Table 12). The net saving is largest at the highest demand for all three, where the gain-to-cost ratio is also highest (Max-Pressure 1.70, SAMP 1.98). SAMP saves 1.3 to 1.4 points more than Advanced-MP at every demand level, with intervals that exclude zero, and 2.4 points more than Max-Pressure at the lowest demand (−3.2 to −1.2); at the observed and the highest demand its advantage over Max-Pressure cannot be told from zero. The terciles of congestion in the primary runs show the same pattern: the ratio of Max-Pressure rises from 1.10 to 1.49 and that of SAMP from 1.06 to 2.46 from the least to the most congested third, and only in the most congested third does the interval of SAMP exclude zero; in the least congested third Advanced-MP raises CO~2~ (+1.5%). The stoppers gain (−7.5% to −12.9%) and the non-stoppers bear a cost (+3.0% to +13.4%) in every tercile for all three pressure controllers. For the PPO agents the non-stoppers bear a cost in every tercile (+9.2% to +17.1%), and in the most congested third the stoppers bear one as well (+3.4% to +15.2%), so that the net rises by 13.8% to 27.3%.

*Design choices.* With the same seeds and rerun pipeline (Table 12), the selected SAMP ($w$ = 3, $D$ = 40 m) saves 0.2 points more than Max-Pressure (−1.3 to +0.9), and the other weights and distances give differences between −0.06 and +0.48 points, all with intervals that include zero; $D$ = 80 m equals the whole modelled lane on every approach, since no incoming lane exceeds 74 m. At the 10 s decision interval the added term alone therefore does not produce a CO~2~ difference from Max-Pressure that can be told from zero in these reruns, although it lowers the number of stops in four of the five configurations (−0.4% to −3.4%, against +2.2% for Max-Pressure). With a decision interval of 5 s for both controllers, which lets SAMP act on moving vehicles sooner, SAMP saves 4.7% (−5.9 to −2.8) and 2.4 points more than Max-Pressure at the same interval (−3.6 to −0.8), while Max-Pressure does not gain from the shorter interval (−2.3% against −2.8%). This configuration was not part of the protocol and was examined after the pre-specified test, so it is reported as a direction for design and not as a result of the pre-specified test.

*Detector errors.* When each vehicle is missed with probability 10% or 30% at every decision and the positions and speeds read by SAMP carry errors, the transfer remains (stoppers −8.9% to −9.5%, non-stoppers +6.1% to +7.7%). Max-Pressure saves 1.8% and 1.7% with intervals that include zero, and SAMP saves 3.2% and 2.4% with intervals that exclude it; the difference SAMP minus Max-Pressure under the same errors is −1.4 points (−2.3 to −0.6) at 10% and −0.8 (−1.9 to +0.1) at 30%. SAMP keeps fewer stops than actuated control under both error levels (−3.1% and −2.0%), whereas Max-Pressure has more (+4.6% and +3.4%).

Across these tests the transfer from stoppers to non-stoppers holds for the three pressure controllers without exception, SAMP saves more than Advanced-MP in every test in which both were run, and SAMP has fewer stops than actuated control in every test (−2.0% to −7.0%), whereas Max-Pressure has more (+2.2% to +7.5%). The CO~2~ advantage of SAMP over Max-Pressure is small and depends on the conditions: it is clear at the lowest demand, with a 5 s interval and with 10% missed detections, and cannot be told from zero at the observed demand in the reruns.

*A pressure-based learned controller.* The PressLight-style agent transfers in the same way (seeds 0 to 2, 26,216 vehicle-cells): the stoppers gain 8.9% of the total baseline CO~2~ (−12.4 to −7.1) and the non-stoppers bear 7.8% (+6.2 to +11.2), for a net of −1.1% (−2.8 to +0.5) and a ratio of 1.14 (0.94 to 1.38). On the same seeds Max-Pressure saves 2.8% (−4.5 to −0.9), Advanced-MP 1.6% (−2.6 to +0.1) and SAMP 3.0% (−4.2 to −1.0). SAMP saves 1.9 points more than the agent (−3.2 to −0.3), mostly through a smaller cost to the non-stoppers (−1.5 points, −2.3 to −0.2), whereas the gains of the stoppers differ by 0.3 points (−1.6 to +0.6); at recording level SAMP is lower in 23 of the 39 recordings (Wilcoxon p = 0.26). The agent cannot be told from Max-Pressure (+1.7 points, −0.8 to +3.9), its net varies between seeds (+0.0%, +0.3% and −3.6%), and it lowers delay by 6.4% (−10.2 to +1.5) without lowering the number of stops (+4.4%, −7.2 to +11.1), whereas SAMP lowers them (−3.4%). A learned policy with a pressure reward thus shows the same transfer as the pressure rules, and its balance is less favourable than that of SAMP.

::: {custom-style="Table Caption"}
Table 12 Sensitivity of the net CO~2~ change (% of the total baseline CO~2~, gain-to-cost ratio ρ in parentheses) and of the differences between controllers, with 95% day-level intervals. Demand, ablation and detector-error rows: reruns of seeds 0 to 2 with SUMO 1.29.0; congestion rows: primary runs. The row at demand 1.0 and the reference row of the ablation come from the same runs but take the baseline status from the rerun and from the primary actuated runs, respectively (26,234 and 26,212 vehicle-cells). — : not run or not computed.
:::

| Setting | Max-Pressure | Advanced-MP | SAMP | SAMP minus Max-Pressure | SAMP minus Advanced-MP | Stops, Max-Pressure / SAMP (%) |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| **Demand (actuated delay)** | | | | | | |
| 0.8 (8.8 s) | −1.20 [−3.28, +0.47] (1.14) | −2.25 [−3.68, −0.86] | −3.62 [−5.11, −2.38] (1.53) | −2.42 [−3.21, −1.21] | −1.37 [−2.49, −0.31] | +2.8 / −7.0 |
| 1.0 (10.5 s) | −2.74 [−4.44, −0.84] (1.38) | −1.64 [−2.59, +0.13] | −2.95 [−4.16, −0.99] (1.47) | −0.21 [−1.34, +0.89] | −1.30 [−2.22, −0.56] | +2.3 / −3.4 |
| 1.2 (13.9 s) | −3.76 [−6.09, +0.15] (1.70) | −3.36 [−4.87, −0.61] | −4.65 [−6.02, −1.75] (1.98) | −0.89 [−2.96, +0.66] | −1.29 [−2.51, −0.22] | +7.5 / −4.3 |
| **Congestion tercile (actuated delay)** | | | | | | |
| Low (5.5 s) | −1.13 [−3.34, +1.60] (1.10) | +1.47 [−1.09, +4.60] | −0.69 [−3.69, +2.12] (1.06) | — | — | — |
| Medium (7.0 s) | −1.59 [−4.28, +0.73] (1.17) | −1.49 [−4.05, +1.39] | −2.90 [−4.92, +0.14] (1.32) | — | — | — |
| High (14.1 s) | −2.67 [−4.41, +0.62] (1.49) | −3.19 [−4.39, +0.39] | −4.44 [−5.90, −1.24] (2.46) | — | — | — |
| **Ablation of SAMP** | | | | | | |
| Reference: $w$ = 3, $D$ = 40 m, $\Delta t$ = 10 s | −2.76 [−4.47, −0.86] (1.39) | — | −2.95 [−4.16, −1.00] (1.47) | −0.20 [−1.30, +0.90] | — | +2.2 / −3.4 |
| $w$ = 2 | as above | — | −2.50 [−3.87, −0.61] (1.36) | +0.26 [−0.90, +2.21] | — | +2.2 / +0.9 |
| $w$ = 4 | as above | — | −2.28 [−3.29, −0.65] (1.40) | +0.48 [−0.96, +2.06] | — | +2.2 / −3.3 |
| $D$ = 20 m | as above | — | −2.55 [−3.77, −0.52] (1.37) | +0.21 [−0.67, +1.57] | — | +2.2 / −0.4 |
| $D$ = 80 m (whole lane) | as above | — | −2.82 [−4.16, −1.04] (1.46) | −0.06 [−1.83, +1.82] | — | +2.2 / −3.3 |
| $\Delta t$ = 5 s for both | −2.30 [−3.19, −1.21] (1.32) | — | −4.69 [−5.87, −2.76] (1.82) | −2.38 [−3.56, −0.77] | — | +3.8 / −3.6 |
| **Detector errors** | | | | | | |
| 10% of vehicles missed | −1.79 [−3.10, +0.21] (1.23) | — | −3.21 [−4.50, −0.92] (1.52) | −1.42 [−2.32, −0.63] | — | +4.6 / −3.1 |
| 30% of vehicles missed | −1.66 [−3.11, +0.56] (1.22) | — | −2.42 [−3.28, −0.99] (1.38) | −0.76 [−1.95, +0.06] | — | +3.4 / −2.0 |

## Traffic performance and approach-level delay

Table 13 reports the operational indicators. Under the three pressure controllers delay per vehicle falls by 10% to 13%, stopped time by 15% to 18% and travel time by 6% to 7% in the primary runs, and by 7% to 11%, 12% to 16% and 5% to 7% over ten seeds; for Advanced-MP the intervals include zero. The mean queue per approach falls by 12% to 15%, and the largest mean queue of an approach falls from 3.5 vehicles under actuated control to 2.7 to 3.4. Throughput by the end of the recording changes by less than 0.05%, as expected where all controllers serve the same demand, and about one vehicle per recording is still in the model at the end under every pressure controller (0.9 to 1.0, against 0.9 under actuated control). The pressure controllers differ in stops: Max-Pressure and Advanced-MP have 2% to 3% more stops, with intervals that include zero, and SAMP has 4.3% fewer (−9.1 to −1.1; −3.3% over ten seeds, −8.8 to +0.3). The PPO agents raise delay by 45% to 83%, stopped time by 60% to 112% and travel time by 24% to 44%, raise the largest approach queue by a factor of 3.0 to 4.4 and lower throughput by 0.9% to 1.7%, so that their CO~2~ penalty comes with a traffic penalty.

At approach level the transfer has a delay counterpart. Of the 148 approaches with at least 30 vehicle-cells, delay rises on 37% under Max-Pressure, 43% under SAMP and 52% under Advanced-MP, and by more than 2 s per vehicle on 7%, 13% and 14%; the median approach gains 0.5 s under Max-Pressure and SAMP and loses 0.05 s under Advanced-MP. The mean queue rises by more than 10% on 21% to 39% of the approaches. Across approaches the change in CO~2~ and the change in delay are correlated at 0.83 to 0.93, so the approaches that bear the emission cost are those that bear the delay cost. Under the PPO agents delay rises on 58% to 77% of the approaches and by more than 2 s on 53% to 63%.

::: {custom-style="Table Caption"}
Table 13 Traffic performance against actuated control, primary runs (39 recordings, 3 seeds) unless stated; changes in % with 95% day-level intervals. Queue: mean number of stopped vehicles per approach, from stopped time by Little's law. Approach rows: 148 approaches with at least 30 vehicle-cells. LA: look-ahead.
:::

| Indicator | Max-Pressure | Advanced-MP | SAMP | PPO local 275k | PPO LA 275k | PPO LA 800k |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| Delay (%) | −12.1 [−15.6, −4.6] | −10.4 [−15.1, +0.4] | −12.6 [−16.5, −3.8] | +83.2 [+37.8, +121.6] | +50.4 [+35.0, +62.0] | +44.7 [+31.3, +54.8] |
| Delay (s per vehicle) | −1.27 | −1.09 | −1.33 | +8.31 | +5.15 | +4.59 |
| Stopped time (%) | −17.9 [−22.5, −7.0] | −15.0 [−21.1, +0.0] | −16.5 [−21.5, −4.4] | +112.0 [+55.8, +158.0] | +66.3 [+49.2, +81.6] | +60.4 [+47.3, +73.0] |
| Number of stops (%) | +2.6 [−4.3, +7.3] | +2.3 [−1.6, +5.2] | −4.3 [−9.1, −1.1] | +7.3 [−16.3, +28.2] | +10.7 [−8.9, +28.2] | +5.3 [−13.1, +20.3] |
| Travel time (%) | −6.5 [−9.0, −2.2] | −5.6 [−8.7, +0.2] | −6.8 [−9.5, −1.8] | +43.9 [+18.9, +68.1] | +26.9 [+18.4, +34.4] | +23.9 [+15.2, +30.7] |
| Mean queue (%) | −15.0 | −12.1 | −15.0 | +102.8 | +66.0 | +58.5 |
| Largest mean approach queue (vehicles; actuated 3.53) | 3.40 | 3.12 | 2.69 | 15.4 | 11.8 | 10.5 |
| Throughput (%) | +0.01 | −0.02 | −0.04 | −1.69 | −0.90 | −1.06 |
| Approaches with higher delay (%; by more than 2 s) | 37.2 (7.4) | 52.0 (13.5) | 42.6 (12.8) | 58.1 (52.7) | 77.0 (62.8) | 75.7 (57.4) |
| Median change of approach delay (s) | −0.52 | +0.05 | −0.52 | +3.08 | +3.45 | +2.72 |
| Approaches with mean queue up by more than 10% (%) | 20.9 | 38.5 | 32.4 | 58.1 | 74.3 | 75.0 |
| Ten seeds: delay (%) | −10.8 [−15.0, −3.0] | −7.4 [−11.2, +1.2] | −9.2 [−11.9, −3.3] | — | — | — |
| Ten seeds: number of stops (%) | +3.6 [−3.7, +9.4] | +4.0 [−1.3, +8.0] | −3.3 [−8.8, +0.3] | — | — | — |
| Ten seeds: travel time (%) | −7.1 [−10.3, −1.3] | −4.7 [−8.2, +2.0] | −5.4 [−8.2, −0.4] | — | — | — |

## Exposure proxy, NO~x~ and person-weighted delay

The decomposition attributes tailpipe emissions to the vehicle that produces them, which is not the exposure of its occupants. Table 14 gives a proxy of exposure at the intersection, the stopped time of a vehicle, during which it waits in the queue of the intersection, a recognised hot spot of exposure to vehicle-emitted particles [@goel2014]. The proxy follows the same transfer: under the pressure controllers the stoppers spend 3.7 to 4.2 s less in the queue and the non-stoppers 2.3 to 2.9 s more, and SAMP moves the least of this time onto the non-stoppers; under the PPO agents both groups wait longer (+2.6 to +7.1 s and +7.0 to +9.0 s). Without a dispersion model these figures do not measure concentrations or doses.

NO~x~ shows the same split. Under the pressure controllers the stoppers emit 7.3% to 7.8% of the total baseline NO~x~ less and the non-stoppers 6.0% to 7.7% more, so that the net change is +0.4% for Max-Pressure and −0.0% for Advanced-MP, with intervals that include zero, and −1.8% (−3.3 to −0.3) for SAMP, 2.2 points less than Max-Pressure (−2.8 to −1.2) and 1.8 points less than Advanced-MP (−2.8 to −0.9). For the PPO agents the stoppers also save NO~x~ (−4.8% to −7.5%) although their CO~2~ does not fall, which probably reflects the different weight of idling and acceleration in the two emission models; their net NO~x~ change ranges from −0.2% to +3.6%. Particulate matter was not decomposed, because the emission outputs of the simulations contain CO~2~ and NO~x~ only.

SinD records vehicles, not persons, so person-weighted delay rests on assumed occupancies. Under the central assumption (1.3 persons per car, 20 per bus, 1 per truck) buses carry 3.3% of the persons, and the person-weighted delay change differs from the vehicle-weighted one by at most 0.18 s for any controller (−1.21 against −1.27 s for Max-Pressure, −1.27 against −1.33 s for SAMP); the low and high assumptions give the same picture. The 19 buses in the analysed periods (57 bus vehicle-cells, 56% of them baseline stoppers) are delayed under every controller, by 0.5 to 1.0 s under the pressure controllers and by 3.9 to 9.1 s under the PPO agents; the estimate rests on few vehicles, but a person-based objective [@christofa2013] would weigh it more heavily.

::: {custom-style="Table Caption"}
Table 14 Exposure proxy, NO~x~ and person-weighted delay by baseline status, primary runs. Stopped time in s per vehicle; NO~x~ in % of the total baseline NO~x~ with 95% day-level intervals for the net; person delay in s per person under the central occupancy (range for the low and high occupancy in brackets).
:::

| Quantity | Max-Pressure | Advanced-MP | SAMP | PPO local 275k | PPO LA 275k | PPO LA 800k |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| Stopped time, stoppers (s) | −4.18 | −3.90 | −3.73 | +7.14 | +3.20 | +2.61 |
| Stopped time, non-stoppers (s) | +2.73 | +2.85 | +2.34 | +8.97 | +7.07 | +6.95 |
| NO~x~, stoppers (%) | −7.3 | −7.7 | −7.8 | −4.8 | −5.7 | −7.5 |
| NO~x~, non-stoppers (%) | +7.7 | +7.7 | +6.0 | +8.3 | +8.7 | +7.3 |
| NO~x~, net (%) | +0.4 [−1.4, +2.1] | −0.0 [−1.4, +1.7] | −1.8 [−3.3, −0.3] | +3.6 [−2.0, +7.4] | +3.1 [−0.6, +5.0] | −0.2 [−5.0, +3.7] |
| Vehicle delay (s per vehicle) | −1.27 | −1.09 | −1.33 | +8.31 | +5.15 | +4.59 |
| Person delay (s per person) | −1.21 [−1.24, −1.16] | −1.03 [−1.06, −0.97] | −1.27 [−1.29, −1.21] | +8.13 [+7.98, +8.22] | +5.28 [+5.22, +5.41] | +4.56 [+4.53, +4.57] |
| Bus delay (s per bus) | +0.54 | +1.02 | +0.75 | +4.62 | +9.13 | +3.92 |

# Discussion

*What the explanation adds.* A mean of −2.2% invites two readings, a small uniform improvement or a large improvement for some and a cost for others. The paired design supports the second reading at vehicle level: the vehicles that stop under actuated control save about 9% of the total baseline CO~2~, the others add about 7%, and the placebo shows that selection alone does not produce this. At approach level the same structure is visible, with gains clearly above the noise and costs at the noise level, and it has a counterpart in delay. The figure that is usually reported understates both what the controller does for the vehicles that stop and what it asks of those that do not. The comparison with other controllers adds the central qualification and the central strength: each re-timing of the signals studied here moves emissions between the two groups, so a controller is not judged by the transfer but by whether the gain on one side pays for the cost on the other, and the explanation says which vehicles stand on each side.

*Relation to prior work.* The results add a vehicle-level view to several lines of work. Equitable control of connected vehicles caps the delay of the worst-served vehicle and measures the spread of individual delays [@liang2020]; the decomposition shows that an efficient rule without an equity term, Max-Pressure, separates the vehicles that would stop from those that would not, in emissions and in delay (−4.8 s and +3.8 s), which is the kind of spread such controllers are designed to limit. Person-based control weights vehicles by their occupancy [@christofa2013]; at these intersections buses carry about 3% of the persons under the central assumption, so person weighting changes the mean delay little, but buses are delayed under every controller studied, which a person-based objective would penalise. Controllers that put per-capita carbon, fairness or equity into their objective [@zhang2024mmdtsc; @zhang2023cac; @cederle2025] choose a trade-off in advance; the decomposition is complementary, measuring after the fact how a given controller distributes its effect, and it could be used to evaluate such controllers. The city-scale estimate of carbon savings from data-driven signal control [@wu2025natcomm] and the savings reported for emission-rewarded reinforcement learning [@kovari2021; @agand2023ecolight] are means or totals; the present results suggest that such figures can be the net of a larger transfer, whose size they do not reveal. The PPO agents studied here, rewarded for lower CO~2~, did not save emissions against actuated control, unlike the agents of those studies in their own settings; the difference may lie in the reference controller, the network, the observation, the training budget or the reward, and it is not evidence against learned control in general. Advanced-MP was not better than Max-Pressure here (delay −1.09 against −1.27 s per vehicle), unlike in the networks of its original study [@zhang2022advancedmp]; on the short modelled lanes of these intersections the running vehicles within reach of the stop line are nearly all vehicles on the lane, which may explain part of the difference.

*Strengths of the evidence.* Six properties support the reading. The effect is measured against the counterfactual of each vehicle, with identical scheduled departures in both runs. The baseline status is independent of the pair noise, and a placebo bounds what remains of the artefact. The same protocol is applied to six controllers, pressure rules and learned policies, and post hoc to a PressLight-style agent, and the cost for the non-stoppers appears in each of them. The explanation is stated against its noise ceiling, eleven predictors and eleven explanation outputs agree, and a two-feature rule reproduces most of the ranking in a form that practitioners can read. The explanation passes a leakage audit, and its proposed term was tested as a design: a controller built on it, with settings frozen on calibration recordings, saves more than the rule it modifies, in the way the explanation anticipated. Finally, the transfer persists over ten seeds, five definitions of the baseline status, demand from 0.8 to 1.2 of the observed level, terciles of congestion, detector errors and a rerun with rebuilt simulation inputs, and it is mirrored by delay, stopped time and NO~x~.

*Implication for design.* The objective of a pressure rule, and the reward of a learned policy, count the vehicles that wait; neither counts the vehicles that would not have stopped and are stopped by the re-timing. SAMP adds this term in its simplest form, a weight on the vehicles that a cut of the green would force to stop. In the pre-specified test the result is in line with the explanation: the gain of the stopping vehicles is kept, the cost of the others falls, and the net saving grows by 1.3 points without extra delay. The reruns qualify the size of this gain: over ten seeds the advantage over Max-Pressure is 0.8 points, at the observed demand in the reruns it cannot be told from zero, and it is larger at light demand, with a shorter decision interval and under missed detections. Two parts of the result are robust: SAMP saves 1.3 to 1.6 points more than Advanced-MP, which holds the green for every running vehicle in reach, so the effect is not a matter of holding the green longer; and SAMP has fewer stops than actuated control in every test, where Max-Pressure has more. The ablation suggests that the term acts mainly through the timing of decisions, since the 5 s interval doubles the saving of SAMP but not that of Max-Pressure. The status-gated model makes the mechanism visible as a lower intercept and a lower time-loss curve in one head, which is the kind of statement a designer can act on. Two limits mark the next steps: vehicles that pass without any delay still bear as much as under Max-Pressure, which a detector of longer range or a prediction of arrivals could address, and the PPO agents, whose cost to these vehicles is 11% to 13% with no matching gain, could receive the same term in their reward.

*Implications for deployment.* Four practical points follow. First, an evaluation that reports only the mean change hides a transfer several times larger; reporting the gain of baseline stoppers, the cost of baseline non-stoppers and their ratio (Eq. 5) alongside the mean costs little in a simulation study and shows how a saving is obtained. A road authority could go further and bound the cost $C$, or the share of approaches whose delay rises by more than a threshold, when it selects a controller. Second, SAMP needs only the positions and speeds of vehicles within 40 m of the stop line from local detectors, and no upstream report, forecast or communication link; failures of or attacks on such a link therefore do not affect it, although the detectors themselves remain a point of failure, and its behaviour under missed detections was examined (Section 4.10). Third, the recording-level outcome shows no relation to the site descriptors considered here, so these data give no basis for a gating rule on them; the vehicle-level ranking and the two-feature rule would allow the transfer to be monitored, for example by tracking the share of vehicles with low baseline delay on each approach. Fourth, the normative question remains: how large a cost to non-stopping vehicles, to buses or to one approach is acceptable for a given net saving is a decision for road authorities and the public, not for the controller. The decomposition makes the trade-off explicit, so that it can be decided rather than hidden in a mean.

*Limitations inherent in the data and the simulation.* The results come from calibrated simulations, not from a field trial, of 39 intersections in four Chinese cities recorded on 16 days; the intervals are bootstrapped over days and are approximate with 16 clusters. The modelled network covers the field of view of the drone: the outgoing links end at the edge of the footage, so downstream congestion and spillback are absent, and vehicles that wait to enter wait outside the model, where their waiting is not counted, although the check of Section 3.1 shows that this waiting is small and does not favour the controllers. SinD records no occupancy, so the person-weighted results rest on assumptions. The emission chain gives tailpipe CO~2~ and NO~x~ per vehicle, with the limits that apply to trucks and buses (4% of the vehicles); it gives neither concentrations nor doses, and the stopped-time proxy does not replace a dispersion model. The vehicle-level effect is a difference of two noisy runs, so predictive models are bounded by a noise ceiling, and part of the split is structural, since a vehicle that does not stop has no stop to save.

*Limitations from design choices, and the checks that address them.* The pre-specified analysis used three seeds, and the three seeds of a controller share the three actuated runs; ten seeds were added post hoc, with the same conclusion on the transfer and a smaller advantage of SAMP over Max-Pressure. NO~x~ is now decomposed; particulate matter is not. Occupancy is now handled by stated assumptions. Max-Pressure, Advanced-MP, SAMP and each PPO agent are single configurations chosen on the calibration recordings, so the comparison describes these configurations and not their families. Model predictive control and network-wide or coordinated learned controllers, such as MPLight and PressLight in its arterial form, were not implemented; the PressLight-style agent is a single configuration for isolated intersections, trained once for 300,000 decisions and added after the pre-specified test, and the PPO agents were not trained beyond 800,000 decisions, so stronger learned controllers may behave differently. The setting of SAMP lies at the edge of its small grid, and the controller and its protocol were designed after the explanation of Max-Pressure and PPO was known, although its held-out recordings were not used to set it, its protocol was time-stamped before its first run, and Advanced-MP was added after the held-out run of SAMP. The analyses of Section 3.5 were specified after the pre-specified test and were not pre-registered, and the reruns reproduce the primary runs only approximately, for a reason other than the simulator version (Section 3.5). Analysis choices that were fixed before the first look at the Max-Pressure results are the decomposition rule, the bootstrap unit, the approach threshold and the leakage checks; the model comparison, the two-feature rule, the noise ceiling and the comparison across controllers were specified after that look. SHAP and the heads of SGA describe predictive models and not a mechanism, and SGA gives up 0.02 to 0.03 of R^2^ for its exact form.

*Next steps.* These bounds define the next steps: the signal phase of each approach, a longer detection range for the stop-avoiding term, the same term in a learned reward, model predictive and network-wide controllers under the same protocol, a dispersion model for exposure, and a field comparison of approach-level emissions before and after the activation of a controller.

# Conclusion

The emission saving of a signal controller is, in these simulations, not a uniform improvement but a transfer, and the paired vehicle-level design shows its structure. Under Max-Pressure the vehicles that stop under actuated control save 9.3% of the total baseline CO~2~ (13.2% of their own), the vehicles that do not stop emit 7.1% more (24.2% of their own), and the net of −2.2% is the difference. Reinforcement-learning controllers transfer in the same way but do not gain enough on the stopping side, so the balance, not the transfer, tells a saving controller from one that does not. For the pressure controllers the transfer holds over ten seeds, alternative definitions of the baseline status, demand levels, congestion, detector errors and a rerun with rebuilt simulation inputs, and it has a counterpart in delay and stopped time. A PressLight-style learned agent, added post hoc, shows the same transfer, with a balance less favourable than that of SAMP. The baseline experience of a vehicle ranks which vehicles gain and which bear a cost, with the same skill in eleven predictors, the same leading features in most explanation outputs and a rule of two features that can be read. Used as a design rule, the explanation gives a stop-avoiding Max-Pressure that, in the pre-specified test, lowers CO~2~ by 3.6%, 1.3 points more than Max-Pressure on the same vehicles, by cutting the cost to the vehicles that would not have stopped, with fewer stops and lower NO~x~. Its advantage over Advanced-MP holds in every robustness test, whereas its advantage over Max-Pressure is smaller over ten seeds (0.8 points) and depends on demand and on the decision interval. A status-gated additive model explains each prediction exactly and shows the change in one head. Reporting the mean alone hides the structure that decides acceptance; reporting the gain, the cost and their ratio makes it visible and gives designers a term to act on.

# Declarations {.unnumbered}

**Ethics and Consent to Participate declarations:** not applicable.

**Availability of data and materials.** The SinD dataset is available from its authors at https://github.com/SOTIF-AVLab/SinD [@xu2022sind; @li2026sind2]; the authors of SinD granted the permission to use the complete dataset in this study. The simulation outputs analysed here were produced in the authors' thesis project on the same recordings. The derived tables of this study (vehicle-level pair differences and the summary tables of the analyses) are included in the deposit named under Code availability.

**Code availability.** The code that builds the simulation models, runs the controllers (actuated control, Max-Pressure, Advanced-MP, SAMP, the PPO agents and the PressLight-style agent), computes the decomposition, the explanation and robustness analyses, and draws the figures is openly available in Zenodo at https://doi.org/[DOI to be inserted after deposit]. The primary runs and the PressLight-style agent used SUMO 1.28.0 and the reruns SUMO 1.29.0, which gave identical results for the actuated runs checked with both versions.

**Competing interests.** The authors declare that they have no competing interests.

**Funding.** No funding.

**Authors' contributions.** A. Ghanem: conceptualization, methodology, software, validation, formal analysis, data curation. M. A. Elsabagh, T. Medhat: supervision and writing (review and editing). M. Y. Shams: investigation, visualization and writing of the original draft, supervision and writing (review and editing).

**Acknowledgements.** Declaration of AI-assisted tools: During the preparation of this work, the authors used Grammarly to improve readability. The authors reviewed and edited all content and take full responsibility for the final publication.

# References {.unnumbered}

::: {#refs}
:::

# Appendix {.unnumbered}

::: {custom-style="Table Caption"}
Table A1 Nomenclature: acronyms and symbols. The index $i$ denotes a vehicle in Eqs. 3 to 7 and an incoming lane in Eqs. 1 and 8 to 10.
:::

| Acronym or symbol | Meaning |
|:--|:--------|
| Advanced-MP | Advanced Max-Pressure, which keeps the green while running vehicles can reach the stop line [@zhang2022advancedmp] |
| CI | Confidence interval (95%, percentile bootstrap over recording days) |
| CO~2~, NO~x~ | Carbon dioxide; nitrogen oxides |
| EBM | Explainable boosting machine |
| LA | Look-ahead (PPO agent that also observes a report of arriving vehicles) |
| MOVES, MOVESTAR, NeuralMOVES | Motor vehicle emission simulator; its operating-mode emission rates as used for NO~x~; its neural surrogate as used for CO~2~ |
| MPC | Model predictive control |
| PPO | Proximal policy optimisation (reinforcement-learning algorithm) |
| SAMP | Stop-avoiding Max-Pressure (the proposed controller) |
| SGA | Status-gated additive model (the proposed explanation model) |
| SHAP, TreeSHAP | Shapley additive explanations; their exact form for tree ensembles |
| SinD | Drone dataset of signalised intersections in China [@xu2022sind] |
| SUMO | Simulation of Urban Mobility, the microscopic traffic simulator |
| $c$; $k$, $k'$ | Controller; evaluation seed and another seed |
| $g$, $g'$; $M_g$ | Phase group holding the green and the other group; movements $(i, o)$ of group $g$ |
| $n_i$, $n_o$ | Vehicles on incoming lane $i$ and outgoing lane $o$, moving or halted |
| $a_i$ | Vehicles on lane $i$ within $D$ of the stop line moving at 3 m/s or more |
| $h_i$, $h_o$; $d_g$ | Halted vehicles on a lane; running vehicles within $L$ of the stop line on the lanes of $g$ |
| $P_g$, $P_{\text{green}}$, $P_{\text{red}}$; $Q_{g'}$ | Pressure of a group (Eqs. 1, 8); halting pressure of the other group in Advanced-MP (Eq. 10) |
| $w$, $D$ | Weight and distance of SAMP (selected 3 and 40 m) |
| $W$, $L$ | Weight and reach of Advanced-MP (selected 3; $L = v_{\max} \Delta t$) |
| $\Delta t$; $t_{\text{green}}$ | Decision interval (10 s; 5 s for PPO); time since the onset of the green |
| $y$; $\Delta_{i,k}$ | Outcome of a vehicle (CO~2~ in g, delay or stopped time in s); pair difference, controller minus actuated (Eq. 3) |
| $s_{i,k}$; $\bar{x}_{i,k}$ | Baseline status (1 for a stopper); baseline feature, mean over the other seeds (Eq. 4) |
| $G$, $C$, net, $\rho$ | Gain of baseline stoppers, cost of baseline non-stoppers, their sum and the ratio $-G/C$ (Eq. 5) |
| $R^2$; $r_{\max}$ | Out-of-fold coefficient of determination (Eq. 6); noise ceiling (Eq. 7) |
| $\beta_s$, $f_{s,j}$ | Intercept and term of feature $j$ in the head of status $s$ of SGA (Eq. 11) |

::: {custom-style="Table Caption"}
Table A2 Values of Fig. 6 by city: change in CO~2~ of approaches with at least 30 vehicles under Max-Pressure and SAMP (%). Clearly lower or higher: |t| > 1.96.
:::

| Controller | City | Recordings | Approaches | Median vehicles per approach | 10th percentile | Median | 90th percentile | Lower (%) | Clearly lower (%) | Clearly higher (%) |
|:--|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Max-Pressure | Changchun | 4 | 16 | 206.5 | −15.5 | −2.1 | +12.5 | 68.8 | 37.5 | 25.0 |
| Max-Pressure | Chongqing | 5 | 12 | 44.5 | −9.2 | +0.2 | +6.1 | 50.0 | 0.0 | 0.0 |
| Max-Pressure | Tianjin | 18 | 49 | 47 | −11.6 | −3.3 | +8.6 | 65.3 | 10.2 | 2.0 |
| Max-Pressure | Xi'an | 10 | 27 | 50 | −8.6 | −1.3 | +9.3 | 55.6 | 3.7 | 3.7 |
| Max-Pressure | All cities | 37 | 104 | 50 | −12.4 | −2.0 | +10.5 | 61.5 | 11.5 | 5.8 |
| SAMP | Changchun | 4 | 16 | 206.5 | −12.0 | −4.0 | +7.6 | 75.0 | 43.8 | 12.5 |
| SAMP | Chongqing | 5 | 12 | 44.5 | −12.5 | +0.1 | +8.6 | 50.0 | 8.3 | 8.3 |
| SAMP | Tianjin | 18 | 49 | 47 | −11.5 | −1.9 | +12.2 | 57.1 | 12.2 | 0.0 |
| SAMP | Xi'an | 10 | 27 | 50 | −14.7 | −2.9 | +9.1 | 74.1 | 22.2 | 3.7 |
| SAMP | All cities | 37 | 104 | 50 | −12.8 | −2.8 | +9.9 | 63.5 | 19.2 | 3.8 |

::: {custom-style="Table Caption"}
Table A3 Values of Fig. 8b: share of the importance (%) held by each baseline-experience feature, by the four together and by all other features, in the eleven explanation outputs for Max-Pressure.
:::

| Explanation output | Stop probability | Stopped time | Time loss | Speed | Four together | All other features |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| LightGBM, TreeSHAP | 25.7 | 20.0 | 16.0 | 9.6 | 71.3 | 28.7 |
| Explainable boosting machine, native | 21.6 | 11.5 | 22.5 | 17.2 | 72.8 | 27.2 |
| Explainable boosting machine, permutation | 17.6 | 29.1 | 27.2 | 17.2 | 91.1 | 8.9 |
| Decision tree (depth 3), permutation | 52.9 | 16.2 | 18.3 | 12.6 | 100.0 | 0.0 |
| Ridge regression, permutation | 16.4 | 57.3 | 0.7 | 21.2 | 95.6 | 4.4 |
| Random forest, permutation | 20.9 | 16.9 | 21.5 | 15.3 | 74.6 | 25.4 |
| Histogram gradient boosting, permutation | 14.3 | 17.2 | 22.3 | 11.9 | 65.7 | 34.3 |
| LightGBM, permutation | 12.7 | 25.8 | 15.4 | 11.6 | 65.5 | 34.5 |
| XGBoost, permutation | 10.2 | 28.2 | 14.0 | 12.8 | 65.2 | 34.8 |
| CatBoost, permutation | 13.8 | 20.1 | 14.0 | 11.5 | 59.3 | 40.7 |
| Neural network (2 x 32), permutation | 14.0 | 4.1 | 33.8 | 10.1 | 62.1 | 37.9 |
